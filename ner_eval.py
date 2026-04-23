import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertModel, BertTokenizerFast


DEV_FILE = "./data/CMeEE-V2/CMeEE-V2_dev_pop_refine.json"
MODEL_DIR = "./ner_model"
LOCAL_BERT_PATH = "./bert-base-chinese/"
MAX_LENGTH = 256
BATCH_SIZE = 16
POP_LOSS_WEIGHT = 1.2

BASE_TYPES = ["bod", "dep", "dis", "dru", "equ", "ite", "mic", "pro", "sym"]
POP_TYPES = ["pop"]


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_base_label_map() -> Tuple[List[str], Dict[str, int]]:
    labels = ["O"]
    for t in BASE_TYPES:
        labels.append(f"B-{t}")
        labels.append(f"I-{t}")
    label2id = {l: i for i, l in enumerate(labels)}
    return labels, label2id


def build_pop_label_map() -> Tuple[List[str], Dict[str, int]]:
    labels = ["O", "B-pop", "I-pop"]
    label2id = {l: i for i, l in enumerate(labels)}
    return labels, label2id


def char_level_labels_by_types(
    text: str,
    entities: List[Dict],
    label2id: Dict[str, int],
    keep_types: set,
) -> List[int]:
    labels = ["O"] * len(text)
    ents = [e for e in entities if e.get("type") in keep_types]
    ents = sorted(ents, key=lambda x: (x["end_idx"] - x["start_idx"]), reverse=True)
    for ent in ents:
        start = ent["start_idx"]
        end = ent["end_idx"] + 1
        ent_text = ent["entity"]
        ent_type = ent["type"]

        if start < 0 or end > len(text):
            continue

        if text[start:end] != ent_text:
            found = text.find(ent_text)
            if found == -1:
                continue
            start = found
            end = found + len(ent_text)

        if any(l != "O" for l in labels[start:end]):
            continue

        labels[start] = f"B-{ent_type}"
        for i in range(start + 1, end):
            labels[i] = f"I-{ent_type}"

    return [label2id[l] for l in labels]


class NERDataset(Dataset):
    def __init__(
        self,
        data: List[Dict],
        tokenizer: BertTokenizerFast,
        base_label2id: Dict[str, int],
        pop_label2id: Dict[str, int],
        max_length: int,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.base_label2id = base_label2id
        self.pop_label2id = pop_label2id
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        text = item["text"]
        entities = item.get("entities", [])
        pop_checked = item.get("pop_checked", False)

        base_char_labels = char_level_labels_by_types(
            text, entities, self.base_label2id, keep_types=set(BASE_TYPES)
        )
        pop_char_labels = char_level_labels_by_types(
            text, entities, self.pop_label2id, keep_types=set(POP_TYPES)
        )

        chars = list(text)
        encoding = self.tokenizer(
            chars,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        word_ids = encoding.word_ids(batch_index=0)
        base_label_ids = []
        pop_label_ids = []
        for wi in word_ids:
            if wi is None:
                base_label_ids.append(-100)
                pop_label_ids.append(-100)
            else:
                if wi < len(base_char_labels):
                    base_label_ids.append(base_char_labels[wi])
                else:
                    base_label_ids.append(-100)

                if not pop_checked:
                    pop_label_ids.append(-100)
                else:
                    if wi < len(pop_char_labels):
                        pop_label_ids.append(pop_char_labels[wi])
                    else:
                        pop_label_ids.append(-100)

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "base_labels": torch.tensor(base_label_ids, dtype=torch.long),
            "pop_labels": torch.tensor(pop_label_ids, dtype=torch.long),
        }


class BertMultiHeadNER(nn.Module):
    def __init__(self, bert_path: str, num_base_labels: int, num_pop_labels: int):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_path)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.base_classifier = nn.Linear(hidden, num_base_labels)
        self.pop_classifier = nn.Linear(hidden, num_pop_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        base_labels: Optional[torch.Tensor] = None,
        pop_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq_output = self.dropout(outputs.last_hidden_state)
        base_logits = self.base_classifier(seq_output)
        pop_logits = self.pop_classifier(seq_output)

        loss = None
        if base_labels is not None and pop_labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            base_loss = loss_fct(
                base_logits.view(-1, base_logits.size(-1)),
                base_labels.view(-1),
            )
            pop_loss = loss_fct(
                pop_logits.view(-1, pop_logits.size(-1)),
                pop_labels.view(-1),
            )
            loss = base_loss + POP_LOSS_WEIGHT * pop_loss

        return {
            "loss": loss,
            "base_logits": base_logits,
            "pop_logits": pop_logits,
        }


def compute_metrics(
    all_preds: List[int],
    all_labels: List[int],
    id2label: Dict[int, str],
    title: str,
) -> float:
    labels = []
    preds = []
    for p, l in zip(all_preds, all_labels):
        if l == -100:
            continue
        labels.append(id2label[l])
        preds.append(id2label[p])

    if not labels:
        print(f"{title}\nNo valid labels to evaluate.")
        return 0.0

    print(title)
    print(classification_report(labels, preds, digits=4, zero_division=0))
    eval_labels = sorted({lab for lab in labels if lab != "O"})
    if not eval_labels:
        return 0.0
    return f1_score(labels, preds, average="macro", labels=eval_labels, zero_division=0)


def resolve_label_maps(model_dir: str) -> Tuple[Dict[str, int], Dict[int, str], Dict[str, int], Dict[int, str]]:
    base_labels_path = os.path.join(model_dir, "base_labels.json")
    pop_labels_path = os.path.join(model_dir, "pop_labels.json")

    if os.path.exists(base_labels_path):
        base_labels = load_json(base_labels_path)
        base_label2id = {l: i for i, l in enumerate(base_labels)}
    else:
        base_labels, base_label2id = build_base_label_map()

    if os.path.exists(pop_labels_path):
        pop_labels = load_json(pop_labels_path)
        pop_label2id = {l: i for i, l in enumerate(pop_labels)}
    else:
        pop_labels, pop_label2id = build_pop_label_map()

    base_id2label = {i: l for l, i in base_label2id.items()}
    pop_id2label = {i: l for l, i in pop_label2id.items()}
    return base_label2id, base_id2label, pop_label2id, pop_id2label


def load_model(model_dir: str, num_base_labels: int, num_pop_labels: int, device: torch.device) -> BertMultiHeadNER:
    model = BertMultiHeadNER(
        LOCAL_BERT_PATH if os.path.isdir(LOCAL_BERT_PATH) else model_dir,
        num_base_labels=num_base_labels,
        num_pop_labels=num_pop_labels,
    )
    state_dict_path = os.path.join(model_dir, "pytorch_model.bin")
    state_dict = torch.load(state_dict_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def evaluate(
    dev_file: str,
    model_dir: str,
    tokenizer_dir: str,
    max_length: int,
    batch_size: int,
    use_cuda: bool,
) -> float:
    set_seed(42)
    device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")

    dev_data = load_json(dev_file)
    base_label2id, base_id2label, pop_label2id, pop_id2label = resolve_label_maps(model_dir)

    if tokenizer_dir:
        tokenizer = BertTokenizerFast.from_pretrained(tokenizer_dir)
    else:
        tokenizer = BertTokenizerFast.from_pretrained(model_dir if os.path.isdir(model_dir) else LOCAL_BERT_PATH)

    dev_ds = NERDataset(dev_data, tokenizer, base_label2id, pop_label2id, max_length)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False)
    model = load_model(model_dir, len(base_label2id), len(pop_label2id), device)

    base_all_preds: List[int] = []
    base_all_labels: List[int] = []
    pop_all_preds: List[int] = []
    pop_all_labels: List[int] = []
    eval_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(dev_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            base_labels_batch = batch["base_labels"].to(device)
            pop_labels_batch = batch["pop_labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                base_labels=base_labels_batch,
                pop_labels=pop_labels_batch,
            )
            eval_loss += outputs["loss"].item()

            base_preds = torch.argmax(outputs["base_logits"], dim=-1).cpu().numpy().tolist()
            pop_preds = torch.argmax(outputs["pop_logits"], dim=-1).cpu().numpy().tolist()
            base_labels_np = base_labels_batch.cpu().numpy().tolist()
            pop_labels_np = pop_labels_batch.cpu().numpy().tolist()

            for p_row, l_row in zip(base_preds, base_labels_np):
                base_all_preds.extend(p_row)
                base_all_labels.extend(l_row)
            for p_row, l_row in zip(pop_preds, pop_labels_np):
                pop_all_preds.extend(p_row)
                pop_all_labels.extend(l_row)

    base_f1 = compute_metrics(base_all_preds, base_all_labels, base_id2label, title="Base labels report")
    pop_f1 = compute_metrics(pop_all_preds, pop_all_labels, pop_id2label, title="Pop labels report")
    dev_f1 = (base_f1 + POP_LOSS_WEIGHT * pop_f1) / (1.0 + POP_LOSS_WEIGHT)
    print(
        f"Eval Loss: {eval_loss / len(dev_loader):.4f}, "
        f"Base F1: {base_f1:.4f}, Pop F1: {pop_f1:.4f}, "
        f"Dev F1: {dev_f1:.4f}"
    )
    return dev_f1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate multi-head NER model on CMeEE-V2 dev set with pop_checked masking."
    )
    parser.add_argument("--dev_file", default=DEV_FILE, help="Path to CMeEE-V2 dev JSON")
    parser.add_argument("--model_dir", default=MODEL_DIR, help="Path to trained model directory")
    parser.add_argument("--tokenizer_dir", default="", help="Path to tokenizer (default: model_dir)")
    parser.add_argument("--max_length", type=int, default=MAX_LENGTH, help="Max sequence length")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA even if available")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        dev_file=args.dev_file,
        model_dir=args.model_dir,
        tokenizer_dir=args.tokenizer_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
        use_cuda=not args.no_cuda,
    )
