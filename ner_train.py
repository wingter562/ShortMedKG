import json
import os
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from transformers import (
    BertModel,
    BertTokenizerFast,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm

# Local paths
V3_FILE = "./data/CMeEE-V2/CMeEE-V2_train_pop_refine.json"
TEST_FILE = "./data/CMeEE-V2/CMeEE-V2_dev_pop_refine.json"
LOCAL_BERT_PATH = "./bert-base-chinese/"

# Output
OUTPUT_DIR = "./ner_model"
TRAINING_HISTORY_PATH = "ner_training_history.png"

# Training config
MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
DEV_RATIO = 0.1
SPLIT_SEED = 42
POP_LOSS_WEIGHT = 1.2
STRATIFY_DEV_BY_POP = True

# Label types
BASE_TYPES = ["bod", "dep", "dis", "dru", "equ", "ite", "mic", "pro", "sym"]
POP_TYPES = ["pop"]


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _calc_dev_count(n_total: int, dev_ratio: float) -> int:
    if n_total <= 1 or dev_ratio <= 0:
        return 0
    return max(1, int(n_total * dev_ratio))


def split_train_dev(data: List[Dict], dev_ratio: float, seed: int) -> Tuple[List[Dict], List[Dict]]:
    if not data:
        return [], []
    dev_ratio = max(0.0, min(dev_ratio, 0.5))
    n_total = len(data)
    n_dev = _calc_dev_count(n_total, dev_ratio)
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_total)
    dev_idx = set(indices[:n_dev].tolist())
    train_data = [item for i, item in enumerate(data) if i not in dev_idx]
    dev_data = [item for i, item in enumerate(data) if i in dev_idx]
    return train_data, dev_data


def split_train_dev_stratified_pop(
    data: List[Dict], dev_ratio: float, seed: int
) -> Tuple[List[Dict], List[Dict]]:
    if not data:
        return [], []
    dev_ratio = max(0.0, min(dev_ratio, 0.5))
    pop_items = []
    nonpop_items = []
    for item in data:
        ents = item.get("entities", []) or []
        if any(e.get("type") == "pop" for e in ents):
            pop_items.append(item)
        else:
            nonpop_items.append(item)

    rng = np.random.RandomState(seed)
    rng.shuffle(pop_items)
    rng.shuffle(nonpop_items)

    n_dev_pop = _calc_dev_count(len(pop_items), dev_ratio)
    n_dev_non = _calc_dev_count(len(nonpop_items), dev_ratio)

    dev_data = pop_items[:n_dev_pop] + nonpop_items[:n_dev_non]
    train_data = pop_items[n_dev_pop:] + nonpop_items[n_dev_non:]
    rng.shuffle(train_data)
    rng.shuffle(dev_data)
    return train_data, dev_data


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


def has_entities(data: List[Dict]) -> bool:
    for item in data:
        if item.get("entities"):
            return True
    return False


def char_level_labels_by_types(
    text: str,
    entities: List[Dict],
    label2id: Dict[str, int],
    keep_types: set,
) -> List[int]:
    labels = ["O"] * len(text)
    # Prefer longer spans first to reduce overlap noise.
    ents = [e for e in entities if e.get("type") in keep_types]
    ents = sorted(ents, key=lambda x: (x["end_idx"] - x["start_idx"]), reverse=True)
    for ent in ents:
        start = ent["start_idx"]
        end = ent["end_idx"] + 1  # dataset uses inclusive end_idx
        ent_text = ent["entity"]
        ent_type = ent["type"]

        if start < 0 or end > len(text):
            continue

        if text[start:end] != ent_text:
            # Fallback: find first match in text
            found = text.find(ent_text)
            if found == -1:
                continue
            start = found
            end = found + len(ent_text)

        # Skip if overlapping existing labels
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
        return 0.0

    print(f"{title}")
    print(classification_report(labels, preds, digits=4, zero_division=0))
    # Macro F1 excluding "O" for a more meaningful NER score
    eval_labels = sorted({lab for lab in labels if lab != "O"})
    if not eval_labels:
        return 0.0
    return f1_score(labels, preds, average="macro", labels=eval_labels, zero_division=0)


def compute_f1(
    all_preds: List[int],
    all_labels: List[int],
    id2label: Dict[int, str],
) -> float:
    labels = []
    preds = []
    for p, l in zip(all_preds, all_labels):
        if l == -100:
            continue
        labels.append(id2label[l])
        preds.append(id2label[p])

    eval_labels = sorted({lab for lab in labels if lab != "O"})
    if not labels or not eval_labels:
        return 0.0
    return f1_score(labels, preds, average="macro", labels=eval_labels, zero_division=0)


def plot_training_history(history: Dict[str, List[float]], output_path: str = TRAINING_HISTORY_PATH) -> None:
    if not history["train_loss"]:
        return

    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], "b-", label="train_loss")
    plt.plot(epochs, history["val_loss"], "r-", label="val_loss")
    plt.title("NER training and validation loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_f1"], "b-", label="train_f1")
    plt.plot(epochs, history["val_f1"], "r-", label="val_f1")
    plt.plot(epochs, history["val_base_f1"], "g--", label="val_base_f1")
    plt.plot(epochs, history["val_pop_f1"], "m--", label="val_pop_f1")
    plt.title("NER training and validation F1 score")
    plt.xlabel("Epochs")
    plt.ylabel("F1 Score")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved training history plot to: {output_path}")


def train():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_data = load_json(V3_FILE)
    if STRATIFY_DEV_BY_POP:
        train_data, dev_data = split_train_dev_stratified_pop(all_data, DEV_RATIO, SPLIT_SEED)
    else:
        train_data, dev_data = split_train_dev(all_data, DEV_RATIO, SPLIT_SEED)
    test_data = load_json(TEST_FILE)

    print(f"Loaded V3 total: {len(all_data)} | train: {len(train_data)} | dev: {len(dev_data)}")

    base_labels, base_label2id = build_base_label_map()
    pop_labels, pop_label2id = build_pop_label_map()
    base_id2label = {i: l for l, i in base_label2id.items()}
    pop_id2label = {i: l for l, i in pop_label2id.items()}

    tokenizer = BertTokenizerFast.from_pretrained(LOCAL_BERT_PATH)
    model = BertMultiHeadNER(
        LOCAL_BERT_PATH,
        num_base_labels=len(base_labels),
        num_pop_labels=len(pop_labels),
    )

    train_ds = NERDataset(train_data, tokenizer, base_label2id, pop_label2id, MAX_LENGTH)
    dev_ds = NERDataset(dev_data, tokenizer, base_label2id, pop_label2id, MAX_LENGTH)
    test_ds = NERDataset(test_data, tokenizer, base_label2id, pop_label2id, MAX_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    model.to(device)
    best_f1 = 0.0
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_base_f1": [],
        "train_pop_f1": [],
        "train_f1": [],
        "val_base_f1": [],
        "val_pop_f1": [],
        "val_f1": [],
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "base_labels.json"), "w", encoding="utf-8") as f:
        json.dump(base_labels, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, "pop_labels.json"), "w", encoding="utf-8") as f:
        json.dump(pop_labels, f, ensure_ascii=False, indent=2)

    for epoch in range(EPOCHS):
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        model.train()
        train_loss = 0.0
        train_base_all_preds = []
        train_base_all_labels = []
        train_pop_all_preds = []
        train_pop_all_labels = []

        for batch in tqdm(train_loader, desc="Training"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            base_labels_batch = batch["base_labels"].to(device)
            pop_labels_batch = batch["pop_labels"].to(device)

            optimizer.zero_grad()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                base_labels=base_labels_batch,
                pop_labels=pop_labels_batch,
            )
            loss = outputs["loss"]
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

            base_preds = torch.argmax(outputs["base_logits"], dim=-1).detach().cpu().numpy().tolist()
            pop_preds = torch.argmax(outputs["pop_logits"], dim=-1).detach().cpu().numpy().tolist()
            base_labels_np = base_labels_batch.detach().cpu().numpy().tolist()
            pop_labels_np = pop_labels_batch.detach().cpu().numpy().tolist()
            for p_row, l_row in zip(base_preds, base_labels_np):
                train_base_all_preds.extend(p_row)
                train_base_all_labels.extend(l_row)
            for p_row, l_row in zip(pop_preds, pop_labels_np):
                train_pop_all_preds.extend(p_row)
                train_pop_all_labels.extend(l_row)

        avg_train_loss = train_loss / len(train_loader)
        train_base_f1 = compute_f1(train_base_all_preds, train_base_all_labels, base_id2label)
        train_pop_f1 = compute_f1(train_pop_all_preds, train_pop_all_labels, pop_id2label)
        train_f1 = (train_base_f1 + POP_LOSS_WEIGHT * train_pop_f1) / (1.0 + POP_LOSS_WEIGHT)
        print(
            f"Train Loss: {avg_train_loss:.4f}, "
            f"Base F1: {train_base_f1:.4f}, Pop F1: {train_pop_f1:.4f}, "
            f"Train F1: {train_f1:.4f}"
        )

        # Eval on dev
        model.eval()
        base_all_preds = []
        base_all_labels = []
        pop_all_preds = []
        pop_all_labels = []
        eval_loss = 0.0

        with torch.no_grad():
            for batch in tqdm(dev_loader, desc="Validation"):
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

                base_logits = outputs["base_logits"]
                pop_logits = outputs["pop_logits"]
                base_preds = torch.argmax(base_logits, dim=-1).cpu().numpy().tolist()
                pop_preds = torch.argmax(pop_logits, dim=-1).cpu().numpy().tolist()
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
        avg_val_loss = eval_loss / len(dev_loader)
        val_f1 = (base_f1 + POP_LOSS_WEIGHT * pop_f1) / (1.0 + POP_LOSS_WEIGHT)
        print(
            f"Val Loss: {avg_val_loss:.4f}, "
            f"Base F1: {base_f1:.4f}, Pop F1: {pop_f1:.4f}, "
            f"Val F1: {val_f1:.4f}"
        )
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["train_base_f1"].append(train_base_f1)
        history["train_pop_f1"].append(train_pop_f1)
        history["train_f1"].append(train_f1)
        history["val_base_f1"].append(base_f1)
        history["val_pop_f1"].append(pop_f1)
        history["val_f1"].append(val_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "pytorch_model.bin"))
            tokenizer.save_pretrained(OUTPUT_DIR)
            print(f"Saved best model with F1: {best_f1:.4f}")

    plot_training_history(history)

    # Final test evaluation (skip if no labels in test set)
    if has_entities(test_data):
        model.eval()
        base_all_preds = []
        base_all_labels = []
        pop_all_preds = []
        pop_all_labels = []
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Test"):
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

        base_f1 = compute_metrics(base_all_preds, base_all_labels, base_id2label, title="Base labels report (test)")
        pop_f1 = compute_metrics(pop_all_preds, pop_all_labels, pop_id2label, title="Pop labels report (test)")
        test_f1 = (base_f1 + POP_LOSS_WEIGHT * pop_f1) / (1.0 + POP_LOSS_WEIGHT)
        print(f"Test Base F1: {base_f1:.4f}, Test Pop F1: {pop_f1:.4f}, Test F1: {test_f1:.4f}")
    else:
        print("Test set has no entity labels; skipping test evaluation.")


if __name__ == "__main__":
    train()
