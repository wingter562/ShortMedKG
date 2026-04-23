import argparse
import json
import os
import random
from collections import Counter
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizerFast, BertForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


DEFAULT_TRAIN = "./data/CMID-master/CMID.json"
DEFAULT_MODEL = "./bert-base-chinese"
DEFAULT_OUT = "./cmid_intent_model"
DEFAULT_MAPPING = "./cmid_intent_mapping.json"


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_mapping(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("cmid_to_intent", {})


def normalize_label(label: str) -> str:
    lab = label.strip()
    if lab.startswith("'") and lab.endswith("'"):
        lab = lab[1:-1]
    return lab


def load_cmid(path: str, mapping: Dict[str, str]) -> List[Tuple[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples: List[Tuple[str, str]] = []
    for item in data:
        text = item.get("originalText", "").strip()
        labels = item.get("label_36class", [])
        if not text or not labels:
            continue
        lab = normalize_label(labels[0])
        if lab in mapping:
            samples.append((text, mapping[lab]))
    return samples


class IntentDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, str]], tokenizer, label2id: Dict[str, int], max_length: int):
        self.samples = samples
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        text, label = self.samples[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.label2id[label], dtype=torch.long)
        return item


def evaluate(model, data_loader, device, id2label: Dict[int, str]):
    model.eval()
    preds, gold = [], []
    with torch.no_grad():
        for batch in data_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            pred = torch.argmax(logits, dim=-1).cpu().tolist()
            label = batch["labels"].cpu().tolist()
            preds.extend(pred)
            gold.extend(label)
    acc = accuracy_score(gold, preds) if gold else 0.0
    report = (
        classification_report(gold, preds, target_names=[id2label[i] for i in range(len(id2label))], digits=4)
        if gold else "No dev samples."
    )
    return acc, report


def train(train_path: str, model_path: str, mapping_path: str, out_dir: str,
          max_length: int, batch_size: int, epochs: int, lr: float, dev_ratio: float, seed: int):
    set_seed(seed)
    mapping = load_mapping(mapping_path)
    samples = load_cmid(train_path, mapping)
    if not samples:
        raise SystemExit("No training samples after mapping. Check mapping file.")

    labels = sorted(set(y for _, y in samples))
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    print("Label counts:")
    print(Counter([y for _, y in samples]))

    texts = [s for s, _ in samples]
    y = [label2id[l] for _, l in samples]

    if len(set(y)) >= 2 and 0 < dev_ratio < 1:
        train_texts, dev_texts, train_y, dev_y = train_test_split(
            texts, y, test_size=dev_ratio, random_state=seed, stratify=y
        )
        train_samples = list(zip(train_texts, [labels[i] for i in train_y]))
        dev_samples = list(zip(dev_texts, [labels[i] for i in dev_y]))
    else:
        train_samples = samples
        dev_samples = []

    tokenizer = BertTokenizerFast.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    train_ds = IntentDataset(train_samples, tokenizer, label2id, max_length)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    if dev_samples:
        dev_ds = IntentDataset(dev_samples, tokenizer, label2id, max_length)
        dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False)
    else:
        dev_loader = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_acc = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
        avg_loss = running / max(1, len(train_loader))
        print(f"Epoch {epoch}/{epochs} - Train Loss: {avg_loss:.4f}")

        if dev_loader is not None:
            acc, report = evaluate(model, dev_loader, device, id2label)
            print(f"Dev accuracy: {acc:.4f}")
            print(report)
            if acc > best_acc:
                best_acc = acc
                os.makedirs(out_dir, exist_ok=True)
                model.save_pretrained(out_dir)
                tokenizer.save_pretrained(out_dir)
                with open(os.path.join(out_dir, "labels.json"), "w", encoding="utf-8") as f:
                    json.dump(labels, f, ensure_ascii=False, indent=2)
                print(f"Saved best model to: {out_dir}")
        else:
            os.makedirs(out_dir, exist_ok=True)
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            with open(os.path.join(out_dir, "labels.json"), "w", encoding="utf-8") as f:
                json.dump(labels, f, ensure_ascii=False, indent=2)
            print(f"Saved model to: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train BERT intent classifier on CMID (mapped to KG relations)")
    parser.add_argument("--train", default=DEFAULT_TRAIN)
    parser.add_argument("--model_name_or_path", default=DEFAULT_MODEL)
    parser.add_argument("--mapping", default=DEFAULT_MAPPING)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--dev_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        train_path=args.train,
        model_path=args.model_name_or_path,
        mapping_path=args.mapping,
        out_dir=args.out,
        max_length=args.max_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
