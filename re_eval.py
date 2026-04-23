import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from sklearn.metrics import classification_report, f1_score, accuracy_score
from tqdm import tqdm

NO_RELATION_LABEL = "no_relation"
LOCAL_BERT_PATH = "./bert-base-chinese/"

# Default eval settings (dev evaluation)
V1_EVAL_FILE = "./data/CMeIE-V2/CMeIE-V2_dev.jsonl"
NEGATIVE_RATIO = 0.5
MAX_NEG_PER_SENTENCE = 3
ADD_NEGATIVE = True
MAX_LENGTH = 128
BATCH_SIZE = 16
SEED = 42


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class REModel(nn.Module):
    def __init__(self, num_relations, e1_id=None, e2_id=None, model_name='bert-base-chinese'):
        super(REModel, self).__init__()
        # self.bert = BertModel.from_pretrained(model_name)
        self.bert = BertModel.from_pretrained(LOCAL_BERT_PATH)
        self.dropout = nn.Dropout(0.1)
        self.e1_id = e1_id
        self.e2_id = e2_id
        self.classifier = nn.Linear(self.bert.config.hidden_size * 2, num_relations)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        hidden = outputs.last_hidden_state

        if self.e1_id is None or self.e2_id is None:
            pooled = outputs.pooler_output
            pooled = torch.cat([pooled, pooled], dim=1)
        else:
            e1_vecs = []
            e2_vecs = []
            for i in range(hidden.size(0)):
                e1_pos = (input_ids[i] == self.e1_id).nonzero(as_tuple=False)
                if e1_pos.numel() == 0:
                    e1_idx = 0
                else:
                    e1_idx = int(e1_pos[0].item())
                e2_pos = (input_ids[i] == self.e2_id).nonzero(as_tuple=False)
                if e2_pos.numel() == 0:
                    e2_idx = 0
                else:
                    e2_idx = int(e2_pos[0].item())

                e1_vecs.append(hidden[i, e1_idx])
                e2_vecs.append(hidden[i, e2_idx])

            e1_vecs = torch.stack(e1_vecs, dim=0)
            e2_vecs = torch.stack(e2_vecs, dim=0)
            pooled = torch.cat([e1_vecs, e2_vecs], dim=1)

        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits


def load_data(file_path):
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return data


def process_data_for_re(data, negative_ratio=1.0, add_negative=True, max_neg_per_sentence=0):
    """Process data for relation extraction and optionally add negatives."""
    examples = []
    for item in data:
        text = item.get("text", "")
        pos_pairs = set()
        entities = set()
        for spo in item.get("spo_list", []):
            subject = spo.get("subject")
            predicate = spo.get("predicate")
            obj = spo.get("object")
            if isinstance(obj, dict) and "@value" in obj:
                object_ = obj["@value"]
            else:
                object_ = obj

            if subject is None or object_ is None or predicate is None:
                continue

            examples.append(
                {
                    "text": text,
                    "subject": subject,
                    "object": object_,
                    "relation": predicate,
                }
            )
            pos_pairs.add((subject, object_))
            entities.add(subject)
            entities.add(object_)

        # Synthetic negatives
        if add_negative and entities:
            candidates = []
            ent_list = list(entities)
            for s in ent_list:
                for o in ent_list:
                    if s == o:
                        continue
                    if (s, o) in pos_pairs:
                        continue
                    candidates.append((s, o))

            if candidates:
                n_pos = max(len(pos_pairs), 1)
                n_neg = int(n_pos * negative_ratio)
                n_neg = min(n_neg, len(candidates))
                if max_neg_per_sentence and n_neg > max_neg_per_sentence:
                    n_neg = max_neg_per_sentence
                if n_neg > 0:
                    idx = np.random.choice(len(candidates), size=n_neg, replace=False)
                    for i in idx:
                        s, o = candidates[i]
                        examples.append(
                            {
                                "text": text,
                                "subject": s,
                                "object": o,
                                "relation": NO_RELATION_LABEL,
                            }
                        )
    return examples


class REEvalDataset(Dataset):
    def __init__(self, examples, tokenizer, relation_to_id, max_length=128):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.relation_to_id = relation_to_id

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        text = example["text"]
        subject = example["subject"]
        object_ = example["object"]
        relation = example["relation"]

        text_marked = text.replace(subject, f"[E1]{subject}[/E1]", 1)
        text_marked = text_marked.replace(object_, f"[E2]{object_}[/E2]", 1)

        encoding = self.tokenizer(
            text_marked,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "label": torch.tensor(self.relation_to_id[relation], dtype=torch.long),
        }


def _load_relations_from_json(relations_json_path):
    with open(relations_json_path, "r", encoding="utf-8") as f:
        relation_to_id = json.load(f)
    relations = [None] * len(relation_to_id)
    for rel, idx in relation_to_id.items():
        if 0 <= idx < len(relations):
            relations[idx] = rel
    relations = [r if r is not None else f"unknown_{i}" for i, r in enumerate(relations)]
    return relations, relation_to_id


def _find_relations_json(model_path):
    candidates = []
    if model_path:
        model_dir = os.path.dirname(model_path)
        if model_dir:
            candidates.append(os.path.join(model_dir, "relations.json"))
    candidates.append(os.path.join("re_model", "relations.json"))
    candidates.append("relations.json")
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def _f1_without_no_relation(all_labels, all_preds, relation_list):
    if NO_RELATION_LABEL not in relation_list:
        return f1_score(all_labels, all_preds, average="macro", zero_division=0)
    label_to_id = {r: i for i, r in enumerate(relation_list)}
    valid_ids = [idx for rel, idx in label_to_id.items() if rel != NO_RELATION_LABEL]
    return f1_score(all_labels, all_preds, average="macro", labels=valid_ids, zero_division=0)


def _collect_logits(model, dataloader, device):
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Collecting logits"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            all_logits.append(logits.cpu())
            all_labels.extend(labels.cpu().tolist())
    logits = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 0))
    return logits, all_labels


def _metrics_from_logits(logits, labels, relations, relation_to_id, min_prob=0.0):
    if len(labels) == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "micro_f1": 0.0,
            "macro_f1_wo_no": 0.0,
            "pred_non_no_ratio": 0.0,
            "gold_non_no_ratio": 0.0,
            "precision_no": 0.0,
            "precision_non_no": 0.0,
        }

    no_rel_id = relation_to_id.get(NO_RELATION_LABEL, None)
    if min_prob > 0.0 and no_rel_id is not None:
        probs = torch.softmax(logits, dim=1)
        max_probs, preds = torch.max(probs, dim=1)
        preds = preds.clone()
        preds[max_probs < min_prob] = no_rel_id
    else:
        preds = torch.argmax(logits, dim=1)

    all_labels = labels
    all_preds = preds.cpu().tolist()

    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    micro_f1 = f1_score(all_labels, all_preds, average="micro", zero_division=0)
    macro_f1_wo_no = _f1_without_no_relation(all_labels, all_preds, relations)

    if no_rel_id is not None:
        pred_non_no_ratio = sum(1 for p in all_preds if p != no_rel_id) / max(len(all_preds), 1)
        gold_non_no_ratio = sum(1 for y in all_labels if y != no_rel_id) / max(len(all_labels), 1)
        pred_no = sum(1 for p in all_preds if p == no_rel_id)
        tp_no = sum(1 for p, y in zip(all_preds, all_labels) if p == no_rel_id and y == no_rel_id)
        precision_no = tp_no / max(pred_no, 1)
        pred_non_no_cnt = sum(1 for p in all_preds if p != no_rel_id)
        tp_non_no = sum(1 for p, y in zip(all_preds, all_labels) if p != no_rel_id and p == y)
        precision_non_no = tp_non_no / max(pred_non_no_cnt, 1)
    else:
        pred_non_no_ratio = None
        gold_non_no_ratio = None
        precision_no = None
        precision_non_no = None

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "macro_f1_wo_no": macro_f1_wo_no,
        "pred_non_no_ratio": pred_non_no_ratio,
        "gold_non_no_ratio": gold_non_no_ratio,
        "precision_no": precision_no,
        "precision_non_no": precision_non_no,
    }


def load_model_for_testing(model_path="best_re_model.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    state_dict = torch.load(model_path, map_location=device)
    num_relations_ckpt = None
    if isinstance(state_dict, dict) and "classifier.weight" in state_dict:
        num_relations_ckpt = state_dict["classifier.weight"].shape[0]

    relations = None
    relation_to_id = None
    relations_json = _find_relations_json(model_path)
    if relations_json:
        relations, relation_to_id = _load_relations_from_json(relations_json)
        print(f"Loaded relations from: {relations_json}")
    else:
        # Fallback: derive from V2 train if relations.json not found
        train_file = "./CMeIE-V2_train.jsonl"
        relations, relation_to_id = extract_relations_from_data(train_file)
        if NO_RELATION_LABEL not in relations:
            relations = [NO_RELATION_LABEL] + relations
            relation_to_id = {rel: i for i, rel in enumerate(relations)}

    if num_relations_ckpt is not None and len(relations) != num_relations_ckpt:
        if NO_RELATION_LABEL not in relations and len(relations) + 1 == num_relations_ckpt:
            relations = [NO_RELATION_LABEL] + relations
            relation_to_id = {rel: i for i, rel in enumerate(relations)}
        else:
            print(
                f"Warning: relation count ({len(relations)}) != checkpoint ({num_relations_ckpt}). "
                "Adjusting relation list to match checkpoint size."
            )
            if len(relations) < num_relations_ckpt:
                for i in range(len(relations), num_relations_ckpt):
                    relations.append(f"unknown_{i}")
            else:
                relations = relations[:num_relations_ckpt]
            relation_to_id = {rel: i for i, rel in enumerate(relations)}

    tokenizer = BertTokenizer.from_pretrained(LOCAL_BERT_PATH)
    special_tokens = {"additional_special_tokens": ["[E1]", "[/E1]", "[E2]", "[/E2]"]}
    tokenizer.add_special_tokens(special_tokens)
    e1_id = tokenizer.convert_tokens_to_ids('[E1]')
    e2_id = tokenizer.convert_tokens_to_ids('[E2]')

    model = REModel(num_relations=len(relations), e1_id=e1_id, e2_id=e2_id)
    model.bert.resize_token_embeddings(len(tokenizer))
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    print(f"Loaded model weights: {model_path}")

    return model, tokenizer, relations, relation_to_id, device


def extract_relations_from_data(file_path):
    relations = set()
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                for spo in data.get("spo_list", []):
                    rel = spo.get("predicate")
                    if rel is not None:
                        relations.add(rel)
            except (json.JSONDecodeError, KeyError):
                continue

    relations = sorted(list(relations))
    relation_to_id = {rel: i for i, rel in enumerate(relations)}
    return relations, relation_to_id


def evaluate_model(
    model,
    tokenizer,
    relations,
    relation_to_id,
    device,
    examples,
    batch_size=16,
    max_length=128,
    min_prob=0.0,
):
    dataset = REEvalDataset(examples, tokenizer, relation_to_id, max_length=max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size)

    all_labels = []
    all_preds = []

    no_rel_id = relation_to_id.get(NO_RELATION_LABEL, None)
    if min_prob > 0.0 and no_rel_id is None:
        print(f"Warning: min_prob > 0 but '{NO_RELATION_LABEL}' not in relations; threshold ignored.")
        min_prob = 0.0

    model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            if min_prob > 0.0 and no_rel_id is not None:
                probs = torch.softmax(logits, dim=1)
                max_probs, preds = torch.max(probs, dim=1)
                preds = preds.clone()
                preds[max_probs < min_prob] = no_rel_id
            else:
                preds = torch.argmax(logits, dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    micro_f1 = f1_score(all_labels, all_preds, average="micro", zero_division=0)
    macro_f1_wo_no = _f1_without_no_relation(all_labels, all_preds, relations)

    if no_rel_id is not None:
        pred_non_no = sum(1 for p in all_preds if p != no_rel_id) / max(len(all_preds), 1)
        gold_non_no = sum(1 for y in all_labels if y != no_rel_id) / max(len(all_labels), 1)
        pred_no = sum(1 for p in all_preds if p == no_rel_id)
        tp_no = sum(1 for p, y in zip(all_preds, all_labels) if p == no_rel_id and y == no_rel_id)
        precision_no = tp_no / max(pred_no, 1)
        pred_non_no_cnt = sum(1 for p in all_preds if p != no_rel_id)
        tp_non_no = sum(1 for p, y in zip(all_preds, all_labels) if p != no_rel_id and p == y)
        precision_non_no = tp_non_no / max(pred_non_no_cnt, 1)
    else:
        pred_non_no = None
        gold_non_no = None
        precision_no = None
        precision_non_no = None

    print("\n===== Generalization Evaluation =====")
    print(f"Samples: {len(all_labels)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Micro F1: {micro_f1:.4f}")
    print(f"Macro F1 (no_relation excluded): {macro_f1_wo_no:.4f}")
    if min_prob > 0.0:
        print(f"min_prob threshold: {min_prob:.4f}")
    if pred_non_no is not None:
        print(f"Pred non-no_relation ratio: {pred_non_no:.4f}")
        print(f"Gold non-no_relation ratio: {gold_non_no:.4f}")
        print(f"no_relation precision: {precision_no:.4f}")
        print(f"non-no_relation precision: {precision_non_no:.4f}")

    print("\n===== Classification Report =====")
    labels = sorted(set(all_labels) | set(all_preds))
    print(
        classification_report(
            all_labels,
            all_preds,
            labels=labels,
            target_names=[relations[i] for i in labels],
            digits=4,
            zero_division=0,
        )
    )


def main():
    set_seed(SEED)

    parser = argparse.ArgumentParser(description="Evaluate RE model on generalization dataset")
    parser.add_argument("--model_path", default="best_re_model.pt")
    parser.add_argument("--eval_file", default=V1_EVAL_FILE)
    parser.add_argument("--add_negative", action="store_true", default=ADD_NEGATIVE)
    parser.add_argument("--negative_ratio", type=float, default=NEGATIVE_RATIO)
    parser.add_argument("--max_neg_per_sentence", type=int, default=MAX_NEG_PER_SENTENCE)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max_length", type=int, default=MAX_LENGTH)
    parser.add_argument("--min_prob", type=float, default=0.0, help="min probability to keep a predicted relation")
    parser.add_argument("--scan_min_prob", action="store_true", help="scan min_prob thresholds")
    parser.add_argument("--scan_from", type=float, default=0.0)
    parser.add_argument("--scan_to", type=float, default=0.9)
    parser.add_argument("--scan_step", type=float, default=0.05)
    args = parser.parse_args()

    if not os.path.exists(args.eval_file):
        print(f"Eval file not found: {args.eval_file}")
        sys.exit(1)

    model, tokenizer, relations, relation_to_id, device = load_model_for_testing(args.model_path)

    data = load_data(args.eval_file)
    examples = process_data_for_re(
        data,
        negative_ratio=args.negative_ratio,
        add_negative=args.add_negative,
        max_neg_per_sentence=args.max_neg_per_sentence
    )

    # Map unknown relations to no_relation for domain-specific evaluation
    if NO_RELATION_LABEL not in relation_to_id:
        print(f"Cannot map unknown relations: missing label '{NO_RELATION_LABEL}' in model relations")
        sys.exit(1)

    mapped = 0
    for ex in examples:
        if ex["relation"] not in relation_to_id:
            ex["relation"] = NO_RELATION_LABEL
            mapped += 1
    if mapped > 0:
        print(f"Mapped {mapped} examples with unknown relations to {NO_RELATION_LABEL}")

    if args.scan_min_prob:
        dataset = REEvalDataset(examples, tokenizer, relation_to_id, max_length=args.max_length)
        dataloader = DataLoader(dataset, batch_size=args.batch_size)
        logits, labels = _collect_logits(model, dataloader, device)

        if args.scan_step <= 0:
            print("scan_step must be > 0")
            sys.exit(1)
        thresholds = np.arange(args.scan_from, args.scan_to + 1e-9, args.scan_step)
        results = []
        for t in thresholds:
            metrics = _metrics_from_logits(
                logits, labels, relations, relation_to_id, min_prob=float(t)
            )
            avg_precision = None
            if metrics["precision_no"] is not None and metrics["precision_non_no"] is not None:
                avg_precision = (metrics["precision_no"] + metrics["precision_non_no"]) / 2.0
            results.append((float(t), metrics, avg_precision))

        print("\n===== min_prob Scan =====")
        print("min_prob\tP_no_relation\tP_non_no_relation\tavg_precision\tpred_non_ratio\tgold_non_ratio")
        for t, metrics, avg_precision in results:
            p_no = metrics["precision_no"]
            p_non = metrics["precision_non_no"]
            pred_ratio = metrics["pred_non_no_ratio"]
            gold_ratio = metrics["gold_non_no_ratio"]
            p_no_s = f"{p_no:.4f}" if p_no is not None else "NA"
            p_non_s = f"{p_non:.4f}" if p_non is not None else "NA"
            avg_s = f"{avg_precision:.4f}" if avg_precision is not None else "NA"
            pred_s = f"{pred_ratio:.4f}" if pred_ratio is not None else "NA"
            gold_s = f"{gold_ratio:.4f}" if gold_ratio is not None else "NA"
            print(f"{t:.2f}\t{p_no_s}\t{p_non_s}\t{avg_s}\t{pred_s}\t{gold_s}")

        best = max((r for r in results if r[2] is not None), key=lambda x: x[2], default=None)
        if best is not None:
            t, metrics, avg_precision = best
            print("\nBest by avg_precision:")
            print(
                f"min_prob={t:.2f} avg_precision={avg_precision:.4f} "
                f"P_no_relation={metrics['precision_no']:.4f} "
                f"P_non_no_relation={metrics['precision_non_no']:.4f}"
            )
        return

    evaluate_model(
        model,
        tokenizer,
        relations,
        relation_to_id,
        device,
        examples,
        batch_size=args.batch_size,
        max_length=args.max_length,
        min_prob=args.min_prob,
    )


if __name__ == "__main__":
    main()
