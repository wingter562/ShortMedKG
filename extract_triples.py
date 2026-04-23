import argparse
import json
import os
import re
import sys
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
from torch.optim import AdamW  # noqa: F401 (kept for parity with torch install)
from transformers import BertModel, BertTokenizer, BertTokenizerFast

try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None


DEFAULT_NER_MODEL_DIR = "./ner_model"
DEFAULT_RE_MODEL_DIR = "./re_model"
DEFAULT_RE_MODEL_PATH = "./best_re_model.pt"
DEFAULT_BERT_PATH = "./bert-base-chinese/"
DEFAULT_RE_TRAIN_FILE = "./data/CMeIE-V2/CMeIE-V2_train.jsonl"
RE_SPECIAL_TOKENS = {"additional_special_tokens": ["[E1]", "[/E1]", "[E2]", "[/E2]"]}
DEFAULT_MAX_TRIPLES_PER_TEXT = 10
NO_RELATION_LABEL = "no_relation"
DEFAULT_NER_MIN_SCORE = 0.7
DEFAULT_POP_MIN_SCORE = 0.5
DEFAULT_RE_MIN_SCORE = 0.85
DEFAULT_MAX_PAIR_DIST = 30
DEFAULT_MAX_POP_PAIR_DIST = 120

_NUMERIC_RE = re.compile(r"^[0-9]+(\.[0-9]+)?%?$")
_PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)
ENTITY_TYPES = ["dis", "sym", "dru", "pro", "bod", "mic", "ite", "equ", "dep", "pop"]
_DRUG_LIST_PATTERNS = [
    re.compile(r"(?:可以通过|可通过|可用|可以用|可采取|可采用)?(?:下列|以下|如下)?药物(?:治疗|用药|处理|干预)?[:：]\s*(?P<items>[^。；\n]*)"),
    re.compile(r"(?:药物治疗|用药治疗|治疗用药|治疗药物)(?:包括|为|有)?[:：]\s*(?P<items>[^。；\n]*)"),
]
_LIST_SEPARATORS = set("、，,;；")


def load_jsonl_lines(path: str) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def normalize_input_entities(text: str, entities: List[Dict]) -> List[Dict]:
    normalized = []
    for ent in entities or []:
        if not isinstance(ent, dict):
            continue
        ent_text = ent.get("text") or ent.get("entity")
        ent_type = ent.get("type")
        start = ent.get("start", ent.get("start_idx"))
        end = ent.get("end", ent.get("end_idx"))
        if not isinstance(ent_text, str) or not ent_text or not isinstance(ent_type, str):
            continue
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if start < 0 or start >= len(text):
            continue

        end_exclusive = None
        if start <= end < len(text) and text[start : end + 1] == ent_text:
            end_exclusive = end + 1
        elif start < end <= len(text) and text[start:end] == ent_text:
            end_exclusive = end
        elif text.startswith(ent_text, start):
            end_exclusive = start + len(ent_text)

        if end_exclusive is None or end_exclusive > len(text):
            continue

        normalized.append(
            {
                "text": ent_text,
                "start": start,
                "end": end_exclusive,
                "type": ent_type,
                "score": float(ent.get("score", ent.get("probability", 1.0))),
            }
        )
    return normalized


def load_texts(input_path: str, max_samples: int = 0) -> List[Dict]:
    data = []
    for line in load_jsonl_lines(input_path):
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                text = obj.get("text") or obj.get("sentence")
                if text:
                    item = {"text": text}
                    entities = obj.get("entities")
                    if isinstance(entities, list) and entities:
                        item["entities"] = normalize_input_entities(text, entities)
                    data.append(item)
            elif isinstance(obj, str):
                data.append({"text": obj})
        except json.JSONDecodeError:
            data.append({"text": line})
        if max_samples and len(data) >= max_samples:
            break
    return data


def iter_with_progress(items, desc: str, enabled: bool, every: int = 50):
    if not enabled:
        for x in items:
            yield x
        return
    total = len(items) if hasattr(items, "__len__") else None
    if tqdm is not None:
        for x in tqdm(items, total=total, desc=desc):
            yield x
        return
    for i, x in enumerate(items, 1):
        if i == 1 or (total and i == total) or i % every == 0:
            if total:
                print(f"\r{desc}: {i}/{total}", end="", file=sys.stderr)
            else:
                print(f"\r{desc}: {i}", end="", file=sys.stderr)
        yield x
    print(file=sys.stderr)


def build_relation_labels(train_file: str) -> Tuple[List[str], Dict[str, int]]:
    relations = set()
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            for spo in item.get("spo_list", []):
                rel = spo.get("predicate")
                if rel:
                    relations.add(rel)
    relations = sorted(relations)
    return relations, {r: i for i, r in enumerate(relations)}


class REModel(nn.Module):
    def __init__(self, num_relations: int, bert_path: str, e1_id: Optional[int] = None, e2_id: Optional[int] = None):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_path)
        self.dropout = nn.Dropout(0.1)
        self.e1_id = e1_id
        self.e2_id = e2_id
        self.classifier = nn.Linear(self.bert.config.hidden_size * 2, num_relations)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state

        if self.e1_id is None or self.e2_id is None:
            pooled = outputs.pooler_output
            pooled = torch.cat([pooled, pooled], dim=1)
        else:
            e1_vecs = []
            e2_vecs = []
            for i in range(hidden.size(0)):
                e1_pos = (input_ids[i] == self.e1_id).nonzero(as_tuple=False)
                e1_idx = int(e1_pos[0].item()) if e1_pos.numel() else 0
                e2_pos = (input_ids[i] == self.e2_id).nonzero(as_tuple=False)
                e2_idx = int(e2_pos[0].item()) if e2_pos.numel() else 0
                e1_vecs.append(hidden[i, e1_idx])
                e2_vecs.append(hidden[i, e2_idx])
            e1_vecs = torch.stack(e1_vecs, dim=0)
            e2_vecs = torch.stack(e2_vecs, dim=0)
            pooled = torch.cat([e1_vecs, e2_vecs], dim=1)

        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits


class BertMultiHeadNER(nn.Module):
    def __init__(self, bert_path: str, num_base_labels: int, num_pop_labels: int):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_path)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.base_classifier = nn.Linear(hidden, num_base_labels)
        self.pop_classifier = nn.Linear(hidden, num_pop_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq_output = self.dropout(outputs.last_hidden_state)
        base_logits = self.base_classifier(seq_output)
        pop_logits = self.pop_classifier(seq_output)
        return {"base_logits": base_logits, "pop_logits": pop_logits}


def load_ner(ner_model_dir: str, bert_path: str):
    tokenizer = BertTokenizerFast.from_pretrained(ner_model_dir)

    with open(os.path.join(ner_model_dir, "base_labels.json"), "r", encoding="utf-8") as f:
        base_labels = json.load(f)
    with open(os.path.join(ner_model_dir, "pop_labels.json"), "r", encoding="utf-8") as f:
        pop_labels = json.load(f)

    base_label2id = {l: i for i, l in enumerate(base_labels)}
    pop_label2id = {l: i for i, l in enumerate(pop_labels)}
    base_id2label = {i: l for l, i in base_label2id.items()}
    pop_id2label = {i: l for l, i in pop_label2id.items()}

    model = BertMultiHeadNER(
        bert_path=bert_path,
        num_base_labels=len(base_labels),
        num_pop_labels=len(pop_labels),
    )

    state = torch.load(os.path.join(ner_model_dir, "pytorch_model.bin"), map_location="cpu")
    model.load_state_dict(state, strict=True)

    return tokenizer, model, base_id2label, pop_id2label


def _strip_module_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state:
        return state
    first_key = next(iter(state.keys()))
    if first_key.startswith("module."):
        return {k.replace("module.", "", 1): v for k, v in state.items()}
    return state


def _load_relations_from_dir(model_dir: str) -> Dict[int, str]:
    rel_path = os.path.join(model_dir, "relations.json")
    if not os.path.exists(rel_path):
        return {}
    with open(rel_path, "r", encoding="utf-8") as f:
        rel_to_id = json.load(f)
    id2rel = {int(v): k for k, v in rel_to_id.items()}
    return id2rel


def load_re(
    bert_path: str,
    re_model_path: str,
    re_train_file: str,
    re_model_dir: str,
) -> Tuple[BertTokenizer, REModel, Dict[int, str]]:
    id2rel = _load_relations_from_dir(re_model_dir)
    if not id2rel:
        relations, _ = build_relation_labels(re_train_file)
        id2rel = {i: r for i, r in enumerate(relations)}

    re_tokenizer = BertTokenizer.from_pretrained(bert_path)
    re_tokenizer.add_special_tokens(RE_SPECIAL_TOKENS)
    e1_id = re_tokenizer.convert_tokens_to_ids("[E1]")
    e2_id = re_tokenizer.convert_tokens_to_ids("[E2]")

    state = torch.load(re_model_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = _strip_module_prefix(state)

    ckpt_vocab = None
    if "bert.embeddings.word_embeddings.weight" in state:
        ckpt_vocab = state["bert.embeddings.word_embeddings.weight"].shape[0]

    re_model = REModel(num_relations=len(id2rel), bert_path=bert_path, e1_id=e1_id, e2_id=e2_id)

    # Align embedding sizes for loading
    if ckpt_vocab is not None and re_model.bert.embeddings.word_embeddings.weight.shape[0] != ckpt_vocab:
        re_model.bert.resize_token_embeddings(ckpt_vocab)

    incompatible = re_model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(f"[RE] load_state_dict missing keys: {len(incompatible.missing_keys)}")
        print(f"[RE] load_state_dict unexpected keys: {len(incompatible.unexpected_keys)}")

    # If tokenizer size differs, resize after loading (new tokens get random init)
    if ckpt_vocab is not None and len(re_tokenizer) != ckpt_vocab:
        print(
            f"[RE] Warning: tokenizer vocab size {len(re_tokenizer)} "
            f"!= checkpoint vocab size {ckpt_vocab}. Resizing embeddings to tokenizer size."
        )
        re_model.bert.resize_token_embeddings(len(re_tokenizer))

    return re_tokenizer, re_model, id2rel


def build_default_type_allowlist() -> List[Tuple[str, str]]:
    # Generic medical pairs centered on disease and procedure-related texts
    dis_pairs = [
        ("dis", "dis"),
        ("dis", "sym"),
        ("dis", "dru"),
        ("dis", "pro"),
        ("dis", "bod"),
        ("dis", "mic"),
        ("dis", "ite"),
        ("dis", "equ"),
        ("dis", "dep"),
        ("dis", "pop"),
    ]
    pro_pairs = [
        ("pro", "pro"),
        ("pro", "ite"),
        ("pro", "equ"),
        ("pro", "bod"),
        ("pro", "mic"),
        ("pro", "dep"),
        ("pro", "dru"),
    ]
    allow = set(dis_pairs + pro_pairs)
    for a, b in dis_pairs + pro_pairs:
        allow.add((b, a))
    return sorted(allow)


def build_relation_type_allowlist() -> Dict[str, set]:
    allow: Dict[str, set] = {}
    # "多发群体" may come from dedicated population NER ("pop") or legacy epidemiology-like spans ("ite").
    allow["多发群体"] = {("dis", "pop"), ("dis", "ite")}
    # 同义词：同类型
    allow["同义词"] = {(t, t) for t in ENTITY_TYPES}
    # 疾病相关
    allow["病理分型"] = {("dis", "dis")}
    allow["临床表现"] = {("dis", "sym")}
    allow["相关（症状）"] = {("dis", "sym")}
    allow["病因"] = {("dis", "dis"), ("dis", "mic"), ("dis", "ite"), ("dis", "bod")}
    allow["发病部位"] = {("dis", "bod")}
    allow["转移部位"] = {("dis", "bod")}
    allow["外侵部位"] = {("dis", "bod")}
    allow["侵及周围组织转移的症状"] = {("dis", "sym")}
    allow["发病年龄"] = {("dis", "ite")}
    allow["发病率"] = {("dis", "ite")}
    allow["死亡率"] = {("dis", "ite")}
    allow["预后生存率"] = {("dis", "ite")}
    allow["预后状况"] = {("dis", "ite")}
    allow["发病性别倾向"] = {("dis", "ite")}
    allow["多发地区"] = {("dis", "ite")}
    allow["多发季节"] = {("dis", "ite")}
    allow["就诊科室"] = {("dis", "dep")}
    allow["鉴别诊断"] = {("dis", "dis")}
    allow["相关（导致）"] = {("dis", "dis")}
    allow["相关（转化）"] = {("dis", "dis")}
    allow["风险评估因素"] = {("dis", "dis"), ("dis", "ite")}
    allow["高危因素"] = {("dis", "dis"), ("dis", "ite")}

    # 治疗/检查/筛查
    allow["药物治疗"] = {("dis", "dru")}
    allow["辅助治疗"] = {("dis", "pro")}
    allow["手术治疗"] = {("dis", "pro")}
    allow["放射治疗"] = {("dis", "pro")}
    allow["化疗"] = {("dis", "pro")}
    allow["筛查"] = {("dis", "pro")}

    allow["实验室检查"] = {("dis", "pro"), ("dis", "equ")}
    allow["影像学检查"] = {("dis", "pro"), ("dis", "equ")}
    allow["内窥镜检查"] = {("dis", "pro"), ("dis", "equ")}
    allow["组织学检查"] = {("dis", "pro"), ("dis", "equ")}
    allow["辅助检查"] = {("dis", "pro"), ("dis", "equ")}

    return allow


def dedup_entities_by_text(entities: List[Dict]) -> List[Dict]:
    best: Dict[Tuple[str, str], Dict] = {}
    for e in entities:
        key = (e["text"], e["type"])
        if key not in best:
            best[key] = e
            continue
        if e["score"] > best[key]["score"]:
            best[key] = e
        elif e["score"] == best[key]["score"] and e["start"] < best[key]["start"]:
            best[key] = e
    return list(best.values())


def dedup_triples(triples: List[Dict]) -> List[Dict]:
    best: Dict[Tuple[str, str, str], Dict] = {}
    for t in triples:
        key = (t["subject"], t["object"], t["predicate"])
        if key not in best or t["re_score"] > best[key]["re_score"]:
            best[key] = t
    return list(best.values())


def _is_valid_entity(text: str) -> bool:
    t = text.strip()
    if len(t) < 2:
        return False
    if _NUMERIC_RE.fullmatch(t):
        return False
    if _PUNCT_RE.fullmatch(t):
        return False
    return True


def _split_list_items(segment: str) -> List[Tuple[str, int, int]]:
    items: List[Tuple[str, int, int]] = []
    start = 0
    for i, ch in enumerate(segment):
        if ch in _LIST_SEPARATORS:
            items.append((segment[start:i], start, i))
            start = i + 1
    items.append((segment[start:], start, len(segment)))
    return items


def extract_drug_list_entities(text: str, min_score: float) -> List[Dict]:
    entities: List[Dict] = []
    if not text:
        return entities
    for pat in _DRUG_LIST_PATTERNS:
        for match in pat.finditer(text):
            items_text = match.group("items") or ""
            if not items_text.strip():
                continue
            items_start = match.start("items")
            for raw_item, local_start, _local_end in _split_list_items(items_text):
                cleaned = raw_item.strip(" \t\r\n\"'“”‘’()（）[]【】")
                cleaned = cleaned.strip("。.;；，,、")
                if not cleaned:
                    continue
                if not _is_valid_entity(cleaned):
                    continue
                rel = raw_item.find(cleaned)
                if rel < 0:
                    rel = 0
                start = items_start + local_start + rel
                end = start + len(cleaned)
                if 0 <= start < end <= len(text):
                    entities.append(
                        {
                            "text": cleaned,
                            "start": start,
                            "end": end,
                            "type": "dru",
                            "score": min_score,
                        }
                    )
    return entities


def _is_cjk(s: str) -> bool:
    for ch in s:
        if "\u4e00" <= ch <= "\u9fff":
            return True
    return False


def _is_ascii(s: str) -> bool:
    return all(ord(ch) < 128 for ch in s)


def _keep_synonym_direction(a: str, b: str) -> bool:
    # Prefer Chinese -> non-Chinese, then ASCII -> non-ASCII, else lexicographic
    a_cjk = _is_cjk(a)
    b_cjk = _is_cjk(b)
    if a_cjk != b_cjk:
        return a_cjk
    a_ascii = _is_ascii(a)
    b_ascii = _is_ascii(b)
    if a_ascii != b_ascii:
        return a_ascii
    return a <= b


def decode_entities(text: str, labels: List[str], scores: List[float], min_score: float) -> List[Dict]:
    entities = []
    i = 0
    while i < len(labels):
        label = labels[i]
        if label.startswith("B-"):
            ent_type = label[2:]
            start = i
            score_list = [scores[i]]
            i += 1
            while i < len(labels) and labels[i] == f"I-{ent_type}":
                score_list.append(scores[i])
                i += 1
            end = i
            ent_text = text[start:end]
            ent_score = sum(score_list) / len(score_list)
            if ent_score >= min_score:
                entities.append(
                    {
                        "text": ent_text,
                        "start": start,
                        "end": end,
                        "type": ent_type,
                        "score": ent_score,
                    }
                )
        elif label.startswith("I-"):
            # Treat isolated I as B
            ent_type = label[2:]
            start = i
            score_list = [scores[i]]
            i += 1
            while i < len(labels) and labels[i] == f"I-{ent_type}":
                score_list.append(scores[i])
                i += 1
            end = i
            ent_text = text[start:end]
            ent_score = sum(score_list) / len(score_list)
            if ent_score >= min_score:
                entities.append(
                    {
                        "text": ent_text,
                        "start": start,
                        "end": end,
                        "type": ent_type,
                        "score": ent_score,
                    }
                )
        else:
            i += 1
    return entities


def predict_ner(
    text: str,
    tokenizer: BertTokenizerFast,
    model: nn.Module,
    base_id2label: Dict[int, str],
    pop_id2label: Dict[int, str],
    device: torch.device,
    max_length: int,
    overlap: int,
    min_score: float,
    pop_min_score: float,
) -> List[Dict]:
    if not text:
        return []

    chunk_size = max_length - 2
    if chunk_size <= 0:
        return []

    model.eval()
    entities_all: Dict[Tuple[int, int, str], Dict] = {}

    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]

        chars = list(chunk)
        encoding = tokenizer(
            chars,
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors="pt",
        )
        word_ids = encoding.word_ids(batch_index=0)
        encoding = {k: v.to(device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = model(
                input_ids=encoding["input_ids"],
                attention_mask=encoding["attention_mask"],
            )
            base_logits = outputs["base_logits"][0]
            pop_logits = outputs["pop_logits"][0]

            base_probs = torch.softmax(base_logits, dim=-1)
            pop_probs = torch.softmax(pop_logits, dim=-1)

            base_pred_ids = torch.argmax(base_probs, dim=-1).cpu().tolist()
            pop_pred_ids = torch.argmax(pop_probs, dim=-1).cpu().tolist()

            base_prob_vals = base_probs.max(dim=-1).values.cpu().tolist()
            pop_prob_vals = pop_probs.max(dim=-1).values.cpu().tolist()

        base_labels = ["O"] * len(chars)
        base_scores = [0.0] * len(chars)
        pop_labels = ["O"] * len(chars)
        pop_scores = [0.0] * len(chars)
        seen = set()
        for idx, word_id in enumerate(word_ids):
            if word_id is None or word_id in seen:
                continue
            seen.add(word_id)
            if word_id < len(chars):
                base_labels[word_id] = base_id2label[base_pred_ids[idx]]
                base_scores[word_id] = base_prob_vals[idx]

                pop_labels[word_id] = pop_id2label[pop_pred_ids[idx]]
                pop_scores[word_id] = pop_prob_vals[idx]

        ents = []
        ents.extend(decode_entities(chunk, base_labels, base_scores, min_score))
        ents.extend(decode_entities(chunk, pop_labels, pop_scores, pop_min_score))
        for ent in ents:
            global_start = ent["start"] + start
            global_end = ent["end"] + start
            key = (global_start, global_end, ent["type"])
            ent_out = {
                "text": ent["text"],
                "start": global_start,
                "end": global_end,
                "type": ent["type"],
                "score": ent["score"],
            }
            # keep highest score if duplicate
            if key not in entities_all or entities_all[key]["score"] < ent_out["score"]:
                entities_all[key] = ent_out

        if end == len(text):
            break
        start = max(0, end - overlap)

    entities = list(entities_all.values())
    entities = [e for e in entities if _is_valid_entity(e["text"])]
    return entities


def mark_entities(text: str, s1: int, e1: int, s2: int, e2: int) -> str:
    if s1 == s2 and e1 == e2:
        return ""
    if s1 <= s2:
        text = text[:s2] + "[E2]" + text[s2:e2] + "[/E2]" + text[e2:]
        text = text[:s1] + "[E1]" + text[s1:e1] + "[/E1]" + text[e1:]
    else:
        text = text[:s1] + "[E1]" + text[s1:e1] + "[/E1]" + text[e1:]
        text = text[:s2] + "[E2]" + text[s2:e2] + "[/E2]" + text[e2:]
    return text


def generate_pairs(
    entities: List[Dict],
    max_dist: int,
    pop_max_dist: int,
    max_pairs: int,
    type_allowlist: List[Tuple[str, str]],
) -> List[Tuple[int, int]]:
    pairs = []
    allow = set(type_allowlist) if type_allowlist else None
    for i, e1 in enumerate(entities):
        for j, e2 in enumerate(entities):
            if i == j:
                continue
            if allow and (e1["type"], e2["type"]) not in allow:
                continue
            # skip overlap
            if not (e1["end"] <= e2["start"] or e2["end"] <= e1["start"]):
                continue
            if max_dist > 0:
                pair_max_dist = max_dist
                if "pop" in {e1["type"], e2["type"]} and pop_max_dist > 0:
                    pair_max_dist = pop_max_dist
                if e1["end"] <= e2["start"]:
                    dist = e2["start"] - e1["end"]
                else:
                    dist = e1["start"] - e2["end"]
                if dist > pair_max_dist:
                    continue
            pairs.append((i, j))

    if max_pairs > 0 and len(pairs) > max_pairs:
        pairs = pairs[:max_pairs]
    return pairs


def predict_relations(
    text: str,
    entities: List[Dict],
    pairs: List[Tuple[int, int]],
    re_model: nn.Module,
    re_tokenizer: BertTokenizer,
    id2rel: Dict[int, str],
    rel_type_allowlist: Dict[str, set],
    device: torch.device,
    max_length: int,
    min_score: float,
    batch_size: int,
) -> List[Dict]:
    triples = []
    if not pairs:
        return triples

    re_model.eval()
    marked_texts = []
    pair_info = []
    for i, j in pairs:
        e1 = entities[i]
        e2 = entities[j]
        marked = mark_entities(text, e1["start"], e1["end"], e2["start"], e2["end"])
        if not marked:
            continue
        marked_texts.append(marked)
        pair_info.append((e1, e2))

    for idx in range(0, len(marked_texts), batch_size):
        batch_texts = marked_texts[idx : idx + batch_size]
        batch_pairs = pair_info[idx : idx + batch_size]

        enc = re_tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = re_model(enc["input_ids"], enc["attention_mask"])
            probs = torch.softmax(logits, dim=-1)
            max_probs, pred_ids = torch.max(probs, dim=-1)

        for (e1, e2), score, pred_id in zip(batch_pairs, max_probs.cpu().tolist(), pred_ids.cpu().tolist()):
            if score < min_score:
                continue
            rel = id2rel[pred_id]
            if rel == NO_RELATION_LABEL:
                continue
            if rel == "同义词" and not _keep_synonym_direction(e1["text"], e2["text"]):
                continue
            if rel_type_allowlist:
                allowed = rel_type_allowlist.get(rel)
                if allowed is not None and (e1["type"], e2["type"]) not in allowed:
                    continue
            triples.append(
                {
                    "subject": e1["text"],
                    "subject_type": e1["type"],
                    "subject_span": [e1["start"], e1["end"]],
                    "object": e2["text"],
                    "object_type": e2["type"],
                    "object_span": [e2["start"], e2["end"]],
                    "predicate": rel,
                    "ner_score": float(min(e1["score"], e2["score"])),
                    "re_score": float(score),
                }
            )
    return triples


def main():
    parser = argparse.ArgumentParser(description="End-to-end NER+RE triple extractor")
    parser.add_argument("--input", required=True, help="Input file (.jsonl or text). Each line: json with text or raw text.")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--ner_model", default=DEFAULT_NER_MODEL_DIR, help="NER model directory")
    parser.add_argument("--re_model", default=DEFAULT_RE_MODEL_PATH, help="RE model .pt path")
    parser.add_argument("--re_model_dir", default=DEFAULT_RE_MODEL_DIR, help="RE model directory with relations.json")
    parser.add_argument("--bert_path", default=DEFAULT_BERT_PATH, help="Local bert-base-chinese path")
    parser.add_argument("--re_train_file", default=DEFAULT_RE_TRAIN_FILE, help="CMeIE-V2 train jsonl to build relation labels")
    parser.add_argument("--max_samples", type=int, default=0, help="Max samples to process (0 = all)")

    parser.add_argument("--ner_max_length", type=int, default=256)
    parser.add_argument("--ner_overlap", type=int, default=50)
    parser.add_argument("--ner_min_score", type=float, default=DEFAULT_NER_MIN_SCORE)
    parser.add_argument("--pop_min_score", type=float, default=DEFAULT_POP_MIN_SCORE)

    parser.add_argument("--re_max_length", type=int, default=128)
    parser.add_argument("--re_min_score", type=float, default=DEFAULT_RE_MIN_SCORE)
    parser.add_argument("--re_batch_size", type=int, default=16)
    parser.add_argument("--max_pair_dist", type=int, default=DEFAULT_MAX_PAIR_DIST)
    parser.add_argument("--max_pop_pair_dist", type=int, default=DEFAULT_MAX_POP_PAIR_DIST)
    parser.add_argument("--max_pairs", type=int, default=400)
    parser.add_argument("--max_triples_per_text", type=int, default=DEFAULT_MAX_TRIPLES_PER_TEXT)
    parser.add_argument("--allow_all_types", action="store_true", help="Disable default medical type allowlist")
    parser.add_argument("--no_dedup_entities", action="store_true", help="Do not deduplicate entities by text+type")
    parser.add_argument("--disable_rel_type_filter", action="store_true", help="Disable relation-entity type filter")
    parser.add_argument("--no_progress", action="store_true", help="Disable progress output")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load input
    samples = load_texts(args.input, max_samples=args.max_samples)
    if not samples:
        print("No input samples found.")
        return

    need_ner = any(not item.get("entities") for item in samples)

    ner_tokenizer = None
    ner_model = None
    base_id2label = None
    pop_id2label = None
    if need_ner:
        ner_tokenizer, ner_model, base_id2label, pop_id2label = load_ner(args.ner_model, args.bert_path)
        ner_model.to(device)

    # Load RE
    re_tokenizer, re_model, id2rel = load_re(args.bert_path, args.re_model, args.re_train_file, args.re_model_dir)
    re_model.to(device)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out_f:
        for item in iter_with_progress(samples, desc="Extracting", enabled=not args.no_progress):
            text = item["text"]
            entities = item.get("entities") or []
            if not entities:
                entities = predict_ner(
                    text,
                    ner_tokenizer,
                    ner_model,
                    base_id2label,
                    pop_id2label,
                    device,
                    max_length=args.ner_max_length,
                    overlap=args.ner_overlap,
                    min_score=args.ner_min_score,
                    pop_min_score=args.pop_min_score,
                )
            # Rule-based补充：从“药物治疗: A、B、C”这类列表中抽取药物实体
            entities.extend(extract_drug_list_entities(text, min_score=args.ner_min_score))

            # Optional: sort entities by score to keep best N if max_pairs is small
            entities = sorted(entities, key=lambda x: x["score"], reverse=True)
            if not args.no_dedup_entities:
                entities = dedup_entities_by_text(entities)

            type_allowlist = [] if args.allow_all_types else build_default_type_allowlist()
            pairs = generate_pairs(
                entities,
                max_dist=args.max_pair_dist,
                pop_max_dist=args.max_pop_pair_dist,
                max_pairs=args.max_pairs,
                type_allowlist=type_allowlist,
            )
            rel_type_allow = {} if args.disable_rel_type_filter else build_relation_type_allowlist()
            triples = predict_relations(
                text,
                entities,
                pairs,
                re_model,
                re_tokenizer,
                id2rel,
                rel_type_allow,
                device,
                max_length=args.re_max_length,
                min_score=args.re_min_score,
                batch_size=args.re_batch_size,
            )

            triples = dedup_triples(triples)
            triples = sorted(triples, key=lambda x: x["re_score"], reverse=True)
            if args.max_triples_per_text > 0:
                triples = triples[: args.max_triples_per_text]

            out_obj = {"text": text, "triples": triples}
            out_f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
