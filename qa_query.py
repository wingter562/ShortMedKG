import argparse
import os
import json
import re
from functools import lru_cache
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import (
    BertConfig,
    BertModel,
    BertTokenizerFast,
    BertForTokenClassification,
    BertForSequenceClassification,
)

try:
    from neo4j import GraphDatabase
except Exception:  # pragma: no cover
    GraphDatabase = None
try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None


DEFAULT_NER_MODEL_DIR = "./ner_model"
DEFAULT_INTENT_MODEL_DIR = "./cmid_intent_model"
DEFAULT_INTENT_MAPPING = "./cmid_intent_mapping.json"
INTENT_CONF_THRESHOLD = 0.4
DEFAULT_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_NEO4J_USER = "YOUR-USERNAME"
DEFAULT_NEO4J_PASSWORD = "YOUR-NEO4J-PASSWORD"
DEFAULT_LLM_BASE_URL = "YOUR-BASE-URL"
DEFAULT_LLM_MODEL = "YOUR-LLM-MODEL"
DEFAULT_LLM_API_KEY = "YOUR-API-KEY"  # TODO: paste your API key here if you don't want env vars
DEFAULT_LLM_SYSTEM_PROMPT = (
    "你是医学问答助手。若KG结果包含相关数据，请基于这些数据并结合自身知识给出简要回答；"
    "若KG结果为空或不相关，也请基于自身知识给出简要回答。请用中文，回答简洁。"
)


RELATION_RULES: List[Tuple[str, List[str]]] = [
    ("同义词", ["别名", "又叫", "也叫", "又称", "同义", "英文名", "简称"]),
    ("病理分型", ["病理分型", "分型", "类型", "分类"]),
    ("传播途径", ["传播途径", "传染途径", "传播方式", "传染方式", "怎么传播", "如何传播", "传播路径"]),
    ("发病机制", ["发病机制", "发病机理", "致病机制", "机制"]),
    ("临床表现", ["症状", "表现", "临床表现", "有什么表现", "有哪些症状", "症状是"]),
    ("病因", ["原因", "病因", "致病", "诱因", "成因", "致因", "为什么会", "怎么引起", "由什么", "因何"]),
    ("并发症", ["并发症", "并发", "合并症"]),
    ("风险评估因素", ["风险评估因素", "风险评估", "风险因素", "危险因素"]),
    ("高危因素", ["高危因素", "高危", "高风险"]),
    ("药物治疗", ["用什么药", "吃什么药", "用药", "药物治疗", "药物"]),
    ("辅助治疗", ["辅助治疗", "康复", "护理"]),
    ("手术治疗", ["手术", "手术治疗", "切除"]),
    ("放射治疗", ["放疗", "放射治疗"]),
    ("化疗", ["化疗"]),
    ("筛查", ["筛查", "筛选"]),
    ("鉴别诊断", ["鉴别", "区分", "区别", "鉴别诊断"]),
    ("影像学检查", ["影像学检查", "影像学", "影像", "CT", "MRI", "核磁", "超声", "X光"]),
    ("内窥镜检查", ["内窥镜检查", "内镜", "内窥镜"]),
    ("组织学检查", ["组织学检查", "组织学", "病理检查"]),
    ("辅助检查", ["辅助检查"]),
    ("实验室检查", ["化验", "实验室", "检验", "检测", "查什么"]),
    ("发病部位", ["部位", "发生在哪", "发病部位"]),
    ("发病年龄", ["年龄", "多大", "发病年龄"]),
    ("发病率", ["发病率", "发生率", "几率"]),
    ("死亡率", ["死亡率"]),
    ("预后状况", ["预后", "结局", "存活"]),
    ("多发地区", ["多发地区", "地区"]),
    ("多发季节", ["多发季节", "季节"]),
    ("多发群体", ["多发群体", "人群", "人群特点"]),
]

CAUSE_PATTERNS = [
    r"因为什么",
    r"因什么",
    r"什么原因",
    r"是什么原因",
    r"是什么导致",
    r"是什么引起",
    r"为什么会",
    r"怎么引起",
    r"由什么",
    r"因何",
    r"致因",
    r"成因",
]

EFFECT_PATTERNS = [
    r"会导致",
    r"导致什么",
    r"导致了什么",
    r"会引起",
    r"引起什么",
    r"造成什么",
    r"带来什么后果",
]

TREATMENT_PATTERNS = [
    r"治疗方式",
    r"治疗方法",
    r"治疗方案",
    r"治疗手段",
    r"怎么治疗",
    r"如何治疗",
    r"如何医治",
    r"怎么治",
    r"治疗措施",
    r"治法",
    r"有哪些治疗",
    r"治疗有哪些",
]

TREATMENT_RELATIONS = ["药物治疗", "辅助治疗", "手术治疗", "放射治疗", "化疗"]


def detect_relation(question: str) -> List[str]:
    q = question.strip()
    for pat in TREATMENT_PATTERNS:
        if re.search(pat, q):
            return TREATMENT_RELATIONS
    for pat in CAUSE_PATTERNS:
        if re.search(pat, q):
            return ["病因"]
    for pat in EFFECT_PATTERNS:
        if re.search(pat, q):
            return ["相关（导致）"]
    for rel, keywords in RELATION_RULES:
        for kw in keywords:
            if kw in q:
                return [rel]
    return []


def predict_relation_bert(question: str, model_dir: str) -> Tuple[List[str], float]:
    if not os.path.isdir(model_dir):
        return [], 0.0
    model_path = model_dir
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        return [], 0.0
    tokenizer = BertTokenizerFast.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    enc = tokenizer(question, truncation=True, max_length=128, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().tolist()
    idx = int(torch.argmax(logits).item())
    label = model.config.id2label.get(idx, str(idx))
    conf = float(probs[idx]) if probs else 0.0
    return [label], conf


def load_intent_mapping(path: str) -> Dict:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_intent_mapping(intents: List[str], mapping: Dict) -> List[str]:
    if not intents or not mapping:
        return intents
    intent_to_rel = mapping.get("intent_to_relations", {})
    out: List[str] = []
    for intent in intents:
        rels = intent_to_rel.get(intent)
        if rels:
            out.extend(rels)
        else:
            out.append(intent)
    # de-dup while preserving order
    seen = set()
    dedup = []
    for r in out:
        if r not in seen:
            dedup.append(r)
            seen.add(r)
    return dedup


class BertMultiHeadNER(nn.Module):
    def __init__(self, bert_path: str, num_base_labels: int, num_pop_labels: int):
        super().__init__()
        config = BertConfig.from_pretrained(bert_path)
        self.bert = BertModel(config)
        hidden = config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.base_classifier = nn.Linear(hidden, num_base_labels)
        self.pop_classifier = nn.Linear(hidden, num_pop_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq_output = self.dropout(outputs.last_hidden_state)
        base_logits = self.base_classifier(seq_output)
        pop_logits = self.pop_classifier(seq_output)
        return {
            "base_logits": base_logits,
            "pop_logits": pop_logits,
        }


def _load_label_list(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def load_ner(ner_model_dir: str):
    tokenizer = BertTokenizerFast.from_pretrained(ner_model_dir)
    base_labels_path = os.path.join(ner_model_dir, "base_labels.json")
    pop_labels_path = os.path.join(ner_model_dir, "pop_labels.json")
    model_bin = os.path.join(ner_model_dir, "pytorch_model.bin")

    if os.path.exists(base_labels_path) and os.path.exists(model_bin):
        base_labels = _load_label_list(base_labels_path)
        pop_labels = _load_label_list(pop_labels_path) if os.path.exists(pop_labels_path) else ["O"]
        base_id2label = {i: l for i, l in enumerate(base_labels)}
        pop_id2label = {i: l for i, l in enumerate(pop_labels)}
        model = BertMultiHeadNER(
            ner_model_dir,
            num_base_labels=len(base_labels),
            num_pop_labels=len(pop_labels),
        )
        state = torch.load(model_bin, map_location="cpu")
        model.load_state_dict(state, strict=False)
        return tokenizer, model, base_id2label, pop_id2label

    model = BertForTokenClassification.from_pretrained(ner_model_dir)
    id2label = model.config.id2label
    return tokenizer, model, id2label, None


def decode_entities(text: str, labels: List[str]) -> List[Dict]:
    entities = []
    i = 0
    while i < len(labels):
        label = labels[i]
        if label.startswith("B-"):
            ent_type = label[2:]
            start = i
            i += 1
            while i < len(labels) and labels[i] == f"I-{ent_type}":
                i += 1
            end = i
            entities.append({"text": text[start:end], "type": ent_type})
        else:
            i += 1
    return entities


def _labels_from_preds(
    pred_ids: List[int],
    id2label: Dict[int, str],
    word_ids: List[int],
    text_len: int,
) -> List[str]:
    labels = ["O"] * text_len
    seen = set()
    for idx, word_id in enumerate(word_ids):
        if word_id is None or word_id in seen:
            continue
        seen.add(word_id)
        if word_id < text_len:
            labels[word_id] = id2label.get(pred_ids[idx], "O")
    return labels


def ner_extract(question: str, ner_model_dir: str) -> List[Dict]:
    tokenizer, model, id2label, pop_id2label = load_ner(ner_model_dir)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    chars = list(question)
    encoding = tokenizer(
        chars,
        is_split_into_words=True,
        truncation=True,
        max_length=256,
        padding=False,
        return_tensors="pt",
    )
    word_ids = encoding.word_ids(batch_index=0)
    encoding = {k: v.to(device) for k, v in encoding.items()}

    entities: List[Dict] = []
    with torch.no_grad():
        if pop_id2label is not None:
            outputs = model(
                input_ids=encoding["input_ids"],
                attention_mask=encoding["attention_mask"],
            )
            base_logits = outputs["base_logits"][0]
            pop_logits = outputs["pop_logits"][0]
            base_pred_ids = torch.argmax(base_logits, dim=-1).cpu().tolist()
            pop_pred_ids = torch.argmax(pop_logits, dim=-1).cpu().tolist()

            base_labels = _labels_from_preds(base_pred_ids, id2label, word_ids, len(chars))
            pop_labels = _labels_from_preds(pop_pred_ids, pop_id2label, word_ids, len(chars))
            entities.extend(decode_entities(question, base_labels))
            entities.extend(decode_entities(question, pop_labels))
        else:
            logits = model(**encoding).logits[0]
            pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()
            labels = _labels_from_preds(pred_ids, id2label, word_ids, len(chars))
            entities = decode_entities(question, labels)

    # prefer disease entities
    entities = sorted(entities, key=lambda e: (e["type"] != "dis", -len(e["text"])))
    return entities


def fallback_entities(question: str) -> List[Dict]:
    # simple fallback: longest Chinese chunk length>=2
    chunks = re.findall(r"[\u4e00-\u9fff]{2,}", question)
    if not chunks:
        return []
    chunks = sorted(set(chunks), key=len, reverse=True)
    return [{"text": chunks[0], "type": "unk"}]


def build_cypher(entity: str, relations: List[str], direction: str = "out") -> Tuple[str, Dict]:
    params = {"entity": entity}
    rel_filter = ""
    if relations:
        rel_filter = "AND r.predicate IN $rels"
        params["rels"] = relations

    if direction == "out":
        cypher = (
            "MATCH (s:Entity)-[r:REL]->(o:Entity) "
            "WHERE s.name = $entity "
            f"{rel_filter} "
            "RETURN s.name AS subject, s.type AS subject_type, "
            "r.predicate AS predicate, o.name AS object, o.type AS object_type, "
            "r.ner_score AS ner_score, r.re_score AS re_score, r.source_text AS source_text "
            "LIMIT 50"
        )
    else:
        cypher = (
            "MATCH (s:Entity)-[r:REL]->(o:Entity) "
            "WHERE o.name = $entity "
            f"{rel_filter} "
            "RETURN s.name AS subject, s.type AS subject_type, "
            "r.predicate AS predicate, o.name AS object, o.type AS object_type, "
            "r.ner_score AS ner_score, r.re_score AS re_score, r.source_text AS source_text "
            "LIMIT 50"
        )
    return cypher, params


def query_neo4j(uri: str, user: str, password: str, cypher: str, params: Dict) -> List[Dict]:
    if GraphDatabase is None:
        raise RuntimeError("neo4j driver not installed. Run: pip install neo4j")
    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver.session() as session:
        result = session.run(cypher, params)
        records = [r.data() for r in result]
    driver.close()
    return records


def build_llm_messages(payload: Dict, system_prompt: str) -> List[Dict]:
    user_content = (
        "Please answer based ONLY on the following KG output JSON.\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )
    messages: List[Dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_content})
    return messages


@lru_cache(maxsize=8)
def _get_openai_client(api_key: str, base_url: str):
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Run: pip install openai")
    return OpenAI(api_key=api_key, base_url=base_url)


def _extract_response_text(resp) -> str:
    if resp is None:
        return ""
    choices = getattr(resp, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text")
                else:
                    text = getattr(block, "text", None)
                if text:
                    parts.append(text)
            if parts:
                return "".join(parts)
    if isinstance(resp, dict):
        choices = resp.get("choices") or []
        if choices:
            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [block.get("text", "") for block in content if isinstance(block, dict)]
                if parts:
                    return "".join(parts)
    return str(resp)


def call_llm(payload: Dict, api_key: str, base_url: str, model: str, temperature: float, system_prompt: str) -> str:
    client = _get_openai_client(api_key, base_url)
    messages = build_llm_messages(payload, system_prompt)
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return _extract_response_text(resp)


def run_query(
    question: str,
    ner_model: str = DEFAULT_NER_MODEL_DIR,
    intent_model: str = DEFAULT_INTENT_MODEL_DIR,
    intent_mapping: str = DEFAULT_INTENT_MAPPING,
    intent_model_type: str = "auto",
    intent_threshold: float = INTENT_CONF_THRESHOLD,
    neo4j_uri: str = "",
    neo4j_user: str = "",
    neo4j_password: str = "",
    use_llm: bool = False,
    llm_api_key: str = "",
    llm_base_url: str = "",
    llm_model: str = "",
    llm_temperature: float = 0.2,
    llm_system_prompt: str = DEFAULT_LLM_SYSTEM_PROMPT,
) -> Dict:
    question = question.strip()
    if not question:
        raise ValueError("Question is empty.")

    if not neo4j_uri:
        neo4j_uri = os.getenv("NEO4J_URI", DEFAULT_NEO4J_URI)
    if not neo4j_user:
        neo4j_user = os.getenv("NEO4J_USER", DEFAULT_NEO4J_USER)
    if not neo4j_password:
        neo4j_password = os.getenv("NEO4J_PASSWORD", DEFAULT_NEO4J_PASSWORD)

    if not llm_base_url:
        llm_base_url = os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
    if not llm_model:
        llm_model = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)
    if not llm_api_key:
        llm_api_key = (
            os.getenv("LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or DEFAULT_LLM_API_KEY
        )

    mapping_path = intent_mapping if intent_mapping and os.path.exists(intent_mapping) else ""
    mapping = load_intent_mapping(mapping_path)

    # rule-based relation has highest precision; use it if triggered
    rule_rel = detect_relation(question)

    if intent_model_type == "bert":
        relations, conf = predict_relation_bert(question, intent_model)
    else:
        # auto: require a BERT-style model directory
        config_path = os.path.join(intent_model, "config.json")
        if not os.path.exists(config_path):
            raise SystemExit(
                "BERT intent model not found. Please set --intent_model to a directory "
                "containing config.json."
            )
        relations, conf = predict_relation_bert(question, intent_model)

    relations = apply_intent_mapping(relations, mapping)

    if rule_rel:
        relations = rule_rel
        conf = 0.0
    elif not relations or conf < intent_threshold:
        # low-confidence fallback
        if rule_rel:
            relations = rule_rel
            conf = 0.0

    entities = ner_extract(question, ner_model)
    if not entities:
        entities = fallback_entities(question)
    if not entities:
        raise SystemExit("No entity detected.")

    entity = entities[0]["text"]

    used_direction = "out"
    used_relation_filter = bool(relations)

    cypher, params = build_cypher(entity, relations, direction="out")
    records = query_neo4j(neo4j_uri, neo4j_user, neo4j_password, cypher, params)
    if not records:
        cypher, params = build_cypher(entity, relations, direction="in")
        records = query_neo4j(neo4j_uri, neo4j_user, neo4j_password, cypher, params)
        used_direction = "in"

    output = {
        "question": question,
        "entity": entity,
        "relations": relations,
        "intent_conf": conf if relations else 0.0,
        "used_relation_filter": used_relation_filter,
        "direction": used_direction,
        "cypher": cypher,
        "results": records,
    }
    if use_llm:
        if not llm_api_key:
            raise SystemExit(
                "Missing LLM API key. Set DEFAULT_LLM_API_KEY or env LLM_API_KEY/OPENAI_API_KEY."
            )
        llm_payload = dict(output)
        llm_answer = call_llm(
            llm_payload,
            api_key=llm_api_key,
            base_url=llm_base_url,
            model=llm_model,
            temperature=llm_temperature,
            system_prompt=llm_system_prompt,
        )
        output["llm_answer"] = llm_answer
        output["llm_model"] = llm_model

    return output


def main():
    parser = argparse.ArgumentParser(description="Question -> Cypher -> triples")
    parser.add_argument("--question", required=True, help="User question")
    parser.add_argument("--ner_model", default=DEFAULT_NER_MODEL_DIR)
    parser.add_argument("--intent_model", default=DEFAULT_INTENT_MODEL_DIR)
    parser.add_argument(
        "--intent_mapping",
        default=DEFAULT_INTENT_MAPPING if os.path.exists(DEFAULT_INTENT_MAPPING) else "",
    )
    parser.add_argument(
        "--intent_model_type",
        default="auto",
        choices=["auto", "bert"],
        help="Intent model type: auto/bert",
    )
    parser.add_argument("--intent_threshold", type=float, default=INTENT_CONF_THRESHOLD)
    parser.add_argument("--neo4j_uri", default=os.getenv("NEO4J_URI", DEFAULT_NEO4J_URI))
    parser.add_argument("--neo4j_user", default=os.getenv("NEO4J_USER", DEFAULT_NEO4J_USER))
    parser.add_argument("--neo4j_password", default=os.getenv("NEO4J_PASSWORD", DEFAULT_NEO4J_PASSWORD))
    parser.add_argument("--llm", action="store_true", help="Use LLM to generate final answer")
    parser.add_argument(
        "--llm_api_key",
        default=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or DEFAULT_LLM_API_KEY,
    )
    parser.add_argument("--llm_base_url", default=os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL))
    parser.add_argument("--llm_model", default=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL))
    parser.add_argument("--llm_temperature", type=float, default=0.2)
    parser.add_argument("--llm_system_prompt", default=DEFAULT_LLM_SYSTEM_PROMPT)
    args = parser.parse_args()

    output = run_query(
        question=args.question,
        ner_model=args.ner_model,
        intent_model=args.intent_model,
        intent_mapping=args.intent_mapping,
        intent_model_type=args.intent_model_type,
        intent_threshold=args.intent_threshold,
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        use_llm=args.llm,
        llm_api_key=args.llm_api_key,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        llm_temperature=args.llm_temperature,
        llm_system_prompt=args.llm_system_prompt,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
