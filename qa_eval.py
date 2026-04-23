import argparse
import json
import os
import re
import sys
import time
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Set

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None

from qa_query import (
    DEFAULT_INTENT_MAPPING,
    DEFAULT_INTENT_MODEL_DIR,
    DEFAULT_LLM_API_KEY,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_SYSTEM_PROMPT,
    DEFAULT_NEO4J_PASSWORD,
    DEFAULT_NEO4J_URI,
    DEFAULT_NEO4J_USER,
    DEFAULT_NER_MODEL_DIR,
    INTENT_CONF_THRESHOLD,
    run_query,
)


DEFAULT_LLM_ONLY_SYSTEM_PROMPT = (
    "你是医学问答助手。请直接用中文回答用户问题，尽量简洁准确。"
)


_PUNCT_RE = re.compile(r"[，。？！；：,.!?;:（）()《》“”\"'、\s]+")


def _normalize(text: str) -> str:
    if not text:
        return ""
    return _PUNCT_RE.sub("", text).lower()


def _extract_keywords(item: Dict) -> List[str]:
    keywords = []
    allowed_from_names = {"answer_labels", "kw"}
    for ann in item.get("annotations", []) or []:
        for r in ann.get("result", []) or []:
            if r.get("from_name") not in allowed_from_names:
                continue
            value = r.get("value", {}) or {}
            text = value.get("text", "")
            if text:
                keywords.append(text.strip())
    # de-dup while preserving order
    seen = set()
    dedup = []
    for kw in keywords:
        if kw not in seen:
            dedup.append(kw)
            seen.add(kw)
    return dedup


def _keyword_hits(answer: str, keywords: Iterable[str]) -> List[str]:
    norm_answer = _normalize(answer)
    hits = []
    for kw in keywords:
        if not kw:
            continue
        if _normalize(kw) in norm_answer:
            hits.append(kw)
    return hits


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_processed(output_path: str) -> Set[str]:
    processed: Set[str] = set()
    if not output_path or not os.path.exists(output_path):
        return processed
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in obj:
                processed.add(str(obj["id"]))
            elif "question" in obj:
                processed.add(obj["question"])
    return processed


@lru_cache(maxsize=8)
def _get_openai_client(api_key: str, base_url: str):
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Run: pip install openai")
    return OpenAI(api_key=api_key, base_url=base_url)


def _extract_chat_completion_text(resp) -> str:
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


def _call_llm_simple(
    question: str,
    api_key: str,
    base_url: str,
    model: str,
    temperature: float,
    system_prompt: str,
) -> str:
    client = _get_openai_client(api_key, base_url)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return _extract_chat_completion_text(resp)


def _iter_items(data: List[Dict], start: int = 0, max_items: int = 0) -> Iterable[Dict]:
    if start < 0:
        start = 0
    end = None if max_items <= 0 else start + max_items
    for item in data[start:end]:
        yield item


def _calc_rates(total_hits: int, total_keywords: int, per_item_rates: List[float]) -> Dict:
    micro = total_hits / total_keywords if total_keywords else 0.0
    macro = sum(per_item_rates) / len(per_item_rates) if per_item_rates else 0.0
    return {"micro_hit_rate": micro, "macro_hit_rate": macro}


def _print_progress(current: int, total: int, bar_len: int = 30) -> None:
    if total <= 0:
        return
    filled = int(bar_len * current / total)
    bar = "#" * filled + "-" * (bar_len - filled)
    pct = (current / total) * 100
    sys.stdout.write(f"\rProgress: [{bar}] {current}/{total} ({pct:5.1f}%)")
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")


def main():
    parser = argparse.ArgumentParser(
        description="Compare LLM-only vs KG+LLM by keyword hit rate"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Label Studio JSON file with question/answer annotations",
    )
    parser.add_argument(
        "--output",
        default="qa_eval_results.jsonl",
        help="Output JSONL path for per-question results",
    )
    parser.add_argument(
        "--summary_path",
        default="",
        help="Optional JSON summary output path",
    )
    parser.add_argument(
        "--mode",
        default="both",
        choices=["llm_only", "kg_llm", "both"],
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max_items", type=int, default=0, help="0 means all")
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--ner_model", default=DEFAULT_NER_MODEL_DIR)
    parser.add_argument("--intent_model", default=DEFAULT_INTENT_MODEL_DIR)
    parser.add_argument(
        "--intent_mapping",
        default=DEFAULT_INTENT_MAPPING if os.path.exists(DEFAULT_INTENT_MAPPING) else "",
    )
    parser.add_argument("--intent_model_type", default="auto", choices=["auto", "bert"])
    parser.add_argument("--intent_threshold", type=float, default=INTENT_CONF_THRESHOLD)
    parser.add_argument("--neo4j_uri", default=os.getenv("NEO4J_URI", DEFAULT_NEO4J_URI))
    parser.add_argument("--neo4j_user", default=os.getenv("NEO4J_USER", DEFAULT_NEO4J_USER))
    parser.add_argument(
        "--neo4j_password", default=os.getenv("NEO4J_PASSWORD", DEFAULT_NEO4J_PASSWORD)
    )

    parser.add_argument(
        "--llm_api_key",
        default=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or DEFAULT_LLM_API_KEY,
    )
    parser.add_argument("--llm_base_url", default=os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL))
    parser.add_argument("--llm_model", default=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL))
    parser.add_argument("--llm_temperature", type=float, default=0.2)
    parser.add_argument("--llm_only_system_prompt", default=DEFAULT_LLM_ONLY_SYSTEM_PROMPT)
    parser.add_argument("--kg_system_prompt", default=DEFAULT_LLM_SYSTEM_PROMPT)
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input not found: {args.input}")
        sys.exit(1)

    if not args.llm_api_key:
        print("Missing LLM API key. Set DEFAULT_LLM_API_KEY or env LLM_API_KEY/OPENAI_API_KEY.")
        sys.exit(1)

    data = _load_json(args.input)
    processed = _load_processed(args.output) if args.resume else set()

    total_to_process = max(0, len(data) - max(args.start, 0))
    if args.max_items > 0:
        total_to_process = min(total_to_process, args.max_items)

    do_llm_only = args.mode in ("llm_only", "both")
    do_kg = args.mode in ("kg_llm", "both")

    total_keywords = 0
    total_hits_llm = 0
    total_hits_kg = 0
    per_item_rates_llm: List[float] = []
    per_item_rates_kg: List[float] = []
    processed_items = 0

    os.makedirs(os.path.dirname(args.output), exist_ok=True) if os.path.dirname(
        args.output
    ) else None
    out_f = open(args.output, "a", encoding="utf-8")

    try:
        for item in _iter_items(data, start=args.start, max_items=args.max_items):
            qid = str(item.get("id", ""))
            question = (item.get("data", {}) or {}).get("question", "").strip()
            if not question:
                continue
            if args.resume and ((qid and qid in processed) or question in processed):
                continue

            keywords = _extract_keywords(item)
            result = {
                "id": item.get("id"),
                "question": question,
                "keywords": keywords,
                "keyword_count": len(keywords),
            }

            if do_llm_only:
                try:
                    llm_only_answer = _call_llm_simple(
                        question=question,
                        api_key=args.llm_api_key,
                        base_url=args.llm_base_url,
                        model=args.llm_model,
                        temperature=args.llm_temperature,
                        system_prompt=args.llm_only_system_prompt,
                    )
                    llm_hits = _keyword_hits(llm_only_answer, keywords)
                    llm_rate = len(llm_hits) / len(keywords) if keywords else 0.0
                    result.update(
                        {
                            "llm_only_answer": llm_only_answer,
                            "llm_only_hits": llm_hits,
                            "llm_only_hit_rate": llm_rate,
                        }
                    )
                    total_hits_llm += len(llm_hits)
                    if keywords:
                        per_item_rates_llm.append(llm_rate)
                except Exception as e:
                    result["llm_only_error"] = str(e)

            if do_kg:
                try:
                    kg_out = run_query(
                        question=question,
                        ner_model=args.ner_model,
                        intent_model=args.intent_model,
                        intent_mapping=args.intent_mapping,
                        intent_model_type=args.intent_model_type,
                        intent_threshold=args.intent_threshold,
                        neo4j_uri=args.neo4j_uri,
                        neo4j_user=args.neo4j_user,
                        neo4j_password=args.neo4j_password,
                        use_llm=True,
                        llm_api_key=args.llm_api_key,
                        llm_base_url=args.llm_base_url,
                        llm_model=args.llm_model,
                        llm_temperature=args.llm_temperature,
                        llm_system_prompt=args.kg_system_prompt,
                    )
                    kg_answer = kg_out.get("llm_answer", "")
                    kg_hits = _keyword_hits(kg_answer, keywords)
                    kg_rate = len(kg_hits) / len(keywords) if keywords else 0.0
                    result.update(
                        {
                            "kg_answer": kg_answer,
                            "kg_hits": kg_hits,
                            "kg_hit_rate": kg_rate,
                            "kg_result_count": len(kg_out.get("results", []) or []),
                        }
                    )
                    total_hits_kg += len(kg_hits)
                    if keywords:
                        per_item_rates_kg.append(kg_rate)
                except Exception as e:
                    result["kg_error"] = str(e)

            total_keywords += len(keywords)
            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
            out_f.flush()
            processed_items += 1
            _print_progress(processed_items, total_to_process)

            if args.sleep and args.sleep > 0:
                time.sleep(args.sleep)
    finally:
        out_f.close()

    summary = {
        "items_total": len(data),
        "items_processed": processed_items,
        "total_keywords": total_keywords,
    }

    if do_llm_only:
        summary["llm_only"] = _calc_rates(total_hits_llm, total_keywords, per_item_rates_llm)
    if do_kg:
        summary["kg_llm"] = _calc_rates(total_hits_kg, total_keywords, per_item_rates_kg)

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.summary_path:
        os.makedirs(os.path.dirname(args.summary_path), exist_ok=True) if os.path.dirname(
            args.summary_path
        ) else None
        with open(args.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
