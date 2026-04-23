import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# 将关系三元组转换成neo4j导入节点和边

def load_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if isinstance(obj, dict):
                yield obj


def clean_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def to_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_node_id(name: str, ent_type: str) -> str:
    return f"{ent_type}:{name}"


def build_label(ent_type: str) -> str:
    return f"Entity;{ent_type.upper()}"


def export_csv(
    input_path: Path,
    nodes_output: Path,
    edges_output: Path,
    score_threshold: float,
) -> Dict[str, int]:
    nodes: Dict[Tuple[str, str], Dict[str, str]] = {}
    edges: Dict[Tuple[str, str, str], Dict[str, object]] = {}

    stats = {
        "lines_total": 0,
        "lines_with_empty_triples": 0,
        "triples_total": 0,
        "triples_empty": 0,
        "triples_below_threshold": 0,
        "triples_kept_before_dedup": 0,
    }

    for obj in load_jsonl(input_path):
        stats["lines_total"] += 1
        text = clean_text(obj.get("text"))
        triples = obj.get("triples") or []
        if not triples:
            stats["lines_with_empty_triples"] += 1
            continue

        if not isinstance(triples, list):
            continue

        for triple in triples:
            stats["triples_total"] += 1
            if not isinstance(triple, dict):
                stats["triples_empty"] += 1
                continue

            subject = clean_text(triple.get("subject"))
            subject_type = clean_text(triple.get("subject_type")).lower()
            obj_name = clean_text(triple.get("object"))
            object_type = clean_text(triple.get("object_type")).lower()
            predicate = clean_text(triple.get("predicate"))

            if not subject or not subject_type or not obj_name or not object_type or not predicate:
                stats["triples_empty"] += 1
                continue

            ner_score = to_float(triple.get("ner_score"))
            re_score = to_float(triple.get("re_score"))
            if ner_score <= score_threshold or re_score <= score_threshold:
                stats["triples_below_threshold"] += 1
                continue

            stats["triples_kept_before_dedup"] += 1

            for name, ent_type in ((subject, subject_type), (obj_name, object_type)):
                node_key = (name, ent_type)
                if node_key not in nodes:
                    nodes[node_key] = {
                        ":ID": build_node_id(name, ent_type),
                        "name": name,
                        "type": ent_type,
                        ":LABEL": build_label(ent_type),
                    }

            start_id = build_node_id(subject, subject_type)
            end_id = build_node_id(obj_name, object_type)
            edge_key = (start_id, end_id, predicate)
            edge_value = {
                ":START_ID": start_id,
                ":END_ID": end_id,
                ":TYPE": "REL",
                "predicate": predicate,
                "ner_score": ner_score,
                "re_score": re_score,
                "source_text": text,
            }
            current = edges.get(edge_key)
            if current is None:
                edges[edge_key] = edge_value
            elif (
                re_score > float(current["re_score"])
                or (re_score == float(current["re_score"]) and ner_score > float(current["ner_score"]))
            ):
                edges[edge_key] = edge_value

    nodes_output.parent.mkdir(parents=True, exist_ok=True)
    with nodes_output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[":ID", "name", "type", ":LABEL"])
        writer.writeheader()
        for row in sorted(nodes.values(), key=lambda item: item[":ID"]):
            writer.writerow(row)

    with edges_output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[":START_ID", ":END_ID", ":TYPE", "predicate", "ner_score", "re_score", "source_text"],
        )
        writer.writeheader()
        for row in sorted(edges.values(), key=lambda item: (item[":START_ID"], item[":END_ID"], item["predicate"])):
            writer.writerow(row)

    stats["nodes_after_dedup"] = len(nodes)
    stats["edges_after_dedup"] = len(edges)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Export triples JSONL to Neo4j nodes.csv and edges.csv")
    parser.add_argument("--input", default="predict_to_kg_v3.jsonl", help="Input JSONL path")
    parser.add_argument("--nodes-output", default="neo4j_import/nodes.csv", help="Output nodes CSV path")
    parser.add_argument("--edges-output", default="neo4j_import/edges.csv", help="Output edges CSV path")
    parser.add_argument("--score-threshold", type=float, default=0.8, help="Keep triples only when ner_score and re_score are both greater than this threshold")
    args = parser.parse_args()

    stats = export_csv(
        input_path=Path(args.input),
        nodes_output=Path(args.nodes_output),
        edges_output=Path(args.edges_output),
        score_threshold=args.score_threshold,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
