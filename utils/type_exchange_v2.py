# convert_cmeee_to_ls.py
import json
import sys
from pathlib import Path

# 将 CMeEE 标注格式转换为 Label Studio 格式

def load_items(path: str):
    raw = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return [data]
        if isinstance(data, list):
            return data
        raise ValueError("Unexpected JSON root type")
    except json.JSONDecodeError:
        items = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
        return items

def convert(items):
    tasks = []
    for i, item in enumerate(items):
        text = item.get("text", "")
        ents = item.get("entities", []) or []
        results = []
        for ent in ents:
            start = ent["start_idx"]
            end = ent["end_idx"]
            label = ent["type"]
            ent_text = ent.get("entity") or text[start:end]
            results.append({
                "type": "labels",
                "from_name": "label",
                "to_name": "text",
                "value": {
                    "start": start,
                    "end": end,
                    "text": ent_text,
                    "labels": [label],
                },
            })
        tasks.append({
            "data": {"text": text},
            "annotations": [{"result": results}],
        })
    return tasks

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: python convert_cmeee_to_ls.py IN_JSON OUT_JSON", file=sys.stderr)
        sys.exit(2)
    items = load_items(sys.argv[1])
    tasks = convert(items)
    Path(sys.argv[2]).write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
