#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
from typing import Any, Dict, List

#将label-studio转换成CMeEE-V2格式

def pick_annotations(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    anns = item.get("annotations") or []
    gt = [a for a in anns if a.get("ground_truth") is True and not a.get("was_cancelled")]
    if gt:
        return gt
    return [a for a in anns if not a.get("was_cancelled")]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert reviewed Label Studio export to CMeEE-V2 format with pop_checked=true."
    )
    ap.add_argument("--in", dest="in_path", required=True, help="Input JSON file")
    ap.add_argument("--out", dest="out_path", required=True, help="Output JSON file")
    args = ap.parse_args()

    with open(args.in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise SystemExit("Top-level JSON must be a list")

    out: List[Dict[str, Any]] = []
    total_entities = 0

    for item in data:
        text = (item.get("data") or {}).get("text", "")
        entities: List[Dict[str, Any]] = []

        for ann in pick_annotations(item):
            for res in ann.get("result") or []:
                if res.get("type") != "labels":
                    continue
                val = res.get("value") or {}
                labels = val.get("labels") or []
                start = val.get("start")
                end = val.get("end")
                ent_text = val.get("text", "")

                if not isinstance(start, int) or not isinstance(end, int):
                    continue

                # If multiple labels are present, emit one entity per label.
                for label in labels:
                    entities.append(
                        {
                            "start_idx": start,
                            "end_idx": end,
                            "type": label,
                            "entity": ent_text,
                        }
                    )

        total_entities += len(entities)
        out.append({"text": text, "entities": entities, "pop_checked": True})

    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    print(f"items={len(out)} entities={total_entities}")


if __name__ == "__main__":
    main()
