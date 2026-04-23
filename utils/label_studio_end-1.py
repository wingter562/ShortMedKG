#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
from typing import Any, Dict, List


def iter_label_results(item: Dict[str, Any]):
    for ann in item.get("annotations") or []:
        for res in ann.get("result") or []:
            if res.get("type") != "labels":
                continue
            yield res


def has_inc_or_pop(labels: List[str]) -> bool:
    return "inc" in labels or "pop" in labels


def main():
    ap = argparse.ArgumentParser(
        description="Decrease end by 1 for labels containing inc or pop."
    )
    ap.add_argument("--in", dest="in_path", required=True, help="Input JSON file")
    ap.add_argument(
        "--out",
        dest="out_path",
        required=True,
        help="Output JSON file",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report counts without writing output",
    )
    args = ap.parse_args()

    with open(args.in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise SystemExit("Top-level JSON must be a list")

    total = 0
    changed = 0
    skipped = 0
    examples = []

    for item in data:
        item_id = item.get("id")
        for res in iter_label_results(item):
            val = res.get("value") or {}
            labels = val.get("labels") or []
            if not has_inc_or_pop(labels):
                continue
            total += 1
            s = val.get("start")
            e = val.get("end")
            if not isinstance(s, int) or not isinstance(e, int):
                skipped += 1
                continue
            new_end = e - 1
            if new_end < s:
                skipped += 1
                continue
            if len(examples) < 5:
                examples.append((item_id, s, e, new_end, val.get("text")))
            if not args.dry_run:
                val["end"] = new_end
            changed += 1

    print(f"total={total} changed={changed} skipped={skipped}")
    if examples:
        print("examples(id, start, old_end, new_end, text):")
        for ex in examples:
            print(ex)

    if args.dry_run:
        return

    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
