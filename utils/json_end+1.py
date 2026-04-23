import argparse
import json
from pathlib import Path


def inc_end(task):
    anns = task.get("annotations", []) or []
    for ann in anns:
        results = ann.get("result", []) or []
        for r in results:
            val = r.get("value", {})
            if "end" in val and isinstance(val["end"], int):
                val["end"] = val["end"] + 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Increment all Label Studio 'end' by 1.")
    parser.add_argument("--input", required=True, help="Input .json")
    parser.add_argument("--output", help="Output .json (omit for in-place)")
    args = parser.parse_args()

    in_path = Path(args.input)
    data = json.loads(in_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        tasks = [data]
    else:
        tasks = data

    for task in tasks:
        inc_end(task)

    out_path = Path(args.output) if args.output else in_path
    out_path.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
