import argparse
import json
import os


def convert_jsonl_to_json(input_path: str, output_path: str) -> None:
    data = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert JSONL to JSON array.")
    parser.add_argument("--input", required=True, help="Input .jsonl file")
    parser.add_argument("--output", required=True, help="Output .json file")
    args = parser.parse_args()

    convert_jsonl_to_json(args.input, args.output)


if __name__ == "__main__":
    main()
