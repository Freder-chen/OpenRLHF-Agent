"""Convert the search dataset to the JSONL format used by VIME."""

import json
import sys
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: prepare_data.py DATASET OUTPUT_JSONL")

    dataset_name, output_name = sys.argv[1:]
    dataset = load_dataset(dataset_name, split="train")
    output = Path(output_name)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first so an interrupted run never leaves partial data.
    temporary = output.with_suffix(output.suffix + ".tmp")
    count = 0

    with temporary.open("w", encoding="utf-8") as stream:
        for row in dataset:
            question = row.get("question")
            answers = row.get("golden_answers")
            if not isinstance(question, str) or not answers:
                continue
            answers = [answers] if isinstance(answers, str) else list(answers)
            stream.write(json.dumps({"prompt": question, "label": answers}, ensure_ascii=False) + "\n")
            count += 1

    temporary.replace(output)
    print(f"Wrote {count} samples to {output}")


if __name__ == "__main__":
    main()
