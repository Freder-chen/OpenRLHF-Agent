"""Convert the search dataset to the JSONL format used by VIME."""

from __future__ import annotations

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

    with output.open("w", encoding="utf-8") as stream:
        for row in dataset:
            question = row.get("question")
            answers = row.get("golden_answers")
            if not isinstance(question, str) or not answers:
                continue
            answers = [answers] if isinstance(answers, str) else list(answers)
            stream.write(
                json.dumps(
                    {"prompt": question, "label": answers},
                    ensure_ascii=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
