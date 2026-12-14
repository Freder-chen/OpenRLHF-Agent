"""Convert the ArxivMath dataset to the chat JSONL expected by VIME."""

import json
import sys
from pathlib import Path

from datasets import load_dataset

# Run as a script from any directory, so make the repo root importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.math.common import TRAIN_SYSTEM_PROMPT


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
            answer = row.get("answer")
            if not isinstance(question, str) or answer is None:
                continue
            record = {
                "prompt": [
                    {"role": "system", "content": TRAIN_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                "label": str(answer),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    temporary.replace(output)
    print(f"Wrote {count} samples to {output}")


if __name__ == "__main__":
    main()
