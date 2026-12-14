"""Create the LIBERO task list consumed by VIME."""

import argparse
import json
from pathlib import Path

SUITES = {
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first so an interrupted run never leaves partial data.
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for suite, task_count in SUITES.items():
            for task_id in range(task_count):
                record = {
                    "prompt": "Complete the LIBERO task.",
                    "episode": {"suite": suite, "task_id": task_id},
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    temporary.replace(args.output)
    print(f"Wrote {sum(SUITES.values())} tasks to {args.output}")


if __name__ == "__main__":
    main()
