"""Evaluate a Qwen search agent on the FlashRAG datasets."""

import argparse
import asyncio
from typing import Any

from datasets import load_dataset
from tqdm import tqdm

from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.runtime import AgentRuntime
from openrlhf_agent.agentkit.environments import FunctionCallEnvironment
from openrlhf_agent.agentkit.rewards.result_rewards import SearchMatchingReward
from openrlhf_agent.agentkit.tools import WikiSearchTool
from openrlhf_agent.model import Qwen3Protocol, VLLMBackend


DATASET = "RUC-NLPIR/FlashRAG_datasets"
SPLITS = {
    "nq": "test",
    "triviaqa": "test",
    "popqa": "test",
    "hotpotqa": "validation",
    "2wikimultihopqa": "validation",
    "musique": "validation",
    "bamboogle": "test",
}
REWARD = SearchMatchingReward(correct_score=1.0, miss_score=0.0)

SYSTEM_PROMPT = """
You are a helpful assistant.

## Output Rules
- First provide a clear markdown explanation of the solution.
- Then end exactly with:
  `Answer: <final_answer>`
- The answer line must contain only the final answer in canonical form.
- Do not add any text after the final answer line.
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", choices=SPLITS)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=32)
    parser.add_argument("--base-url", default="http://127.0.0.1:8009")
    parser.add_argument("--api-key", default="empty")
    parser.add_argument("--retriever-url", default="http://127.0.0.1:8000/retrieve")
    args = parser.parse_args()
    if args.concurrency < 1 or args.max_steps < 1:
        parser.error("--concurrency and --max-steps must be positive")
    return args


def normalize_answers(value: Any) -> list[str]:
    if value is None:
        return []
    values = [value] if isinstance(value, str) else value
    return [text for item in values if (text := str(item).strip())]


async def evaluate(
    args: argparse.Namespace,
    backend: VLLMBackend,
    data_dir: str,
) -> dict[str, Any]:
    dataset = load_dataset(DATASET, data_dir, split=SPLITS[data_dir])
    semaphore = asyncio.Semaphore(args.concurrency)

    async def run_item(item: dict[str, Any]) -> tuple[bool, bool]:
        async with semaphore:
            try:
                environment = FunctionCallEnvironment(
                    system_prompt=SYSTEM_PROMPT,
                    tools=[WikiSearchTool(base_url=args.retriever_url)],
                    max_steps=args.max_steps,
                )
                runtime = AgentRuntime(backend=backend, session=AgentSession(environment=environment))
                response = await runtime.run_final(
                    [{"role": "user", "content": item["question"]}]
                )
                answers = normalize_answers(item["golden_answers"])
                return REWARD.score_response(response or "", answers) == REWARD.correct_score, False
            except Exception as error:
                tqdm.write(f"{type(error).__name__}: {error}")
                return False, True

    tasks = [run_item(item) for item in dataset]
    results = []
    with tqdm(total=len(tasks), desc=data_dir) as progress:
        for task in asyncio.as_completed(tasks):
            results.append(await task)
            progress.update()

    correct = sum(success for success, _ in results)
    return {
        "samples": len(results),
        "errors": sum(error for _, error in results),
        "exact_match": correct / len(results) if results else 0.0,
    }


async def main() -> None:
    args = parse_args()
    data_dirs = [args.data_dir] if args.data_dir else SPLITS
    async with VLLMBackend(
        model="qwen3",
        base_url=args.base_url,
        api_key=args.api_key,
        protocol=Qwen3Protocol(enable_thinking=True),
    ) as backend:
        for data_dir in data_dirs:
            print(f"{data_dir}: {await evaluate(args, backend, data_dir)}")


if __name__ == "__main__":
    asyncio.run(main())
