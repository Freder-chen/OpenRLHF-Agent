"""Evaluate a Qwen search agent on the FlashRAG datasets."""

import argparse
import asyncio

from datasets import load_dataset
from tqdm import tqdm

from examples.search.common import EVAL_SYSTEM_PROMPT
from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.agentkit.environments import FunctionCallEnvironment
from openrlhf_agent.agentkit.rewards import SearchMatchingReward
from openrlhf_agent.agentkit.tools import WikiSearchTool
from openrlhf_agent.model import Qwen2p5Protocol, Qwen3Protocol, VLLMBackend
from openrlhf_agent.runtime import AgentRuntime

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


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen2.5", "qwen3"], required=True)
    parser.add_argument("--data-dir", choices=SPLITS)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=32)
    parser.add_argument("--base-url", default="http://127.0.0.1:8009")
    parser.add_argument("--api-key", default="empty")
    parser.add_argument("--retriever-url", default="http://127.0.0.1:8000/retrieve")
    args = parser.parse_args()
    if args.concurrency < 1 or args.max_steps < 1:
        parser.error("--concurrency and --max-steps must be positive")

    if args.model == "qwen2.5":
        protocol = Qwen2p5Protocol()
    else:
        protocol = Qwen3Protocol(enable_thinking=True)

    data_dirs = [args.data_dir] if args.data_dir else SPLITS
    reward = SearchMatchingReward()
    async with VLLMBackend(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        protocol=protocol,
    ) as backend:
        semaphore = asyncio.Semaphore(args.concurrency)

        async def run_item(item: dict) -> tuple[bool, bool]:
            async with semaphore:
                try:
                    environment = FunctionCallEnvironment(
                        system_prompt=EVAL_SYSTEM_PROMPT,
                        tools=[WikiSearchTool(base_url=args.retriever_url)],
                        max_steps=args.max_steps,
                    )
                    runtime = AgentRuntime(backend=backend, session=AgentSession(environment=environment))
                    response = await runtime.run_final(
                        [{"role": "user", "content": item["question"]}]
                    )
                    correct = reward.score_response(response or "", item["golden_answers"]) == reward.correct_score
                    return correct, False
                except Exception as error:
                    tqdm.write(f"{type(error).__name__}: {error}")
                    return False, True

        for data_dir in data_dirs:
            dataset = load_dataset(DATASET, data_dir, split=SPLITS[data_dir])
            tasks = [run_item(item) for item in dataset]
            results = []
            with tqdm(total=len(tasks), desc=data_dir) as progress:
                for task in asyncio.as_completed(tasks):
                    results.append(await task)
                    progress.update()

            correct = sum(success for success, _ in results)
            result = {
                "samples": len(results),
                "errors": sum(error for _, error in results),
                "accuracy": correct / len(results) if results else 0.0,
            }
            print(f"{data_dir}: {result}")


if __name__ == "__main__":
    asyncio.run(main())
