"""Evaluate a Qwen3 math model served by vLLM."""

import argparse
import asyncio

from datasets import concatenate_datasets, load_dataset
from tqdm import tqdm

from examples.math.common import EVAL_SYSTEM_PROMPT
from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.agentkit.environments import SingleTurnEnvironment
from openrlhf_agent.agentkit.rewards import MathMatchingReward
from openrlhf_agent.model import Qwen3Protocol, VLLMBackend
from openrlhf_agent.runtime import AgentRuntime


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="MathArena/apex_2025")
    parser.add_argument("--split", default="train")
    parser.add_argument("--repeat", type=int, default=1, help="Runs per problem")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--model", default="qwen3", help="Served model name")
    parser.add_argument("--base-url", default="http://127.0.0.1:8009")
    parser.add_argument("--api-key", default="empty")
    args = parser.parse_args()
    if args.repeat < 1 or args.concurrency < 1:
        parser.error("--repeat and --concurrency must be positive")

    dataset = load_dataset(args.dataset, split=args.split)
    if args.repeat > 1:
        dataset = concatenate_datasets([dataset] * args.repeat)
    reward = MathMatchingReward()

    async with VLLMBackend(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        protocol=Qwen3Protocol(enable_thinking=True),
    ) as backend:
        semaphore = asyncio.Semaphore(args.concurrency)

        async def run_item(item: dict) -> tuple[bool, bool]:
            async with semaphore:
                try:
                    runtime = AgentRuntime(
                        backend=backend,
                        session=AgentSession(environment=SingleTurnEnvironment(system_prompt=EVAL_SYSTEM_PROMPT)),
                    )
                    response = await runtime.run_final([{"role": "user", "content": item["problem"]}])
                    correct = reward.score_response(response or "", item["answer"]) == reward.correct_score
                    return correct, False
                except Exception as error:
                    tqdm.write(f"{type(error).__name__}: {error}")
                    return False, True

        results = []
        for task in tqdm(asyncio.as_completed([run_item(item) for item in dataset]), total=len(dataset)):
            results.append(await task)

    total = len(results)
    summary = {
        "samples": total,
        "errors": sum(failed for _, failed in results),
        "accuracy": sum(correct for correct, _ in results) / total if total else 0.0,
    }
    print(f"{args.dataset.split('/')[-1]}: {summary}")


if __name__ == "__main__":
    asyncio.run(main())
