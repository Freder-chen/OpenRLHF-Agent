"""Run one math question through a Qwen3 model served by vLLM."""

import argparse
import asyncio

from examples.math.common import EVAL_SYSTEM_PROMPT
from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.agentkit.environments import SingleTurnEnvironment
from openrlhf_agent.model import Qwen3Protocol, VLLMBackend
from openrlhf_agent.runtime import AgentRuntime


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3", help="Served model name")
    parser.add_argument("--base-url", default="http://127.0.0.1:8009")
    parser.add_argument("--api-key", default="empty")
    args = parser.parse_args()

    async with VLLMBackend(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        protocol=Qwen3Protocol(enable_thinking=True),
    ) as backend:
        runtime = AgentRuntime(
            backend=backend,
            session=AgentSession(environment=SingleTurnEnvironment(system_prompt=EVAL_SYSTEM_PROMPT)),
        )
        async for message in runtime.run([{"role": "user", "content": "1+1=?"}]):
            print(message)


if __name__ == "__main__":
    asyncio.run(main())
