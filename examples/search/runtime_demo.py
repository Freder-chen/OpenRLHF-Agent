"""Run one stored search question and print every message."""

import argparse
import asyncio

from examples.search.common import EVAL_SYSTEM_PROMPT
from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.agentkit.environments import FunctionCallEnvironment
from openrlhf_agent.agentkit.tools import WikiSearchTool
from openrlhf_agent.model import Qwen2p5Protocol, Qwen3Protocol, VLLMBackend
from openrlhf_agent.runtime import AgentRuntime


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen2.5", "qwen3"], required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8009")
    parser.add_argument("--api-key", default="empty")
    parser.add_argument("--retriever-url", default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--max-steps", type=int, default=32)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")

    if args.model == "qwen2.5":
        protocol = Qwen2p5Protocol()
    else:
        protocol = Qwen3Protocol(enable_thinking=True)

    agent_runtime = AgentRuntime(
        backend=VLLMBackend(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            protocol=protocol,
        ),
        session=AgentSession(
            environment=FunctionCallEnvironment(
                system_prompt=EVAL_SYSTEM_PROMPT,
                tools=[WikiSearchTool(base_url=args.retriever_url)],
                max_steps=args.max_steps,
            ),
        ),
    )
    messages = [{
        "role": "user",
        "content": (
            "What did the technical device made by the British aeronautical engineer "
            "during the Second World War do?"
        ),
    }]
    async for message in agent_runtime.run(messages):
        print(message)


if __name__ == "__main__":
    asyncio.run(main())
