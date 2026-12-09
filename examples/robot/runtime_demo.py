"""Run one LIBERO episode with a vLLM or OpenAI-compatible backend."""

import argparse
import asyncio
import json
from contextlib import aclosing

from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.model import (
    OpenAIChatBackend,
    OpenAIResponsesBackend,
    Qwen3p8Protocol,
    VLLMBackend,
)
from openrlhf_agent.runtime import AgentRuntime
from openrlhf_agent.utils.types import Message

from examples.robot.eval import COMPACT_AFTER_TOKENS
from examples.robot.libero.client import LiberoClient, LiberoEnvironment, format_system_prompt
from examples.robot.libero.protocol import get_control_step_limit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=1)
    parser.add_argument("--init-state-id", type=int, default=0)
    parser.add_argument(
        "--compact-after-tokens", type=int, default=COMPACT_AFTER_TOKENS,
        help="Compact at this reported context size; 0 disables compaction (default: 32000)",
    )
    parser.add_argument("--env-url", default="http://127.0.0.1:8010")
    parser.add_argument("--backend", choices=("responses", "chat", "vllm"), default="responses")
    parser.add_argument("--model", help="Served model name")
    parser.add_argument("--reasoning-effort", default="medium", help="Model reasoning effort (default: medium)")
    parser.add_argument("--base-url", help="OpenAI-compatible API base URL or native vLLM server root")
    parser.add_argument("--api-key", help="Model server key (required for Responses and Chat)")
    args = parser.parse_args()
    if args.compact_after_tokens < 0:
        parser.error("--compact-after-tokens must be nonnegative")
    if not args.base_url or not args.api_key:
        parser.error(f"--backend {args.backend} requires --base-url and --api-key")
    return args


def print_message(message: Message) -> None:
    record = message.model_dump(exclude_none=True)
    if isinstance(message.content, list):
        record["content"] = [
            {"type": "image_url", "image_url": "<omitted>"} if part["type"] == "image_url" else part
            for part in message.content
        ]
    print(json.dumps(record, ensure_ascii=False), flush=True)


async def main() -> None:
    args = parse_args()
    control_limit = get_control_step_limit(args.suite)
    environment = LiberoEnvironment(
        client=LiberoClient(
            suite=args.suite,
            task_id=args.task_id,
            init_state_id=args.init_state_id,
            base_url=args.env_url,
        ),
        system_prompt=format_system_prompt(None, control_limit),
    )
    if args.backend == "vllm":
        backend = VLLMBackend(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            protocol=Qwen3p8Protocol(reasoning_effort=args.reasoning_effort),
        )
    elif args.backend == "chat":
        backend = OpenAIChatBackend(
            base_url=args.base_url,
            api_key=args.api_key,
            request={
                "model": args.model,
                "reasoning_effort": args.reasoning_effort,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
            },
        )
    else:
        backend = OpenAIResponsesBackend(
            base_url=args.base_url,
            api_key=args.api_key,
            request={
                "model": args.model,
                "reasoning": {"effort": args.reasoning_effort},
                "tool_choice": "auto",
                "parallel_tool_calls": False,
            },
        )

    async with environment, backend:
        session = AgentSession(
            environment=environment, compact_after_tokens=args.compact_after_tokens or None,
        )
        runtime = AgentRuntime(backend=backend, session=session)
        async with aclosing(runtime.run([])) as messages:
            async for message in messages:
                print_message(message)


if __name__ == "__main__":
    asyncio.run(main())
