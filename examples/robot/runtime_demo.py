"""Run one LIBERO or RoboDojo episode through the Responses API."""

import argparse
import asyncio
import json
from contextlib import aclosing

from examples.robot.libero.client import (
    CONTROL_STEP_LIMITS,
    LIBERO_SYSTEM_PROMPT,
    LiberoClient,
    LiberoEnvironment,
)
from examples.robot.robodojo.client import (
    ROBODOJO_SYSTEM_PROMPT,
    RoboDojoClient,
    RoboDojoEnvironment,
)
from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.model import OpenAIResponsesBackend
from openrlhf_agent.runtime import AgentRuntime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--compact-after-tokens", type=int, default=96_000,
        help="Compact at this reported context size; 0 disables compaction (default: %(default)s)",
    )
    common.add_argument(
        "--env-url", default="http://127.0.0.1:8010", help="Simulator URL (default: %(default)s)",
    )
    common.add_argument("--model", required=True, help="Served model name")
    common.add_argument("--reasoning-effort", default="medium", help="Model reasoning effort (default: medium)")
    common.add_argument("--base-url", required=True, help="Responses API base URL")
    common.add_argument("--api-key", required=True, help="Model server key")
    subparsers = parser.add_subparsers(dest="env", required=True)
    libero = subparsers.add_parser("libero", parents=[common], allow_abbrev=False, help="Run one LIBERO episode")
    libero.add_argument("--suite", default="libero_spatial", choices=CONTROL_STEP_LIMITS)
    libero.add_argument("--task-id", type=int, default=1)
    libero.add_argument("--init-state-id", type=int, default=0)
    robodojo = subparsers.add_parser("robodojo", parents=[common], allow_abbrev=False, help="Run one RoboDojo episode")
    robodojo.add_argument("--task-name", default="classify_objects_by_language", help="RoboDojo task")
    robodojo.add_argument("--layout-seed", type=int, default=0, help="RoboDojo stored layout seed")
    robodojo.add_argument("--layout-index", type=int, default=0, help="RoboDojo stored layout index")
    args = parser.parse_args()
    if args.compact_after_tokens < 0:
        parser.error("--compact-after-tokens must be nonnegative")
    if not args.model.strip() or not args.base_url.strip():
        parser.error("--model and --base-url must have nonempty values")
    if not args.api_key:
        parser.error("--api-key must have a nonempty value")
    return args


async def main() -> None:
    args = parse_args()
    if args.env == "libero":
        control_limit = CONTROL_STEP_LIMITS[args.suite]
        environment = LiberoEnvironment(
            client=LiberoClient(
                suite=args.suite,
                task_id=args.task_id,
                init_state_id=args.init_state_id,
                base_url=args.env_url,
                max_control_steps=control_limit,
            ),
            system_prompt=LIBERO_SYSTEM_PROMPT.format(max_control_steps=control_limit),
        )
    else:
        environment = RoboDojoEnvironment(
            client=RoboDojoClient(
                task_name=args.task_name,
                layout_seed=args.layout_seed,
                layout_index=args.layout_index,
                base_url=args.env_url,
            ),
            system_prompt=ROBODOJO_SYSTEM_PROMPT,
        )
    request = {
        "model": args.model,
        "reasoning": {"effort": args.reasoning_effort},
        "tool_choice": "auto",
        "parallel_tool_calls": False,
    }
    backend = OpenAIResponsesBackend(base_url=args.base_url, api_key=args.api_key, request=request)

    async with environment, backend:
        session = AgentSession(
            environment=environment, compact_after_tokens=args.compact_after_tokens or None,
        )
        runtime = AgentRuntime(backend=backend, session=session)
        async with aclosing(runtime.run([])) as messages:
            async for message in messages:
                record = message.model_dump(exclude_none=True)
                if isinstance(message.content, list):
                    record["content"] = [
                        {"type": "image_url", "image_url": "<omitted>"} if part["type"] == "image_url" else part
                        for part in message.content
                    ]
                print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
