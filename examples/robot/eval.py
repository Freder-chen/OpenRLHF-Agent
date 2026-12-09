"""Evaluate a vision-language agent on LIBERO."""

import argparse
import asyncio
import json
import os
import time
from contextlib import aclosing
from datetime import datetime, timezone
from pathlib import Path

from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.agentkit.session import SUMMARY_PROMPT
from openrlhf_agent.model import OpenAIChatBackend, OpenAIResponsesBackend
from openrlhf_agent.runtime import AgentRuntime

from examples.robot.libero.client import (
    LIBERO_SYSTEM_PROMPT, LiberoClient, LiberoEnvironment, format_system_prompt,
)
from examples.robot.libero.protocol import (
    ACTION_TOOL, CONTROL_HZ, CONTROL_STEP_LIMITS, MAX_HOLD_STEPS, MAX_ROTATION_RAD, MAX_TRANSLATION_M,
    RENDER_SIDE, VLM_JPEG_QUALITY, vlm_image_size,
)


TASKS_PER_SUITE = 10
INIT_STATES_PER_TASK = 50
COMPACT_AFTER_TOKENS = 96_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--compact-after-tokens", type=int, default=COMPACT_AFTER_TOKENS,
        help="Compact at this reported context size; 0 disables compaction (default: 96000)",
    )
    parser.add_argument("--env-url", default="http://127.0.0.1:8010")
    parser.add_argument("--backend", choices=("responses", "chat"), default="responses")
    parser.add_argument("--actor-model", default="gt-6-as-a")
    parser.add_argument("--reasoning-effort", default="medium", help="Model reasoning effort (default: medium)")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("data/robot/eval"),
        help="New output directory (default: data/robot/eval)",
    )
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    if args.compact_after_tokens < 0:
        parser.error("--compact-after-tokens must be nonnegative")
    return args


async def evaluate(args: argparse.Namespace) -> None:
    request = {
        "model": args.actor_model,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
    }
    if args.backend == "chat":
        request["reasoning_effort"] = args.reasoning_effort
        backend_class = OpenAIChatBackend
    else:
        request["reasoning"] = {"effort": args.reasoning_effort}
        backend_class = OpenAIResponsesBackend
    # Require a new output directory to keep previous runs intact.
    run_directory = args.output
    run_directory.mkdir(parents=True, exist_ok=False)
    (run_directory / "traces").mkdir()
    (run_directory / "episodes.jsonl").touch(exist_ok=False)
    with (run_directory / "config.json").open("x", encoding="utf-8") as config_file:
        json.dump({
            "backend": args.backend,
            "model": args.actor_model,
            "base_url": args.base_url,
            "env_url": args.env_url,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "request": request,
            "action_protocol": ACTION_TOOL["function"]["name"],
            "action_tool": ACTION_TOOL,
            "control_hz": CONTROL_HZ,
            "images": {
                "render_size_wh": [RENDER_SIDE, RENDER_SIDE],
                "vlm_size_wh": vlm_image_size(RENDER_SIDE, RENDER_SIDE),
                "jpeg_quality": VLM_JPEG_QUALITY,
            },
            "max_hold_steps": MAX_HOLD_STEPS,
            "max_translation_m": MAX_TRANSLATION_M,
            "max_rotation_rad": MAX_ROTATION_RAD,
            "turn_limits": {suite: None for suite in CONTROL_STEP_LIMITS},
            "control_step_limits": CONTROL_STEP_LIMITS,
            "concurrency": args.concurrency,
            "system_prompt": LIBERO_SYSTEM_PROMPT,
            "compact": {
                "compact_after_tokens": args.compact_after_tokens or None,
                "summary_prompt": SUMMARY_PROMPT,
            },
        }, config_file, ensure_ascii=False, indent=2)
        config_file.write("\n")
    backend = backend_class(
        base_url=args.base_url,
        api_key=args.api_key,
        request=request,
    )
    async with backend:
        episodes = [
            (suite, task_id, init_state_id)
            for suite in CONTROL_STEP_LIMITS
            for task_id in range(TASKS_PER_SUITE)
            for init_state_id in range(INIT_STATES_PER_TASK)
        ]
        semaphore = asyncio.Semaphore(args.concurrency)

        async def run_episode(suite: str, task_id: int, init_state_id: int) -> dict:
            async with semaphore:
                started = time.monotonic()
                trace_path = run_directory / "traces" / f"{suite}_task{task_id}_init{init_state_id}.jsonl"
                control_step_limit = CONTROL_STEP_LIMITS[suite]
                client = LiberoClient(
                    suite=suite, task_id=task_id, init_state_id=init_state_id, base_url=args.env_url,
                )
                environment = LiberoEnvironment(
                    client=client,
                    system_prompt=format_system_prompt(None, control_step_limit),
                    max_steps=None,
                )
                session = AgentSession(
                    environment=environment,
                    compact_after_tokens=args.compact_after_tokens or None,
                )
                result = {
                    "suite": suite,
                    "task_id": task_id,
                    "init_state_id": init_state_id,
                    "session_id": client.session_id,
                    "success": False,
                    "steps": 0,
                    "control_steps": None,
                    "trace": str(trace_path.resolve()),
                }
                try:
                    async with environment:
                        try:
                            runtime = AgentRuntime(backend=backend, session=session)
                            async with aclosing(runtime.run([])) as messages:
                                async for message in messages:
                                    pass
                        finally:
                            # Save the final state before environment cleanup.
                            result.update(
                                success=client.success,
                                steps=environment.step_index,
                                control_steps=(client.observation or {}).get("control_steps"),
                            )
                            with trace_path.open("x", encoding="utf-8") as trace:
                                for message in session.history.messages:
                                    trace.write(json.dumps(message, ensure_ascii=False) + "\n")
                except Exception as error:
                    result["error"] = f"{type(error).__name__}: {error}".replace(args.api_key, "<redacted>")
                if "error" in result:
                    result["stop_reason"] = "error"
                elif result["success"]:
                    result["stop_reason"] = "success"
                elif result["control_steps"] is not None and result["control_steps"] >= control_step_limit:
                    result["stop_reason"] = "control_step_limit"
                else:
                    result["stop_reason"] = "environment_done"
                # Total time includes actions, summaries, and environment calls.
                result["seconds"] = time.monotonic() - started
                return result

        pending = [run_episode(suite, task_id, init_state_id) for suite, task_id, init_state_id in episodes]
        for future in asyncio.as_completed(pending):
            result = await future
            # Save each result immediately so partial runs remain available.
            with (run_directory / "episodes.jsonl").open("a", encoding="utf-8") as records:
                records.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(evaluate(parse_args()))
