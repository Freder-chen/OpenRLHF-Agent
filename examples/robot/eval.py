"""Evaluate a vision-language agent on LIBERO or RoboDojo through the Responses API."""

import argparse
import asyncio
import json
import sys
import time
from contextlib import aclosing
from datetime import datetime, timezone
from pathlib import Path

import httpx

from examples.robot.libero import protocol as libero_protocol
from examples.robot.libero.client import (
    CONTROL_STEP_LIMITS,
    LIBERO_SYSTEM_PROMPT,
    LiberoClient,
    LiberoEnvironment,
)
from examples.robot.robodojo import protocol as robodojo_protocol
from examples.robot.robodojo.client import (
    ROBODOJO_SYSTEM_PROMPT,
    RoboDojoClient,
    RoboDojoEnvironment,
)
from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.agentkit.session import SUMMARY_PROMPT
from openrlhf_agent.model import OpenAIResponsesBackend
from openrlhf_agent.runtime import AgentRuntime

# Change these to evaluate a subset of each LIBERO suite.
TASKS_PER_SUITE = 10
INIT_STATES_PER_TASK = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--concurrency", type=int, default=1)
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
    common.add_argument(
        "--output", type=Path,
        help="Output directory; resume if it exists (default: data/robot/<env>/eval)",
    )
    subparsers = parser.add_subparsers(dest="env", required=True)
    subparsers.add_parser("libero", parents=[common], allow_abbrev=False, help="Evaluate all LIBERO episodes")
    subparsers.add_parser("robodojo", parents=[common], allow_abbrev=False, help="Evaluate all RoboDojo episodes")
    args = parser.parse_args()
    if not args.model.strip() or not args.base_url.strip():
        parser.error("--model and --base-url must have nonempty values")
    if not args.api_key:
        parser.error("--api-key must have a nonempty value")
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    if args.compact_after_tokens < 0:
        parser.error("--compact-after-tokens must be nonnegative")
    # Separate defaults keep LIBERO and RoboDojo runs from resuming each other.
    if args.output is None:
        args.output = Path("data/robot") / args.env / "eval"
    return args


async def evaluate(args: argparse.Namespace) -> None:
    if args.env == "libero":
        protocol = libero_protocol
        episode_fields = ("suite", "task_id", "init_state_id")
        episodes = [
            {"suite": suite, "task_id": task_id, "init_state_id": init_state_id}
            for suite in CONTROL_STEP_LIMITS
            for task_id in range(TASKS_PER_SUITE)
            for init_state_id in range(INIT_STATES_PER_TASK)
        ]
        environment_config = {
            "system_prompt": LIBERO_SYSTEM_PROMPT,
            "control_step_limits": CONTROL_STEP_LIMITS,
            "images": {
                "render_size_wh": [protocol.RENDER_SIDE, protocol.RENDER_SIDE],
                "vlm_size_wh": list(protocol.vlm_image_size(protocol.RENDER_SIDE, protocol.RENDER_SIDE)),
                "jpeg_quality": protocol.VLM_JPEG_QUALITY,
            },
        }
    else:
        protocol = robodojo_protocol
        episode_fields = ("task_name", "layout_seed", "layout_index")
        async with httpx.AsyncClient(base_url=args.env_url, timeout=None, trust_env=False) as client:
            response = await client.get("/episodes")
            response.raise_for_status()
            catalog = response.json()
        episodes = catalog["episodes"]
        for task_name, reason in catalog["skipped_tasks"].items():
            print(f"Skipping RoboDojo task {task_name}: {reason}", file=sys.stderr, flush=True)
        if not episodes:
            raise ValueError("The RoboDojo server has no supported evaluation episodes")
        environment_config = {
            "system_prompt": ROBODOJO_SYSTEM_PROMPT,
            **catalog,
        }
    request = {
        "model": args.model,
        "reasoning": {"effort": args.reasoning_effort},
        "tool_choice": "auto",
        "parallel_tool_calls": False,
    }
    async with OpenAIResponsesBackend(
        base_url=args.base_url,
        api_key=args.api_key,
        request=request,
    ) as backend:
        config = {
            "env": args.env,
            "model": args.model,
            "base_url": args.base_url,
            "env_url": args.env_url,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "request": backend.request.copy(),
            "action_tool": protocol.ACTION_TOOL,
            "control_hz": protocol.CONTROL_HZ,
            "max_hold_steps": protocol.MAX_HOLD_STEPS,
            "max_translation_m": protocol.MAX_TRANSLATION_M,
            "max_rotation_rad": protocol.MAX_ROTATION_RAD,
            "concurrency": args.concurrency,
            **environment_config,
            "compact": {
                "compact_after_tokens": args.compact_after_tokens or None,
                "summary_prompt": SUMMARY_PROMPT,
            },
        }
        run_directory = args.output
        completed = set()
        if run_directory.exists():
            with (run_directory / "config.json").open(encoding="utf-8") as config_file:
                saved_config = json.load(config_file)
            changed = sorted(
                name for name in config.keys() | saved_config.keys()
                # These may differ between resumed runs without invalidating earlier results.
                if name not in {"started_at", "concurrency", "base_url", "env_url"}
                and config.get(name) != saved_config.get(name)
            )
            if changed:
                raise ValueError(f"Cannot resume with changed configuration: {', '.join(changed)}")

            with (run_directory / "episodes.jsonl").open("r+b") as records:
                while line := records.readline():
                    try:
                        result = json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        if line.endswith(b"\n"):
                            raise
                        records.truncate(records.tell() - len(line))
                        print("Discarded an incomplete final result record", file=sys.stderr, flush=True)
                        break
                    if not line.endswith(b"\n"):
                        records.write(b"\n")
                    if result["stop_reason"] != "error":
                        completed.add(tuple(result[name] for name in episode_fields))
        else:
            run_directory.mkdir(parents=True, exist_ok=False)
            (run_directory / "traces").mkdir()
            (run_directory / "episodes.jsonl").touch(exist_ok=False)
            with (run_directory / "config.json").open("x", encoding="utf-8") as config_file:
                json.dump(config, config_file, ensure_ascii=False, indent=2)
                config_file.write("\n")

        remaining = [episode for episode in episodes if tuple(episode[name] for name in episode_fields) not in completed]
        print(f"Evaluating {len(remaining)} of {len(episodes)} {args.env} episodes", file=sys.stderr, flush=True)
        if not remaining:
            return
        semaphore = asyncio.Semaphore(args.concurrency)

        async def run_episode(episode: dict) -> dict:
            async with semaphore:
                started = time.monotonic()
                if args.env == "libero":
                    limit = CONTROL_STEP_LIMITS[episode["suite"]]
                    client = LiberoClient(
                        **episode, base_url=args.env_url, max_control_steps=limit,
                    )
                    environment = LiberoEnvironment(
                        client=client,
                        system_prompt=LIBERO_SYSTEM_PROMPT.format(
                            max_control_steps=limit,
                        ),
                    )
                else:
                    client = RoboDojoClient(**episode, base_url=args.env_url)
                    environment = RoboDojoEnvironment(client=client, system_prompt=ROBODOJO_SYSTEM_PROMPT)
                trace_path = run_directory / "traces" / f"{client.session_id}.jsonl"
                session = AgentSession(
                    environment=environment,
                    compact_after_tokens=args.compact_after_tokens or None,
                )
                result = {
                    "env": args.env,
                    **episode,
                    "session_id": client.session_id,
                    "success": False,
                    "steps": 0,
                    "control_steps": None,
                    "trace": str(trace_path.resolve()),
                }
                termination_reason = None
                control_step_limit = None
                try:
                    async with environment:
                        try:
                            runtime = AgentRuntime(backend=backend, session=session)
                            async with aclosing(runtime.run([])) as messages:
                                async for _ in messages:
                                    pass
                        finally:
                            # Save the final state before environment cleanup.
                            observation = client.observation or {}
                            termination_reason = observation.get("termination_reason")
                            control_step_limit = observation.get("step_limit")
                            result.update(
                                success=client.success,
                                steps=environment.step_index,
                                control_steps=observation.get("control_steps"),
                                control_step_limit=control_step_limit,
                            )
                            if args.env == "robodojo":
                                result.update(client.metadata)
                            with trace_path.open("x", encoding="utf-8") as trace:
                                for message in session.history:
                                    trace.write(json.dumps(message, ensure_ascii=False) + "\n")
                except Exception as error:
                    result["error"] = f"{type(error).__name__}: {error}".replace(args.api_key, "<redacted>")
                if "error" in result:
                    result["stop_reason"] = "error"
                elif result["success"]:
                    result["stop_reason"] = "success"
                elif termination_reason:
                    result["stop_reason"] = termination_reason
                elif (
                    control_step_limit is not None
                    and result["control_steps"] is not None
                    and result["control_steps"] >= control_step_limit
                ):
                    result["stop_reason"] = "control_step_limit"
                else:
                    result["stop_reason"] = "environment_done"
                # Total time includes actions, summaries, and environment calls.
                result["seconds"] = time.monotonic() - started
                return result

        pending = [asyncio.create_task(run_episode(episode)) for episode in remaining]
        try:
            for future in asyncio.as_completed(pending):
                result = await future
                # Save each result immediately so partial runs remain available.
                with (run_directory / "episodes.jsonl").open("a", encoding="utf-8") as records:
                    records.write(json.dumps(result, ensure_ascii=False) + "\n")
                print(json.dumps(result, ensure_ascii=False), flush=True)
        finally:
            for future in pending:
                future.cancel()
            await asyncio.gather(*pending, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(evaluate(parse_args()))
