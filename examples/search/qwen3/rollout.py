"""Qwen3 search rollout for VIME."""

from typing import Any

from examples.search.vime.rollout import SearchRollout
from openrlhf_agent.model import Qwen3Protocol
from vime.utils.types import Sample


async def generate(args: Any, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
    return await SearchRollout(
        args,
        sample,
        sampling_params,
        protocol=Qwen3Protocol(enable_thinking=True),
    ).run()
