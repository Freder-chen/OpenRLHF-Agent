"""Qwen2.5 search rollout for VIME."""

from typing import Any

from examples.search.vime.rollout import SearchRollout
from openrlhf_agent.model import Qwen2p5Protocol
from vime.utils.types import Sample


async def generate(args: Any, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
    return await SearchRollout(
        args,
        sample,
        sampling_params,
        protocol=Qwen2p5Protocol(),
    ).run()
