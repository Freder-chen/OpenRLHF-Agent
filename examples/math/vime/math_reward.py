"""Use OpenRLHF-Agent's math checker as VIME's reward function."""

from typing import Any

from vime.utils.types import Sample

from openrlhf_agent.agentkit.rewards import MathMatchingReward

REWARD = MathMatchingReward(miss_score=0.05)


async def reward_func(args: Any, sample: Sample, **kwargs: Any) -> float:
    del args, kwargs
    if sample.status == Sample.Status.TRUNCATED:
        return 0.0
    return float(REWARD.score_response(sample.response or "", sample.label))
