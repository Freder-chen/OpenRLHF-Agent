"""Use OpenRLHF-Agent's math checker as VIME's reward function."""

from typing import Any

from openrlhf_agent.agentkit.rewards.result_rewards import MathMatchingReward
from vime.utils.types import Sample


reward = MathMatchingReward(correct_score=1.0, format_score=0.1, miss_score=0.05)


async def reward_func(args: Any, sample: Sample, **kwargs: Any) -> float:
    del args, kwargs
    if sample.status == Sample.Status.TRUNCATED:
        return 0.0
    return float(reward.score_response(sample.response or "", sample.label))
