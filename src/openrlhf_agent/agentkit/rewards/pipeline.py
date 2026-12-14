"""Reward pipeline orchestrating process/result strategies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from openrlhf_agent.agentkit.rewards.process import ProcessReward
from openrlhf_agent.agentkit.rewards.result import ResultReward
from openrlhf_agent.types import Action, Message


class RewardPipeline:
    """Combine process and result rewards for one rollout."""

    def __init__(
        self,
        *,
        process_rewards: Sequence[ProcessReward] = (),
        result_rewards: Sequence[ResultReward] = (),
    ) -> None:
        if not process_rewards and not result_rewards:
            raise ValueError("RewardPipeline requires at least one reward")
        self.process_rewards = list(process_rewards)
        self.result_rewards = list(result_rewards)

    async def score(
        self,
        *,
        action: Action,
        label: Any,
        done: bool,
        question: Sequence[Message] = (),
    ) -> float:
        """Compute a scalar reward for the latest action."""

        # Result rewards check the label themselves; process rewards do not need one.
        if done:
            scores = [
                await reward.score(action=action, label=label, question=question)
                for reward in self.result_rewards
            ]
        else:
            scores = [await reward.score(action=action) for reward in self.process_rewards]
        return sum(scores)
