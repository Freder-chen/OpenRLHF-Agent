"""Environment that ends after one plain-text assistant reply."""

from __future__ import annotations

from openrlhf_agent.agentkit.environments.base import Environment
from openrlhf_agent.types import Action, Message


class SingleTurnEnvironment(Environment):
    """Minimal environment that accepts only one assistant reply."""

    async def step(self, action: Action) -> tuple[list[Message], bool]:
        self.step_index += 1
        return [], True
