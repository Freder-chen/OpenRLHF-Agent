"""Process rewards that score intermediate tool steps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from openrlhf_agent.types import Action


class ProcessReward(ABC):
    """Scores intermediate planning/tool steps."""

    @abstractmethod
    async def score(self, *, action: Action) -> float:
        """Return the reward associated with the latest tool usage."""


@dataclass
class ToolFormatReward(ProcessReward):
    """Penalize an action if it fails to parse or contains any invalid tool call."""

    penalty: float = -0.1

    async def score(self, *, action: Action) -> float:
        invalid = bool(action.error) or any(
            call.error or not call.name.strip() for call in action.tool_calls or []
        )
        return self.penalty if invalid else 0.0


@dataclass
class ToolCallPenalty(ProcessReward):
    """Apply a fixed penalty when an action calls one named tool."""

    tool_name: str
    penalty: float = -0.1

    async def score(self, *, action: Action) -> float:
        called = any(call.name == self.tool_name for call in action.tool_calls or [])
        return self.penalty if called else 0.0
