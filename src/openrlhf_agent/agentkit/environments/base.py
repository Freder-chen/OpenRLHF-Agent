"""Shared interfaces for agent environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from openrlhf_agent.agentkit.tools import Tool
from openrlhf_agent.types import Action, Message


class Environment(ABC):
    """Base class for stateful agent environments."""

    def __init__(
        self,
        *,
        system_prompt: str,
        tools: Sequence[Tool] = (),
        max_steps: int | None = None,
    ) -> None:
        self.tools = {tool.name: tool for tool in tools}
        if len(self.tools) != len(tools):
            raise ValueError("Tool names must be unique.")

        if max_steps is not None and max_steps < 1:
            raise ValueError("max_steps must be at least 1 or None")

        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.step_index = 0

    def tools_manifest(self) -> list[dict[str, Any]]:
        """Return tools in the OpenAI function-calling format."""

        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self.tools.values()
        ]

    async def reset(self) -> None:
        """Reset one environment task without constructing messages."""

        self.step_index = 0

    def validate_action(self, action: Action) -> None:
        """Optionally reject an action before execution with a validation error."""

    def should_stop(self) -> bool:
        """Report supplemental stopping conditions, including after reset."""

        return False

    def _invalid_action_message(
        self, action: Action, *, hint: str = "",
    ) -> list[Message]:
        """Build the feedback for an action rejected before any tool ran."""

        reason = f"Invalid response: {action.error}. No tools were executed."
        if action.tool_calls:
            return [
                Message(role="tool", content=reason, tool_call_id=call.call_id)
                for call in action.tool_calls
            ]
        return [Message(role="user", content=reason + hint)]

    def _step_limit_reached(self) -> bool:
        """Report whether the configured step budget is used up."""

        return self.max_steps is not None and self.step_index >= self.max_steps

    def context_messages(self) -> list[Message]:
        """Return the system instructions; subclasses append current task context. No I/O."""

        return [Message(role="system", content=self.system_prompt)]

    @abstractmethod
    async def step(self, action: Action) -> tuple[list[Message], bool]:
        """Run one environment transition and return (observations, done)."""
