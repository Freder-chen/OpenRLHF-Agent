"""Messages, tool calls, actions, and observations shared by the runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel


class ToolCall(BaseModel):
    """One tool invocation requested by the model."""

    call_id: str
    name: str
    arguments: dict[str, Any] | None = None
    error: str | None = None


class Message(BaseModel):
    """Single chat turn tracked inside the session memory."""

    role: str
    content: str | list[dict[str, Any]] | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    reasoning_content: str | None = None
    response_output: list[dict[str, Any]] | None = None


@dataclass
class Action:
    """Assistant reply split into text and tool calls."""

    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    reasoning_content: str | None = None
    error: str | None = None
    raw_output: str | list[dict[str, Any]] | None = field(default=None, repr=False)

    def to_message(self) -> Message:
        """Convert the action into an assistant message."""

        # Keep the raw text of an unparseable reply so the model sees what it wrote.
        if isinstance(self.raw_output, str) and self.error and not self.tool_calls:
            return Message(role="assistant", content=self.raw_output)

        return Message(
            role="assistant",
            content=self.content or None,
            tool_calls=self.tool_calls or None,
            reasoning_content=self.reasoning_content or None,
            response_output=self.raw_output if isinstance(self.raw_output, list) else None,
        )


@dataclass
class Observation:
    """Environment feedback after an action, without the assistant message."""

    step_index: int
    environment_messages: list[Message] = field(default_factory=list)
    done: bool = False
    reward: float | None = None
