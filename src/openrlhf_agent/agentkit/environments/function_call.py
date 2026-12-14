"""Environment for agents that call tools."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from openrlhf_agent.agentkit.environments.base import Environment
from openrlhf_agent.agentkit.tools import Tool
from openrlhf_agent.types import Action, Message, ToolCall


class FunctionCallEnvironment(Environment):
    """Function call environment with tool and plain-text finals."""

    def __init__(
        self,
        *,
        system_prompt: str,
        tools: Sequence[Tool],
        max_steps: int | None = None,
    ) -> None:
        super().__init__(system_prompt=system_prompt, tools=tools, max_steps=max_steps)

    async def step(self, action: Action) -> tuple[list[Message], bool]:
        """Apply one assistant action and return its observations."""

        self.step_index += 1
        if action.error:
            observations = self._invalid_action_message(
                action,
                hint=" Use the tool-call format or reply with plain text.",
            )
            return observations, self._step_limit_reached()
        if not action.tool_calls:
            return [], True

        observations = await asyncio.gather(
            *(self._run_tool_call(call) for call in action.tool_calls)
        )
        return observations, self._step_limit_reached()

    async def _run_tool_call(self, tool_call: ToolCall) -> Message:
        if tool_call.error:
            return Message(
                role="tool",
                content=f"Invalid tool call: {tool_call.error}",
                tool_call_id=tool_call.call_id,
            )

        name = tool_call.name.strip()
        if not name:
            return Message(
                role="tool",
                content="Tool name is required.",
                tool_call_id=tool_call.call_id,
            )

        if name not in self.tools:
            available_tools = ", ".join(self.tools) or "none"
            return Message(
                role="tool",
                content=f"Unknown tool '{name}'. Available tools: {available_tools}.",
                tool_call_id=tool_call.call_id,
            )

        # Unlike the robot environment, tool failures stay plain feedback here
        # and never set action.error, so the model can retry the same call.
        try:
            result = await self.tools[name].call(tool_call.arguments or {})
        except Exception as error:
            return Message(
                role="tool",
                content=f"Tool '{name}' failed: {error}. Revise the arguments.",
                tool_call_id=tool_call.call_id,
            )

        return Message(role="tool", content=result, tool_call_id=tool_call.call_id)
