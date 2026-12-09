"""Execute model inference for an agent session and stream messages."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from typing import Any

from openrlhf_agent.agentkit.session import AgentSession
from openrlhf_agent.model.backends.base import Backend
from openrlhf_agent.utils.types import Message


class AgentRuntime:
    """Combine a model backend with a session, without owning task history."""

    def __init__(
        self,
        backend: Backend,
        session: AgentSession,
        *,
        max_tokens: int | None = None,
    ) -> None:
        self.backend = backend
        self.session = session
        self.max_tokens = max_tokens

    async def run(
        self,
        messages: Sequence[dict[str, Any]] | str | None = None,
        *,
        label: Any = None,
    ) -> AsyncIterator[Message]:
        """Start a new task, yielding assistant and environment messages per step."""

        # Start a new task with fresh inference state.
        previous_response_id = None
        observation = None
        context_tokens = None
        await self.session.reset(messages)
        tools = self.session.environment.tools_manifest()

        while not self.session.done:
            # Keep tool definitions in the prefix, but request only summary text.
            if self.session.should_compact(context_tokens):
                summary_messages = self.session.build_summary_messages()
                summary_action, _ = await self.backend.generate(
                    summary_messages, tools=tools, tool_choice="none",
                    previous_response_id=None, max_tokens=self.max_tokens,
                )
                if summary_action.error or summary_action.tool_calls:
                    raise ValueError("Summary generation failed or returned tool calls")

                self.session.compact(summary_action.content or "")
                previous_response_id = None

            # Active Responses chains need only the latest environment feedback.
            request_messages = (
                [
                    message.model_dump(exclude_none=True)
                    for message in observation.environment_messages
                ]
                if previous_response_id is not None and observation is not None
                else self.session.current_rollout.messages
            )
            action, context_tokens = await self.backend.generate(
                request_messages, tools=tools, previous_response_id=previous_response_id,
                max_tokens=self.max_tokens,
            )

            # Execute and record the action before yielding message snapshots.
            observation, _ = await self.session.step(action, label=label)
            previous_response_id = action.response_id
            for message in [action.to_message(), *observation.environment_messages]:
                yield message.model_copy(deep=True)

    async def run_final(
        self,
        messages: Sequence[dict[str, Any]] | str | None = None,
        *,
        label: Any = None,
    ) -> str | None:
        """Start a new task and return the last assistant text."""

        # Assistant content is already normalized to text or None.
        answer = None
        async with aclosing(self.run(messages, label=label)) as stream:
            async for message in stream:
                if message.role == "assistant" and message.content is not None:
                    answer = message.content
        return answer
