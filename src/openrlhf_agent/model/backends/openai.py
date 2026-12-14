"""OpenAI Chat Completions and Responses API backends."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from openai import AsyncOpenAI

from openrlhf_agent.model.backends.base import Backend
from openrlhf_agent.model.backends.convert import to_chat_messages, to_content
from openrlhf_agent.types import Action, ToolCall


class OpenAIChatBackend(Backend):
    """Generate actions through OpenAI's Chat Completions API."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str,
        request: Mapping[str, Any],
        timeout: float = 600.0,
    ) -> None:
        self.request = dict(request)
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )

    async def generate(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] = (),
        tool_choice: str | None = None,
    ) -> tuple[Action, int | None]:
        request: dict[str, Any] = {
            **self.request,
            "messages": to_chat_messages(messages),
            "tools": list(tools),
        }
        if tool_choice is not None:
            request["tool_choice"] = tool_choice

        response = await self.client.chat.completions.create(**request)
        message = response.choices[0].message

        content = message.content or message.refusal
        reasoning = getattr(message, "reasoning", None) or getattr(
            message, "reasoning_content", None
        )

        calls: list[ToolCall] = []
        error = None
        for call in message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments)
            except json.JSONDecodeError:
                error = (
                    f"Malformed tool arguments for {call.function.name}: "
                    f"invalid JSON: {call.function.arguments}"
                )
                break
            calls.append(
                ToolCall(
                    call_id=call.id,
                    name=call.function.name,
                    arguments=arguments,
                )
            )

        return Action(
            content=content,
            tool_calls=None if error else calls or None,
            reasoning_content=reasoning,
            error=error,
        ), response.usage.total_tokens if response.usage is not None else None

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""

        await self.client.close()


class OpenAIResponsesBackend(Backend):
    """Generate stateless Responses actions using client-side history."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str,
        request: Mapping[str, Any],
        timeout: float = 600.0,
    ) -> None:
        self.request = {**request, "store": False}
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )

    async def generate(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] = (),
        tool_choice: str | None = None,
    ) -> tuple[Action, int | None]:
        input_items: list[dict[str, Any]] = []
        for message in messages:
            if (output := message.get("response_output")) is not None:
                input_items.extend(output)
                continue
            content = to_content(message.get("content"), target="responses")
            if message["role"] == "tool":
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message["tool_call_id"],
                        "output": content or "",
                    }
                )
                continue

            if content is not None:
                input_items.append({"role": message["role"], "content": content})
            input_items.extend(
                {
                    "type": "function_call",
                    "call_id": call["call_id"],
                    "name": call["name"],
                    "arguments": json.dumps(
                        call.get("arguments") or {},
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                }
                for call in message.get("tool_calls") or []
            )

        request: dict[str, Any] = {
            **self.request,
            "input": input_items,
            "tools": [
                {**tool["function"], "type": "function"}
                for tool in tools
            ],
        }
        if tool_choice is not None:
            request["tool_choice"] = tool_choice

        response = await self.client.responses.create(**request)
        context_tokens = response.usage.total_tokens if response.usage is not None else None

        content_messages: list[str] = []
        reasoning_items: list[str] = []
        calls: list[ToolCall] = []
        error = None
        for item in response.output:
            if item.type == "reasoning":
                reasoning_text = "".join(
                    part.text for part in (item.content or item.summary)
                )
                if reasoning_text:
                    reasoning_items.append(reasoning_text)
            elif item.type == "message":
                content_messages.append(
                    "".join(
                        part.text if part.type == "output_text" else part.refusal
                        for part in item.content
                        if part.type in {"output_text", "refusal"}
                    )
                )
            elif item.type == "function_call":
                call = ToolCall(call_id=item.call_id, name=item.name)
                try:
                    arguments = json.loads(item.arguments)
                except json.JSONDecodeError:
                    call.error = (
                        f"Malformed tool arguments for {item.name}: "
                        f"invalid JSON: {item.arguments}"
                    )
                else:
                    if isinstance(arguments, dict):
                        call.arguments = arguments
                    else:
                        call.error = f"Tool arguments for {item.name} must be a JSON object."
                error = call.error or error
                calls.append(call)

        return Action(
            content="\n".join(content_messages) or None,
            tool_calls=calls or None,
            reasoning_content="\n".join(reasoning_items) or None,
            error=error,
            raw_output=[item.model_dump(mode="json", exclude_none=True) for item in response.output],
        ), context_tokens

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""

        await self.client.close()
