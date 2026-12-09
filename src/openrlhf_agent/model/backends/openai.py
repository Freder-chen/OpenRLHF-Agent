"""OpenAI Chat Completions and Responses API backends."""

from __future__ import annotations

import json
from collections.abc import Mapping
from types import TracebackType
from typing import Any, Sequence

from openai import AsyncOpenAI

from openrlhf_agent.model.backends.base import Backend
from openrlhf_agent.utils.types import Action, ToolCall


def _image_url(part: Mapping[str, Any]) -> tuple[Any, Any]:
    if "image" in part:
        payload = part["image"]
    elif "image_url" in part:
        payload = part["image_url"]
    elif part.get("type") in {"image", "image_url", "input_image"}:
        payload = part.get("url")
    else:
        raise ValueError(f"Unsupported content type: {part.get('type')!r}")

    detail = part.get("detail")
    if isinstance(payload, Mapping):
        detail = payload.get("detail", detail)
        payload = payload.get("url")
    return payload, "auto" if detail is None else detail


def _to_chat_content(
    content: str | list[dict[str, Any]] | None,
) -> str | list[dict[str, Any]] | None:
    """Normalize text and images for chat requests."""
    if not isinstance(content, list):
        return content

    converted: list[dict[str, Any]] = []
    for part in content:
        if part["type"] in {"text", "input_text"}:
            converted.append({"type": "text", "text": part["text"]})
        else:
            url, detail = _image_url(part)
            converted.append(
                {
                    "type": "image_url",
                    "image_url": {"url": url, "detail": detail},
                }
            )
    return converted


def _to_responses_content(
    content: str | list[dict[str, Any]] | None,
) -> str | list[dict[str, Any]] | None:
    if not isinstance(content, list):
        return content

    converted: list[dict[str, Any]] = []
    for part in content:
        if part["type"] in {"text", "input_text"}:
            converted.append({"type": "input_text", "text": part["text"]})
        else:
            url, detail = _image_url(part)
            converted.append(
                {
                    "type": "input_image",
                    "image_url": url,
                    "detail": detail,
                }
            )
    return converted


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
        previous_response_id: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[Action, int | None]:
        if previous_response_id is not None:
            raise ValueError("Chat Completions does not support previous_response_id")

        # Prepare messages without changing the rollout history.
        request_messages: list[dict[str, Any]] = []
        for source in messages:
            message = source.copy()
            if "content" in message:
                message["content"] = _to_chat_content(message["content"])

            # Tool arguments are JSON strings in the request.
            if calls := message.get("tool_calls"):
                message["tool_calls"] = [
                    {
                        "id": call["call_id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(
                                call.get("arguments") or {},
                                ensure_ascii=False,
                                allow_nan=False,
                            ),
                        },
                    }
                    for call in calls
                ]
            request_messages.append(message)

        # Send the prepared messages to the model.
        request: dict[str, Any] = {
            **self.request,
            "messages": request_messages,
            "tools": list(tools),
        }
        if tool_choice is not None:
            request["tool_choice"] = tool_choice
        if max_tokens is not None:
            request["max_completion_tokens"] = max_tokens

        response = await self.client.chat.completions.create(**request)
        message = response.choices[0].message

        # Read assistant text, reasoning, and tool calls.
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

    async def __aenter__(self) -> OpenAIChatBackend:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()


class OpenAIResponsesBackend(Backend):
    """Generate actions through OpenAI's Responses API."""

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
        previous_response_id: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[Action, int | None]:
        input_items: list[dict[str, Any]] = []
        for message in messages:
            content = _to_responses_content(message.get("content"))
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
            "previous_response_id": previous_response_id,
            "store": True,
        }
        if tool_choice is not None:
            request["tool_choice"] = tool_choice
        if max_tokens is not None:
            request["max_output_tokens"] = max_tokens

        response = await self.client.responses.create(**request)
        if not response.id:
            raise RuntimeError("Responses API returned no response ID for continuation")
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
                try:
                    arguments = json.loads(item.arguments)
                except json.JSONDecodeError:
                    error = (
                        f"Malformed tool arguments for {item.name}: "
                        f"invalid JSON: {item.arguments}"
                    )
                    continue
                if not isinstance(arguments, dict):
                    error = f"Tool arguments for {item.name} must be a JSON object."
                    continue
                calls.append(
                    ToolCall(
                        call_id=item.call_id,
                        name=item.name,
                        arguments=arguments,
                    )
                )

        return Action(
            content="\n".join(content_messages) or None,
            tool_calls=None if error else calls or None,
            reasoning_content="\n".join(reasoning_items) or None,
            error=error,
            response_id=response.id if error is None else None,
        ), response.usage.total_tokens if response.usage is not None else None

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""

        await self.client.close()

    async def __aenter__(self) -> OpenAIResponsesBackend:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()
