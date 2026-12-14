"""Message conversion shared by the OpenAI and vLLM backends."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal


def to_content(
    content: str | list[dict[str, Any]] | None,
    *,
    target: Literal["chat", "responses"],
) -> str | list[dict[str, Any]] | None:
    """Normalize text and image parts for a chat or Responses request."""

    if not isinstance(content, list):
        return content

    converted: list[dict[str, Any]] = []
    for part in content:
        if part["type"] in {"text", "input_text"}:
            text_type = "text" if target == "chat" else "input_text"
            converted.append({"type": text_type, "text": part["text"]})
            continue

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
        url, detail = payload, "auto" if detail is None else detail

        if target == "chat":
            converted.append(
                {"type": "image_url", "image_url": {"url": url, "detail": detail}}
            )
        else:
            converted.append(
                {"type": "input_image", "image_url": url, "detail": detail}
            )
    return converted


def to_chat_messages(
    messages: Sequence[dict[str, Any]], *, allow_nan: bool = False,
) -> list[dict[str, Any]]:
    """Prepare Chat-compatible requests without changing the rollout history."""

    converted: list[dict[str, Any]] = []
    for source in messages:
        message = source.copy()
        message.pop("response_output", None)
        if "content" in message:
            message["content"] = to_content(message["content"], target="chat")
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
                            allow_nan=allow_nan,
                        ),
                    },
                }
                for call in calls
            ]
        converted.append(message)
    return converted
