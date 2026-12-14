"""Qwen completion protocols for the JSON and nested-tag tool-call formats."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from openrlhf_agent.model.protocols.base import CompletionProtocol
from openrlhf_agent.types import Action, ToolCall

_JSON_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(?P<body>.*?)\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)


def load_template(name: str) -> str:
    """Read one bundled Jinja chat template by name."""

    return (Path(__file__).parent / "templates" / f"{name}.jinja").read_text(encoding="utf-8")


def _split_reasoning(
    text: str,
    *,
    enable_thinking: bool,
) -> tuple[str | None, str, str | None]:
    """Split the optional thinking block off the action text.

    Returns ``(reasoning, body, error)``; an error means thinking was enabled
    but the block was never closed.
    """

    text = text.rstrip().removesuffix("<|im_end|>")
    if not enable_thinking:
        return None, text, None

    end_match = re.search(r"</think>", text, re.IGNORECASE)
    if end_match is None:
        return text.strip() or None, "", "Missing </think> tag. Close the reasoning block before acting."

    reasoning = text[: end_match.start()].strip() or None
    return reasoning, text[end_match.end() :].lstrip(), None


class JsonToolProtocol(CompletionProtocol):
    """Protocol for the JSON <tool_call> format used by Qwen3 and earlier."""

    def __init__(
        self, *, enable_thinking: bool, template_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self.enable_thinking = enable_thinking
        super().__init__(template_kwargs=template_kwargs)

    def parse_output(self, text: str) -> Action:
        """Parse optional reasoning followed by JSON tool calls or a final answer."""

        reasoning, text, error = _split_reasoning(text, enable_thinking=self.enable_thinking)
        if error:
            return Action(reasoning_content=reasoning, error=error)

        content = text.strip()
        matches = list(_JSON_TOOL_CALL_RE.finditer(text))
        if not matches:
            if "<tool_call>" in content.lower():
                return Action(
                    reasoning_content=reasoning,
                    error="Malformed tool call. Close the <tool_call> tag.",
                )
            return Action(content=content or None, reasoning_content=reasoning)

        if _JSON_TOOL_CALL_RE.sub("", content).strip():
            return Action(
                reasoning_content=reasoning,
                error="Unexpected text outside <tool_call> tags.",
            )

        calls: list[ToolCall] = []
        for position, match in enumerate(matches, 1):
            try:
                payload = json.loads(match.group("body"))
            except json.JSONDecodeError as exc:
                return Action(
                    reasoning_content=reasoning,
                    error=f"Invalid tool call #{position}: {exc}",
                )

            if (
                not isinstance(payload, dict)
                or not isinstance(payload.get("name"), str)
                or not isinstance(payload.get("arguments"), dict)
            ):
                return Action(
                    reasoning_content=reasoning,
                    error=f"Invalid tool call #{position}: expected string name and object arguments.",
                )

            calls.append(
                ToolCall(
                    call_id=f"call_{uuid4().hex}",
                    name=payload["name"],
                    arguments=payload["arguments"],
                )
            )

        return Action(tool_calls=calls, reasoning_content=reasoning)


class NestedTagProtocol(CompletionProtocol):
    """Protocol for the nested function/parameter format used since Qwen3.5."""

    supports_multimodal = True

    def __init__(self, *, enable_thinking: bool, **template_kwargs: Any) -> None:
        self.enable_thinking = enable_thinking
        super().__init__(template_kwargs={"enable_thinking": enable_thinking, **template_kwargs})

    def parse_output(self, text: str) -> Action:
        """Parse optional reasoning followed by nested tool calls or a final answer."""

        reasoning, text, error = _split_reasoning(text, enable_thinking=self.enable_thinking)
        if error:
            return Action(reasoning_content=reasoning, error=error)

        content = text.strip()
        matches = list(re.finditer(
            r"<tool_call>\s*<function=(?P<name>[^>\s]+)>\s*(?P<body>.*?)\s*</function>\s*</tool_call>",
            text,
            re.DOTALL | re.IGNORECASE,
        ))
        if not matches:
            if "<tool_call>" in content.lower():
                return Action(
                    reasoning_content=reasoning,
                    error="Malformed tool call. Use nested function and parameter tags.",
                )
            return Action(content=content or None, reasoning_content=reasoning)

        prefix = text[: matches[0].start()].strip()
        suffix = text[matches[-1].end() :].strip()
        has_text_between_calls = any(
            text[left.end() : right.start()].strip()
            for left, right in zip(matches, matches[1:])
        )
        if "<tool_call>" in prefix.lower() or suffix or has_text_between_calls:
            return Action(
                reasoning_content=reasoning,
                error="Malformed tool call or unexpected text between tool calls.",
            )

        calls: list[ToolCall] = []
        for position, match in enumerate(matches, 1):
            arguments: dict[str, Any] = {}
            body = match.group("body")
            cursor = 0
            for parameter in re.finditer(
                r"<parameter=(?P<name>[^>\s]+)>\s*(?P<value>.*?)\s*</parameter>",
                body,
                re.DOTALL | re.IGNORECASE,
            ):
                if body[cursor : parameter.start()].strip():
                    return Action(
                        reasoning_content=reasoning,
                        error=f"Invalid tool call #{position}: text outside <parameter> tags.",
                    )
                key = parameter.group("name")
                if key in arguments:
                    return Action(
                        reasoning_content=reasoning,
                        error=f"Invalid tool call #{position}: duplicate parameter {key}.",
                    )
                value = parameter.group("value").strip()
                # Parameters are untyped text; keep the string when it is not JSON.
                try:
                    arguments[key] = json.loads(value)
                except json.JSONDecodeError:
                    arguments[key] = value
                cursor = parameter.end()

            if body[cursor:].strip():
                return Action(
                    reasoning_content=reasoning,
                    error=f"Invalid tool call #{position}: text outside <parameter> tags.",
                )
            calls.append(
                ToolCall(
                    call_id=f"call_{uuid4().hex}",
                    name=match.group("name"),
                    arguments=arguments,
                )
            )

        return Action(content=prefix or None, tool_calls=calls, reasoning_content=reasoning)


class Qwen2p5Protocol(JsonToolProtocol):
    """Protocol for Qwen2.5's JSON tool-call format, which has no thinking block."""

    chat_template = load_template("qwen2p5")

    def __init__(self) -> None:
        super().__init__(enable_thinking=False)


class Qwen3Protocol(JsonToolProtocol):
    """Qwen3 protocol with optional thinking output."""

    chat_template = load_template("qwen3")

    def __init__(self, *, enable_thinking: bool) -> None:
        super().__init__(
            enable_thinking=enable_thinking,
            template_kwargs={"enable_thinking": enable_thinking},
        )


class Qwen3p5Protocol(NestedTagProtocol):
    """Protocol for the Qwen3.5 nested-tag tool format."""

    chat_template = load_template("qwen3p5")

    def __init__(self, *, enable_thinking: bool = True, add_vision_id: bool = False) -> None:
        super().__init__(enable_thinking=enable_thinking, add_vision_id=add_vision_id)


class Qwen3p6Protocol(NestedTagProtocol):
    """Protocol for the Qwen3.6 nested-tag tool format."""

    chat_template = load_template("qwen3p6")

    def __init__(
        self,
        *,
        enable_thinking: bool = True,
        preserve_thinking: bool = False,
        add_vision_id: bool = False,
    ) -> None:
        super().__init__(
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            add_vision_id=add_vision_id,
        )


class Qwen3p8Protocol(NestedTagProtocol):
    """Protocol for Qwen3.8, including its reasoning-effort controls."""

    chat_template = load_template("qwen3p8")

    def __init__(
        self,
        *,
        enable_thinking: bool = True,
        preserve_thinking: bool = True,
        reasoning_effort: Literal["xhigh", "medium", "low"] = "xhigh",
        add_vision_id: bool = False,
    ) -> None:
        super().__init__(
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            reasoning_effort=reasoning_effort,
            add_vision_id=add_vision_id,
        )
