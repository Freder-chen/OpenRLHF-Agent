"""Qwen2.5 prompt rendering and output parsing."""

from pathlib import Path

from openrlhf_agent.model.protocols.base import CompletionProtocol
from openrlhf_agent.utils.types import Action

from .common import parse_json_tool_action


class Qwen2p5Protocol(CompletionProtocol):
    """Protocol for Qwen2.5's JSON tool-call format."""

    chat_template = (Path(__file__).parent / "templates" / "qwen2p5.jinja").read_text(
        encoding="utf-8"
    )

    def parse_action(self, text: str) -> Action:
        action = parse_json_tool_action(text, enable_thinking=False)
        action.raw_text = text
        return action
