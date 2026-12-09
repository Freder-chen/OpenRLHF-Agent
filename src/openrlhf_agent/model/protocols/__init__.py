"""Completion-model prompt protocols."""

from .base import CompletionProtocol, RenderedPrompt
from .qwen import (
    Qwen2p5Protocol,
    Qwen3Protocol,
    Qwen3p5Protocol,
    Qwen3p6Protocol,
    Qwen3p8Protocol,
)
