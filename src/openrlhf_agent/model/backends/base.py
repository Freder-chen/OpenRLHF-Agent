"""Interfaces shared by model backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

from openrlhf_agent.utils.types import Action


@dataclass(slots=True)
class GenerationResult:
    """Normalized completion output used by training trajectories."""

    text: str
    token_ids: list[int]
    token_logprobs: list[float] | None = None
    finish_reason: str | None = None
    context_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.token_logprobs is not None and len(self.token_ids) != len(
            self.token_logprobs
        ):
            raise ValueError(
                "Generated token IDs and log probabilities must have the same length."
            )


class Backend(ABC):
    """Backend that generates an action from structured messages."""

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] = (),
        tool_choice: str | None = None,
        previous_response_id: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[Action, int | None]:
        """Return an action and the input-plus-output context size, if known.

        ``tool_choice`` and ``max_tokens`` override only this request;
        None keeps the backend defaults.
        """
