"""Messages and recorded transitions for one context segment."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

from openrlhf_agent.types import Action, Message, Observation


def messages_from_steps(
    initial_messages: Sequence[Message],
    steps: Sequence[tuple[Action, Observation]],
) -> list[dict[str, Any]]:
    """Render initial messages plus action/observation steps as chat messages."""

    messages = list(initial_messages)
    for action, observation in steps:
        messages.extend([action.to_message(), *observation.environment_messages])
    return [message.model_dump(exclude_none=True) for message in messages]


class AgentRollout:
    """Assemble one context segment without executing models or environments."""

    def __init__(self, initial_messages: Sequence[Message]) -> None:
        self._initial_messages = deepcopy(list(initial_messages))
        self._steps: list[tuple[Action, Observation]] = []

    def append(self, action: Action, observation: Observation) -> None:
        """Record independent action and observation snapshots."""

        self._steps.append(deepcopy((action, observation)))

    @property
    def steps(self) -> tuple[tuple[Action, Observation], ...]:
        return deepcopy(tuple(self._steps))

    @property
    def messages(self) -> list[dict[str, Any]]:
        return messages_from_steps(self._initial_messages, self._steps)
