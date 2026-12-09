"""Messages and recorded transitions for one context segment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from openrlhf_agent.utils.types import Action, Message, Observation


class AgentRollout:
    """Assemble one context segment without executing models or environments."""

    def __init__(
        self,
        initial_messages: Sequence[Message | Mapping[str, Any]] = (),
    ) -> None:
        self._initial_messages = [
            deepcopy(message) if isinstance(message, Message) else Message(**deepcopy(message))
            for message in initial_messages
        ]
        self._steps: list[tuple[Action, Observation]] = []

    def append(self, action: Action, observation: Observation) -> None:
        """Record independent action and observation snapshots."""

        self._steps.append(deepcopy((action, observation)))

    @property
    def steps(self) -> tuple[tuple[Action, Observation], ...]:
        return deepcopy(tuple(self._steps))

    @property
    def messages(self) -> list[dict[str, Any]]:
        messages = list(self._initial_messages)
        for action, observation in self._steps:
            messages.extend([action.to_message(), *observation.environment_messages])
        return [message.model_dump(exclude_none=True) for message in messages]

    @property
    def num_steps(self) -> int:
        return len(self._steps)

    @property
    def last_observation(self) -> Observation | None:
        return deepcopy(self._steps[-1][1]) if self._steps else None
