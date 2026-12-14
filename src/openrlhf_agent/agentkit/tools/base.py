"""Base class for tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Tool(ABC):
    """A function that an agent can call."""

    name: str
    description: str
    parameters: dict[str, Any]

    @abstractmethod
    async def call(
        self,
        arguments: dict[str, Any],
    ) -> str | list[dict[str, Any]]:
        """Execute the tool and return its content."""
