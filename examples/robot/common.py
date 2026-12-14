"""Helpers shared by the LIBERO and RoboDojo adapters."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

import httpx


def normalize_quaternion(
    values: Sequence[float],
    *,
    name: str = "quaternion_wxyz",
    check_finite: bool = False,
) -> list[float]:
    """Scale and normalize a wxyz quaternion, rejecting the zero quaternion."""

    scale = max(map(abs, values))
    if scale == 0:
        raise ValueError(f"{name} must be nonzero")

    scaled = [component / scale for component in values]
    if check_finite and not math.isfinite(math.sqrt(sum(c * c for c in scaled))):
        raise ValueError(f"{name} must contain finite numbers")

    norm = math.hypot(*scaled)
    return [component / norm for component in scaled]


class SessionClient:
    """Base client for one simulator session over `/sessions/{id}/{method}`."""

    def __init__(
        self,
        *,
        base_url: str,
        tools: list[dict[str, Any]],
        limits: httpx.Limits | None = None,
    ) -> None:
        self.session_id = uuid4().hex
        self.tools = tools
        client_kwargs: dict[str, Any] = {
            "base_url": base_url,
            "timeout": None,
            "trust_env": False,
        }
        if limits is not None:
            client_kwargs["limits"] = limits
        self.http = httpx.AsyncClient(**client_kwargs)
        self.observation: dict[str, Any] | None = None

    @property
    def success(self) -> bool:
        return bool(self.observation and self.observation["success"])

    async def _request(self, method: str, params: dict[str, Any]) -> Any:
        response = await self.http.post(
            f"/sessions/{self.session_id}/{method}", json=params,
        )
        try:
            payload = response.json()
        except json.JSONDecodeError:
            raise RuntimeError(
                f"Simulator returned HTTP {response.status_code}: {response.text[:200]}"
            ) from None
        if response.is_error:
            self._raise_simulator_error(response, payload)
        return payload

    def _raise_simulator_error(self, response: httpx.Response, payload: Any) -> None:
        """Translate a simulator error payload into a Python exception."""

        raise NotImplementedError

    async def _close_session(self) -> None:
        """Tell the simulator to release the session, if it was created."""

        raise NotImplementedError

    async def close(self) -> None:
        if self.http.is_closed:
            return
        try:
            await self._close_session()
        finally:
            await self.http.aclose()
