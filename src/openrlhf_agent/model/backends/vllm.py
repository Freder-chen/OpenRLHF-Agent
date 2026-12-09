"""vLLM backend with server-rendered messages and native token generation."""

from __future__ import annotations

import json
from types import TracebackType
from typing import Any, Mapping, Sequence

import httpx

from openrlhf_agent.model.backends.base import Backend, GenerationResult
from openrlhf_agent.model.backends.openai import _to_chat_content
from openrlhf_agent.model.protocols.base import CompletionProtocol
from openrlhf_agent.utils.types import Action


class VLLMBackend(Backend):
    """Generate actions or exact token output through vLLM-specific endpoints."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        protocol: CompletionProtocol,
        api_key: str | None = None,
        timeout: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.protocol = protocol
        self.model = model
        self.client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
            timeout=timeout,
            transport=transport,
        )

    async def generate_tokens(
        self,
        token_ids: list[int],
        max_tokens: int | None = None,
        *,
        images: Sequence[Any] | None = None,
        sampling_params: Mapping[str, Any] | None = None,
        return_logprobs: bool = False,
        session_id: str | None = None,
    ) -> GenerationResult:
        """Generate exact token IDs and optional aligned logprobs without re-rendering."""
        payload: dict[str, Any] = {
            "model": self.model,
            "token_ids": token_ids,
            "sampling_params": {
                "max_tokens": None,
                **(sampling_params or {}),
                "n": 1,
                "logprobs": 0 if return_logprobs else None,
            },
        }
        if max_tokens is not None:
            payload["sampling_params"]["max_tokens"] = max_tokens
        if images:
            payload["content_parts"] = [
                {"type": "image_url", "url": image} for image in images
            ]

        return await self._generate(payload, return_logprobs=return_logprobs, session_id=session_id)

    async def generate(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] = (),
        tool_choice: str | None = None,
        previous_response_id: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[Action, int | None]:
        """Render full chat history on vLLM so image features match expanded prompt tokens."""
        if previous_response_id is not None:
            raise ValueError("vLLM generation requires message history")

        # Prepare messages without changing the rollout history.
        chat: list[dict[str, Any]] = []
        for source in messages:
            message = source.copy()
            if "content" in message:
                message["content"] = _to_chat_content(message["content"])

            # Keep invalid numbers in rejected calls as part of the JSON string.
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
                                allow_nan=True,
                            ),
                        },
                    }
                    for call in calls
                ]
            if "reasoning_content" in message:
                message["reasoning"] = message.pop("reasoning_content")
            chat.append(message)

        # Render messages on the server to expand image tokens.
        request: dict[str, Any] = {
            "model": self.model,
            "messages": chat,
            "tools": list(tools) or None,
            "parallel_tool_calls": False,
            "chat_template_kwargs": dict(self.protocol.template_kwargs),
        }
        if tool_choice is not None:
            request["tool_choice"] = tool_choice
        if max_tokens is not None:
            request["max_completion_tokens"] = max_tokens
        response = await self.client.post(
            "/v1/chat/completions/render",
            json=request,
        )
        response.raise_for_status()
        rendered = response.json()
        image_count = sum(
            part["type"] == "image_url"
            for message in chat if isinstance(message.get("content"), list)
            for part in message["content"]
        )
        features = rendered.get("features") or {}
        if len(features.get("mm_placeholders", {}).get("image", [])) != image_count:
            raise ValueError("vLLM render returned a different number of image placeholders")
        result = await self._generate(rendered)
        return self.protocol.parse_action(result.text), result.context_tokens

    async def _generate(
        self, payload: dict[str, Any], *, return_logprobs: bool = False, session_id: str | None = None,
    ) -> GenerationResult:
        response = await self.client.post(
            "/inference/v1/generate",
            json=payload,
            headers={"X-Session-ID": session_id} if session_id else None,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]

        detokenized = await self.client.post(
            "/detokenize",
            json={"model": self.model, "tokens": choice["token_ids"]},
        )
        detokenized.raise_for_status()

        return GenerationResult(
            text=detokenized.json()["prompt"],
            token_ids=choice["token_ids"],
            token_logprobs=(
                [item["logprob"] for item in choice["logprobs"]["content"]]
                if return_logprobs
                else None
            ),
            finish_reason=choice["finish_reason"],
            context_tokens=len(payload["token_ids"]) + len(choice["token_ids"]),
        )

    async def tokenize(
        self,
        prompt: str,
        *,
        add_special_tokens: bool = True,
    ) -> list[int]:
        response = await self.client.post(
            "/tokenize",
            json={
                "model": self.model,
                "prompt": prompt,
                "add_special_tokens": add_special_tokens,
            },
        )
        response.raise_for_status()
        return response.json()["tokens"]

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""

        await self.client.aclose()

    async def __aenter__(self) -> VLLMBackend:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()
