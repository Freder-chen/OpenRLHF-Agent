"""VIME multi-turn vision rollout for LIBERO."""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from vime.rollout.vllm_rollout import (
    GenerateState,
    _align_mm_feature_placeholders_to_tokens,
    _build_inference_sampling_params,
    _coerce_flat_int_token_ids,
    prime_encoder,
)
from vime.utils.http_utils import post
from vime.utils.processing_utils import build_processor_kwargs, process_vision_info
from vime.utils.types import Sample
from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import decode_mm_kwargs_item

from examples.robot.libero.client import (
    CONTROL_STEP_LIMITS,
    LIBERO_SYSTEM_PROMPT,
    LiberoClient,
    LiberoEnvironment,
)
from examples.robot.libero.protocol import PRIVILEGED_TOOL_NAME
from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.model import Qwen3p8Protocol
from openrlhf_agent.types import Observation

COMPLETED_TURNS_KEY = "completed_turns"
DISCOUNT_EVENTS_KEY = "discount_events"


class LiberoRollout:
    def __init__(self, args: Any, sample: Sample, sampling_params: dict[str, Any]) -> None:
        if not isinstance(sample.label, dict):
            raise TypeError("LIBERO sample label must be an episode object")

        self.args = args
        self.sample = sample
        self.sampling_params = dict(sampling_params)
        self.state = GenerateState(args)
        self.protocol = Qwen3p8Protocol(enable_thinking=True, preserve_thinking=True, reasoning_effort="medium")
        self.base_url = f"http://{args.vllm_router_ip}:{args.vllm_router_port}"
        self.headers = {"x-session-id": sample.session_id} if sample.session_id else {}
        control_step_limit = CONTROL_STEP_LIMITS[sample.label["suite"]]
        self.use_privilege_discount = bool(os.environ.get("PRIVILEGE_RETURN_DISCOUNT"))
        system_prompt = LIBERO_SYSTEM_PROMPT.format(
            max_control_steps=control_step_limit,
        )
        system_prompt += f"\n\nYou have at most {control_step_limit} action turns."
        if self.use_privilege_discount:
            system_prompt += (
                "\n\nTraining-only exception: when the target position or grasp state is unclear, "
                "you may call privileged_feedback with no arguments instead of execute_eef_target. "
                "Call exactly one tool per turn. This uses one turn but no physical control steps. "
                "Each call discounts the return for earlier decisions, so use it only when necessary."
            )

        self.session = AgentSession(
            environment=LiberoEnvironment(
                client=LiberoClient(
                    suite=sample.label["suite"],
                    task_id=sample.label["task_id"],
                    seed=(args.rollout_seed + sample.group_index) % 2**32,
                    base_url=os.environ["LIBERO_ENV_URL"],
                    privileged_feedback=self.use_privilege_discount,
                    max_control_steps=control_step_limit,
                ),
                system_prompt=system_prompt,
                max_steps=control_step_limit,
            ),
        )

        if sample.status == Sample.Status.ABORTED:
            sample.metadata.setdefault(COMPLETED_TURNS_KEY, [])
            if self.use_privilege_discount:
                sample.metadata.setdefault(DISCOUNT_EVENTS_KEY, [])
        else:
            sample.metadata[COMPLETED_TURNS_KEY] = []
            if self.use_privilege_discount:
                sample.metadata[DISCOUNT_EVENTS_KEY] = []

    @property
    def remaining_tokens(self) -> int:
        remaining = int(self.sampling_params["max_new_tokens"]) - self.sample.response_length
        if self.args.rollout_max_context_len is not None:
            remaining = min(remaining, self.args.rollout_max_context_len - len(self.sample.tokens))
        return max(0, remaining)

    async def render_prompt(self) -> dict[str, Any]:
        messages = self.session.current_rollout.messages
        for message in messages:
            if calls := message.get("tool_calls"):
                message["tool_calls"] = [
                    {
                        "id": call["call_id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
                        },
                    }
                    for call in calls
                ]

        await prime_encoder(self.args, messages)
        return await post(
            f"{self.base_url}/v1/chat/completions/render",
            {
                "model": self.args.hf_checkpoint,
                "messages": messages,
                "tools": self.session.environment.tools_manifest(),
                "chat_template_kwargs": dict(self.protocol.template_kwargs),
            },
            headers=self.headers,
        )

    async def render_observation(self, observation: Observation, prefix_tokens: list[int]) -> tuple[dict[str, Any], list[int]]:
        environment_messages = [message.model_dump(exclude_none=True) for message in observation.environment_messages]
        rendered = self.protocol.render_feedback(
            messages=self.session.current_rollout.messages,
            environment_messages=environment_messages,
            tools=self.session.environment.tools_manifest(),
        )

        for message in environment_messages:
            if not isinstance(message.get("content"), list):
                continue
            for part in message["content"]:
                if part.get("type") == "image_url":
                    part["type"] = "image"
                    part["image"] = part.pop("image_url")["url"]
        suffix = _coerce_flat_int_token_ids(
            self.state.processor(
                text=rendered.text,
                **build_processor_kwargs(process_vision_info(environment_messages, self.state.processor)),
            )["input_ids"]
        )

        body = await self.render_prompt()
        combined_tokens = prefix_tokens + suffix
        _align_mm_feature_placeholders_to_tokens(body, combined_tokens)
        body["token_ids"] = combined_tokens
        return body, suffix

    async def run(self) -> Sample:
        await self.session.reset([])
        if self.session.done:
            raise RuntimeError("LIBERO reset produced an already completed episode")
        render_body = await self.render_prompt()
        prompt_ids = render_body["token_ids"]

        # Replay saved turns so the simulator and tokens match before VIME resumes an interrupted rollout.
        if self.sample.status == Sample.Status.ABORTED:
            if self.sample.tokens[: len(prompt_ids)] != prompt_ids:
                raise RuntimeError("Reset LIBERO prompt does not match the saved token prefix")

            cursor = len(prompt_ids)
            for index, saved_turn in enumerate(self.sample.metadata[COMPLETED_TURNS_KEY]):
                cursor += len(saved_turn["token_ids"])
                observation = await self.session.step(self.protocol.parse_action(saved_turn["text"]))
                if observation.done:
                    raise RuntimeError("Replayed LIBERO episode ended before the saved partial rollout prefix")
                render_body, suffix = await self.render_observation(observation, self.sample.tokens[:cursor])
                if self.sample.tokens[cursor : cursor + len(suffix)] != suffix:
                    raise RuntimeError(f"Replayed LIBERO observation {index} does not match saved tokens")
                cursor += len(suffix)

            turn_start = cursor
            self.sample.status = Sample.Status.PENDING
        else:
            self.sample.tokens = prompt_ids
            turn_start = len(prompt_ids)

        while True:
            if self.remaining_tokens <= 0:
                self.sample.status = Sample.Status.TRUNCATED
                break

            choice = (await post(
                f"{self.base_url}/inference/v1/generate",
                {
                    **render_body,
                    "token_ids": self.sample.tokens,
                    "sampling_params": {
                        **_build_inference_sampling_params(self.sampling_params),
                        "max_tokens": self.remaining_tokens,
                    },
                },
                headers=self.headers,
            ))["choices"][0]
            finish = choice["finish_reason"]
            if finish not in {"stop", "length", "abort"}:
                raise ValueError(f"Unsupported vLLM finish reason: {finish!r}")

            metadata = None
            if sampling_mask := choice.get("sampling_mask"):
                offsets = [0]
                for row in sampling_mask:
                    offsets.append(offsets[-1] + len(row))
                metadata = {
                    "top_p_token_ids": [token for row in sampling_mask for token in row],
                    "top_p_token_offsets": offsets,
                }

            # Save the sampled tokens before applying their tool calls.
            self.sample.append_response_tokens(
                self.args,
                tokens=choice["token_ids"],
                log_probs=[item["logprob"] for item in choice["logprobs"]["content"]],
                trainable=True,
                meta_info=metadata,
                update_terminal_info=False,
            )
            if finish == "abort":
                self.sample.status = Sample.Status.ABORTED
                break
            if finish == "length":
                self.sample.status = Sample.Status.TRUNCATED
                break

            turn_tokens = self.sample.tokens[turn_start:]
            text = self.state.tokenizer.decode(turn_tokens, skip_special_tokens=False)
            action = self.protocol.parse_action(text)
            observation = await self.session.step(action)
            self.sample.metadata[COMPLETED_TURNS_KEY].append({"text": text, "token_ids": turn_tokens})
            if self.use_privilege_discount:
                event_count = int(action.error is not None) + sum(
                    call.name == PRIVILEGED_TOOL_NAME for call in action.tool_calls or []
                )
                if event_count:
                    self.sample.metadata[DISCOUNT_EVENTS_KEY].append(
                        {"position": self.sample.response_length - 1, "count": event_count}
                    )
            if observation.done:
                self.sample.status = Sample.Status.COMPLETED
                break

            # Add the environment feedback to the next model prompt.
            render_body, suffix = await self.render_observation(observation, self.sample.tokens)
            if len(suffix) >= self.remaining_tokens:
                self.sample.status = Sample.Status.TRUNCATED
                break
            self.sample.append_response_tokens(tokens=suffix, trainable=False)
            turn_start = len(self.sample.tokens)

        # Pad finished samples to the sequence length required by context parallelism.
        if self.sample.status != Sample.Status.ABORTED:
            padding_length = (-len(self.sample.tokens)) % (2 * self.args.context_parallel_size)
            if padding_length:
                self.sample.append_response_tokens(
                    tokens=[self.state.tokenizer.pad_token_id] * padding_length,
                    trainable=False,
                )

        # Keep the readable text synchronized with the exact training tokens.
        prompt_length = len(self.sample.tokens) - self.sample.response_length
        self.sample.prompt = self.state.tokenizer.decode(
            self.sample.tokens[:prompt_length], skip_special_tokens=False
        )
        self.sample.response = self.state.tokenizer.decode(
            self.sample.tokens[prompt_length:], skip_special_tokens=False
        )
        if self.sample.status == Sample.Status.ABORTED:
            return self.sample

        if self.use_privilege_discount:
            event_mask = [0.0] * self.sample.response_length
            for event in self.sample.metadata[DISCOUNT_EVENTS_KEY]:
                event_mask[event["position"]] += event["count"]
            self.sample.teacher_log_probs = event_mask

        # Attach image tensors, checking image tokens against their features.
        parts: dict[str, list[torch.Tensor]] = {}
        for encoded_image in render_body["features"]["kwargs_data"]["image"]:
            for key, value in decode_mm_kwargs_item(encoded_image).get_data().items():
                parts.setdefault(key, []).append(value.unsqueeze(0) if key == "image_grid_thw" else value)
        multimodal_inputs = {key: torch.cat(values, dim=0) for key, values in parts.items()}

        image_token_count = self.sample.tokens.count(
            self.state.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        )
        expected_image_tokens = (
            multimodal_inputs["image_grid_thw"].prod(dim=1)
            // self.state.processor.image_processor.merge_size**2
        ).sum().item()
        if image_token_count != expected_image_tokens:
            raise RuntimeError(
                f"Image token/feature mismatch: tokens={image_token_count}, features={expected_image_tokens}"
            )
        self.sample.multimodal_train_inputs = multimodal_inputs

        if self.sample.status == Sample.Status.TRUNCATED:
            self.sample.reward = 0.0
        elif self.session.environment.client.success:
            self.sample.reward = 1.0
        else:
            self.sample.reward = 0.1
        return self.sample


async def generate(args: Any, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
    rollout = LiberoRollout(args, sample, sampling_params)
    async with rollout.session.environment:
        return await rollout.run()


async def reward_func(args: Any, sample: Sample, **kwargs: Any) -> float:
    del args, kwargs
    return float(sample.reward or 0.0)
