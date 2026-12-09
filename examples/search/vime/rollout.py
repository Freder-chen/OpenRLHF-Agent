"""Fully asynchronous VIME rollout for search training."""

from __future__ import annotations

import json
import os
from typing import Any

from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.agentkit.environments import FunctionCallEnvironment
from openrlhf_agent.agentkit.rewards.result_rewards import SearchMatchingReward
from openrlhf_agent.agentkit.rewards.result_rewards.hub.utils.search import extract_final_answer
from openrlhf_agent.agentkit.tools import Tool, WikiSearchTool
from openrlhf_agent.model import CompletionProtocol
from openrlhf_agent.utils.types import Observation
from vime.rollout.vllm_rollout import GenerateState, _build_inference_sampling_params
from vime.utils.http_utils import post
from vime.utils.types import Sample


COMPLETED_TURNS_KEY = "completed_turns"
DISCOUNT_EVENTS_KEY = "discount_events"

STANDARD_SYSTEM_PROMPT = """
You are a helpful assistant operating in TRAINING mode.

Rules:
1. Complete the user's question within {max_steps} turns.
2. Use `wiki_search` to look up external facts or verify uncertain claims.
3. Before finalizing, verify both the answer and the exact final-line format.

## Output Rules
- First provide a clear markdown explanation of the solution.
- Then end exactly with:
  `Answer: <final_answer>`
- The answer line must contain only the final answer in canonical form.
- Do not add any text after the final answer line.
""".strip()

PRIVILEGE_AWARE_SYSTEM_PROMPT = """
You are a helpful assistant operating in TRAINING mode.

Rules:
1. Complete the user's question within {max_steps} turns.
2. Use `wiki_search` to look up external facts or verify uncertain claims.
3. Use `privileged_verify` to check a candidate response. Each call discounts the return for earlier decisions, so use it only when necessary.
4. Before finalizing, verify both the answer and the exact final-line format.

## Output Rules
- First provide a clear markdown explanation of the solution.
- Then end exactly with:
  `Answer: <final_answer>`
- The answer line must contain only the final answer in canonical form.
- Do not add any text after the final answer line.
""".strip()

SEARCH_REWARD = SearchMatchingReward(correct_score=1.0, format_score=0.1, miss_score=0.05)


class SearchPrivilegedVerifierTool(Tool):
    name = "privileged_verify"
    description = (
        "TRAINING-ONLY: Submit a complete candidate response to learn whether it is correct, "
        "has an incorrect final answer, or violates the required answer format. Each call "
        "discounts the return for earlier decisions, so use it only when necessary."
    )
    parameters = {
        "type": "object",
        "properties": {
            "candidate_response": {
                "type": "string",
                "description": "Complete candidate response, including the final answer line.",
            }
        },
        "required": ["candidate_response"],
    }

    def __init__(self, *, label: Any, reward: SearchMatchingReward) -> None:
        self.label = label
        self.reward = reward

    async def call(self, arguments: dict[str, Any]) -> str:
        candidate = arguments.get("candidate_response")
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError("candidate_response must be a non-empty string")

        if extract_final_answer(candidate) is None:
            return "The response does not follow the required answer format."
        if self.reward.score_response(candidate, self.label) == self.reward.correct_score:
            return "The response is correct and follows the required format."
        return "The response follows the required format, but the final answer is incorrect."


class SearchRollout:
    def __init__(
        self,
        args: Any,
        sample: Sample,
        sampling_params: dict[str, Any],
        protocol: CompletionProtocol,
    ) -> None:
        self.args = args
        self.sample = sample
        self.sampling_params = dict(sampling_params)
        self.state = GenerateState(args)
        self.protocol = protocol
        self.base_url = f"http://{args.vllm_router_ip}:{args.vllm_router_port}"
        self.headers = {"x-session-id": sample.session_id} if sample.session_id else {}
        self.use_privilege_discount = bool(os.environ.get("PRIVILEGE_RETURN_DISCOUNT"))
        max_steps = int(os.environ["MAX_STEPS"])

        tools = [WikiSearchTool(base_url=os.environ["RETRIEVER_URL"])]
        if self.use_privilege_discount:
            tools.append(SearchPrivilegedVerifierTool(label=sample.label, reward=SEARCH_REWARD))

        self.session = AgentSession(
            environment=FunctionCallEnvironment(
                system_prompt=(
                    PRIVILEGE_AWARE_SYSTEM_PROMPT if self.use_privilege_discount else STANDARD_SYSTEM_PROMPT
                ).format(max_steps=max_steps),
                tools=tools,
                max_steps=max_steps,
            )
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
        messages = self.session.history.messages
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

    async def render_observation(
        self,
        observation: Observation,
        prefix_tokens: list[int],
    ) -> tuple[dict[str, Any], list[int]]:
        rendered = self.protocol.render_feedback(
            messages=self.session.history.messages,
            environment_messages=[
                message.model_dump(exclude_none=True)
                for message in observation.environment_messages
            ],
            tools=self.session.environment.tools_manifest(),
        )
        suffix = self.state.tokenizer.encode(rendered.text, add_special_tokens=False)
        body = await self.render_prompt()
        body["token_ids"] = prefix_tokens + suffix
        return body, suffix

    async def run(self) -> Sample:
        await self.session.reset(self.sample.prompt)
        render_body = await self.render_prompt()
        prompt_ids = render_body["token_ids"]

        # Restore tool state when VIME resumes an interrupted rollout.
        if self.sample.status == Sample.Status.ABORTED:
            if self.sample.tokens[: len(prompt_ids)] != prompt_ids:
                raise RuntimeError("Reset search prompt does not match the saved token prefix")

            cursor = len(prompt_ids)
            for index, saved_turn in enumerate(self.sample.metadata[COMPLETED_TURNS_KEY]):
                cursor += len(saved_turn["token_ids"])
                observation, _ = await self.session.step(self.protocol.parse_action(saved_turn["text"]))
                if observation.done:
                    raise RuntimeError("Replayed search episode ended before the saved rollout prefix")
                render_body, suffix = await self.render_observation(observation, self.sample.tokens[:cursor])
                if self.sample.tokens[cursor : cursor + len(suffix)] != suffix:
                    raise RuntimeError(f"Replayed search observation {index} does not match saved tokens")
                cursor += len(suffix)

            turn_start = cursor
            self.sample.status = Sample.Status.PENDING
        else:
            self.sample.tokens = prompt_ids
            turn_start = len(prompt_ids)

        # Generate one assistant turn, run its tool calls, and append the result.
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

            token_ids = choice["token_ids"]
            metadata = None
            if sampling_mask := choice.get("sampling_mask"):
                offsets = [0]
                for row in sampling_mask:
                    offsets.append(offsets[-1] + len(row))
                metadata = {
                    "top_p_token_ids": [token for row in sampling_mask for token in row],
                    "top_p_token_offsets": offsets,
                }

            self.sample.append_response_tokens(
                self.args,
                tokens=token_ids,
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
            observation, _ = await self.session.step(action)
            self.sample.metadata[COMPLETED_TURNS_KEY].append({"text": text, "token_ids": turn_tokens})

            if self.use_privilege_discount:
                discount_event_count = int(action.error is not None) + sum(
                    call.name == "privileged_verify" for call in action.tool_calls or []
                )
                if discount_event_count:
                    self.sample.metadata[DISCOUNT_EVENTS_KEY].append(
                        {"position": self.sample.response_length - 1, "count": discount_event_count}
                    )

            if observation.done:
                self.sample.status = Sample.Status.COMPLETED
                break

            render_body, suffix = await self.render_observation(observation, self.sample.tokens)
            if len(suffix) >= self.remaining_tokens:
                self.sample.status = Sample.Status.TRUNCATED
                break
            self.sample.append_response_tokens(tokens=suffix, trainable=False)
            turn_start = len(self.sample.tokens)

        if self.sample.status != Sample.Status.ABORTED:
            padding_length = (-len(self.sample.tokens)) % (2 * self.args.context_parallel_size)
            if padding_length:
                self.sample.append_response_tokens(
                    tokens=[self.state.tokenizer.pad_token_id] * padding_length,
                    trainable=False,
                )

        prompt_length = len(self.sample.tokens) - self.sample.response_length
        self.sample.response = self.state.tokenizer.decode(
            self.sample.tokens[prompt_length:], skip_special_tokens=False
        )
        if self.sample.status == Sample.Status.ABORTED:
            return self.sample
        self.sample.prompt = self.state.tokenizer.decode(
            self.sample.tokens[:prompt_length], skip_special_tokens=False
        )

        if self.use_privilege_discount:
            event_mask = [0.0] * self.sample.response_length
            for event in self.sample.metadata[DISCOUNT_EVENTS_KEY]:
                event_mask[event["position"]] += event["count"]
            self.sample.teacher_log_probs = event_mask

        return self.sample


async def reward_func(args: Any, sample: Sample, **kwargs: Any) -> float:
    del args, kwargs
    if sample.status == Sample.Status.TRUNCATED:
        return 0.0
    return SEARCH_REWARD.score_response(sample.response or "", sample.label)
