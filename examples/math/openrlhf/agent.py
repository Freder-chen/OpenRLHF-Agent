"""OpenRLHF adapter for the Qwen3 math environment."""

import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from openrlhf.utils.agent import AgentExecutorBase, AgentInstanceBase
from openrlhf.utils.logging_utils import init_logger

from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.agentkit.environments import SingleTurnEnvironment
from openrlhf_agent.agentkit.rewards import MathMatchingReward, RewardPipeline
from openrlhf_agent.model import Qwen3Protocol

# OpenRLHF imports this file by path, so make the repo root importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.math.common import TRAIN_SYSTEM_PROMPT

logger = init_logger(__name__)


class AgentInstance(AgentInstanceBase):
    """One isolated math rollout."""

    def __init__(self):
        self.protocol = Qwen3Protocol(enable_thinking=True)
        self.session = AgentSession(
            environment=SingleTurnEnvironment(system_prompt=TRAIN_SYSTEM_PROMPT),
            reward_pipeline=RewardPipeline(result_rewards=[MathMatchingReward(miss_score=0.05)]),
        )

    async def reset(self, states: dict[str, Any], **kwargs) -> dict[str, str]:
        prompt = self.protocol.render(
            messages=await self.session.reset(states["observation"]),
            tools=self.session.environment.tools_manifest(),
            add_generation_prompt=True,
        )
        return {"observation": prompt.text}

    async def step(self, states: dict[str, Any], **kwargs) -> dict[str, Any]:
        action = self.protocol.parse_action(states["action_text"])
        observation = await self.session.step(action, label=states["label"])
        reward = 0.0 if states["truncated"] else float(observation.reward or 0.0)
        return {
            "rewards": torch.tensor(reward),
            "scores": torch.tensor(reward),
            "extra_logs": {"turn_count": torch.tensor(observation.step_index)},
        }


class AgentExecutor(AgentExecutorBase):
    """Run one text-only math rollout and keep the sampled tokens."""

    async def execute(self, prompt, label, sampling_params, max_length: int, hf_tokenizer, llm_engine, images=None):
        agent_instance = AgentInstance()
        observation_text = (await agent_instance.reset({"observation": prompt}))["observation"]
        observation_tokens = hf_tokenizer(
            text=observation_text, add_special_tokens=False, return_tensors="pt"
        )["input_ids"][0].tolist()

        min_generation_tokens = sampling_params.max_tokens or 1
        max_initial_length = max_length - min_generation_tokens
        if len(observation_tokens) > max_initial_length:
            logger.warning(
                f"Initial observation length ({len(observation_tokens)}) exceeds max_initial_length "
                f"({max_initial_length}); truncating it to fit within max_length ({max_length})"
            )
            observation_tokens = observation_tokens[-max_initial_length:]

        rollout_log_probs = [0.0] * len(observation_tokens) if sampling_params.logprobs is not None else None
        result = {
            "prompt": prompt,
            "label": label,
            "images": images,
            "mm_train_inputs": None,
            "reward": 0.0,
            "scores": 0.0,
            "observation_tokens": observation_tokens,
            "action_ranges": [],
            "rollout_log_probs": rollout_log_probs,
            "extra_logs": {},
            "truncated": True,
        }

        # Work on a copy so the caller's sampling params keep their limits.
        generation_params = deepcopy(sampling_params)
        generation_params.max_tokens = max_length - len(observation_tokens)
        if generation_params.max_tokens <= 0:
            return result

        # SingleTurnEnvironment ends after one reply, so one generation finishes the episode.
        request_output = await llm_engine.generate(observation_tokens, generation_params, multi_modal_data=None)
        generation = request_output.outputs[0]
        truncated = generation.finish_reason == "length"
        step_result = await agent_instance.step(
            {"action_text": generation.text, "label": label, "truncated": truncated}
        )

        action_start = len(observation_tokens)
        if rollout_log_probs is not None:
            for index, logprobs in enumerate(generation.logprobs):
                rollout_log_probs.append(logprobs[generation.token_ids[index]].logprob)
        result.update(
            reward=step_result["rewards"].item(),
            scores=step_result["scores"],
            observation_tokens=observation_tokens + list(generation.token_ids),
            action_ranges=[(action_start, action_start + len(generation.token_ids))],
            extra_logs=step_result["extra_logs"],
            truncated=truncated,
        )
        return result
