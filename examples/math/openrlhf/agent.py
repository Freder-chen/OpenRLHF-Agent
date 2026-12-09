"""OpenRLHF adapter for the Qwen3 math environment."""

from copy import deepcopy
from typing import Any

import torch
from openrlhf.utils.agent import AgentExecutorBase, AgentInstanceBase
from openrlhf.utils.logging_utils import init_logger

from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.agentkit.environments import SingleTurnEnvironment
from openrlhf_agent.agentkit.rewards import RewardPipeline
from openrlhf_agent.agentkit.rewards.result_rewards import MathMatchingReward
from openrlhf_agent.model import Qwen3Protocol


logger = init_logger(__name__)

TRAIN_SYSTEM_PROMPT = """
You are a helpful assistant operating in TRAINING mode.

Rules:
1. Before finishing, verify both the answer and the exact boxed-answer format.

## Output Rules
- First provide a clear markdown explanation of the solution.
- Then end exactly with:
  `Answer: \\boxed{<final_answer>}`
- The boxed expression must contain only the final answer in canonical form.
- Do not add any text after the boxed answer.
""".strip()


class AgentInstance(AgentInstanceBase):
    """One isolated math rollout."""

    def __init__(self, *args, **kwargs):
        self.protocol = Qwen3Protocol(enable_thinking=True)
        self.session = AgentSession(
            environment=SingleTurnEnvironment(system_prompt=TRAIN_SYSTEM_PROMPT),
            reward_pipeline=RewardPipeline(
                result_rewards=[MathMatchingReward(correct_score=1.0, format_score=0.1, miss_score=0.05)]
            ),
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
        observation, reward = await self.session.step(action, label=states["label"])
        reward = 0.0 if states["truncated"] else float(reward or 0.0)

        return {
            "rewards": torch.tensor(reward),
            "scores": torch.tensor(reward),
            "environment_feedback": "",
            "done": observation.done,
            "extra_logs": {
                "turn_count": torch.tensor(observation.step_index),
            },
        }


class AgentExecutor(AgentExecutorBase):
    """Run one isolated agent instance and preserve generation metadata."""

    async def execute(self, prompt, label, sampling_params, max_length: int, hf_tokenizer, llm_engine, images=None):
        agent_instance = AgentInstance()
        reset_result = await agent_instance.reset({"observation": prompt, "label": label, "images": images})
        observation_text = reset_result["observation"]
        images = reset_result.get("images", images)

        pil_images = []
        mm_train_inputs = None
        if images and hasattr(hf_tokenizer, "image_processor"):
            from openrlhf.utils.vlm_utils import process_prompt_with_images

            current_obs_tokens, mm_train_inputs, pil_images = process_prompt_with_images(hf_tokenizer, observation_text, images)
        else:
            current_obs_tokens = hf_tokenizer(text=observation_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()

        min_generation_tokens = getattr(sampling_params, "max_tokens", None) or 1
        max_initial_length = max_length - min_generation_tokens
        if len(current_obs_tokens) > max_initial_length:
            if pil_images:
                raise ValueError(f"VLM prompt length ({len(current_obs_tokens)}) exceeds max_initial_length ({max_initial_length}); increase max_length or decrease max_tokens")
            logger.warning(f"Initial observation length ({len(current_obs_tokens)}) exceeds max_initial_length ({max_initial_length}); truncating it to fit within max_length ({max_length})")
            current_obs_tokens = current_obs_tokens[-max_initial_length:]
            observation_text = hf_tokenizer.decode(current_obs_tokens, skip_special_tokens=False)

        action_ranges = []
        total_reward = 0.0
        final_scores = 0.0
        extra_logs = {}
        truncated = False
        rollout_log_probs = [0.0] * len(current_obs_tokens) if sampling_params.logprobs is not None else None

        while True:
            sampling_params.max_tokens = max_length - len(current_obs_tokens)
            if sampling_params.max_tokens <= 0:
                truncated = True
                total_reward = 0.0
                final_scores = 0.0
                break

            mm_data = {"image": pil_images} if pil_images else None
            request_output = await llm_engine.generate(current_obs_tokens, deepcopy(sampling_params), multi_modal_data=mm_data)
            generation = request_output.outputs[0]
            action_tokens = generation.token_ids
            action_text = generation.text
            truncated = generation.finish_reason == "length"

            action_start = len(current_obs_tokens)
            action_ranges.append((action_start, action_start + len(action_tokens)))
            step_result = await agent_instance.step(
                {
                    "observation_text": observation_text,
                    "action_text": action_text,
                    "label": label,
                    "sampling_params": sampling_params,
                    "truncated": truncated,
                }
            )

            total_reward += step_result["rewards"].item()
            final_scores = step_result.get("scores", total_reward)
            environment_feedback_text = step_result["environment_feedback"]
            environment_images = step_result.get("environment_images")
            extra_logs = step_result.get("extra_logs", {})

            if environment_images and hasattr(hf_tokenizer, "image_processor"):
                from openrlhf.utils.vlm_utils import accumulate_mm_inputs, process_prompt_with_images

                feedback_tokens, new_mm, new_pil = process_prompt_with_images(hf_tokenizer, environment_feedback_text, environment_images)
                total_after = len(current_obs_tokens) + len(action_tokens) + len(feedback_tokens)
                if total_after <= max_length or new_mm is None:
                    pil_images.extend(new_pil)
                    mm_train_inputs = accumulate_mm_inputs(mm_train_inputs, new_mm)
                else:
                    mm_pad_ids = {getattr(hf_tokenizer, name, None) for name in ("image_token_id", "video_token_id")} - {None}
                    feedback_tokens = [token for token in feedback_tokens if token not in mm_pad_ids]
            else:
                feedback_tokens = hf_tokenizer(text=environment_feedback_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()

            observation_text += action_text + environment_feedback_text
            current_obs_tokens += action_tokens + feedback_tokens

            if rollout_log_probs is not None:
                for index, logprobs in enumerate(generation.logprobs):
                    rollout_log_probs.append(logprobs[action_tokens[index]].logprob)
                rollout_log_probs.extend([0.0] * len(feedback_tokens))

            if step_result.get("sampling_params") is not None:
                sampling_params = step_result["sampling_params"]
            if step_result["done"]:
                break

        return {
            "prompt": prompt,
            "label": label,
            "images": images,
            "mm_train_inputs": mm_train_inputs,
            "reward": total_reward,
            "scores": final_scores,
            "observation_tokens": current_obs_tokens,
            "action_ranges": action_ranges,
            "rollout_log_probs": rollout_log_probs,
            "extra_logs": extra_logs,
            "truncated": truncated,
        }
