"""Returns discounted for agent errors and privileged information."""

from __future__ import annotations

import os
from typing import Any

import torch


def calculate_privilege_returns(
    *,
    reward: float,
    loss_mask: torch.Tensor,
    event_counts: torch.Tensor,
    return_discount: float,
) -> torch.Tensor:
    """Discount the terminal reward for each remaining error or privilege event."""
    if not 0 <= return_discount <= 1:
        raise ValueError(f"Privilege return discount must be in [0, 1], got {return_discount}")

    returns = torch.zeros_like(loss_mask, dtype=torch.float32)
    trainable_positions = loss_mask.nonzero(as_tuple=True)[0]
    if trainable_positions.numel() == 0:
        raise ValueError("Privilege-aware sample has no trainable response tokens")

    terminal_position = int(trainable_positions[-1])
    event_counts = torch.as_tensor(event_counts, dtype=torch.float32, device=returns.device)
    if event_counts.shape != returns.shape:
        raise ValueError("Privilege event mask length does not match the response length")

    crossed_events = event_counts[: terminal_position + 1].flip(0).cumsum(0).flip(0)
    returns[: terminal_position + 1] = reward * return_discount**crossed_events
    return returns


@torch.no_grad()
def compute_privilege_advantages(args: Any, rollout_data: dict[str, Any]) -> None:
    """Populate token-level returns and advantages using error and privilege events."""
    from vime.backends.megatron_utils.cp_utils import all_gather_with_cp, slice_log_prob_with_cp

    if getattr(args, "use_opd", False):
        raise ValueError("Privilege-aware returns cannot be combined with OPD")

    rewards = rollout_data["rewards"]
    event_masks = rollout_data.pop("teacher_log_probs", None)
    if event_masks is None or len(event_masks) != len(rewards):
        raise ValueError("Privilege event masks do not match the reward batch")

    return_discount = float(os.environ["PRIVILEGE_RETURN_DISCOUNT"])
    returns = []
    discount_event_counts = []
    for reward, loss_mask, response_length, total_length, kl, event_counts in zip(
        rewards,
        rollout_data["loss_masks"],
        rollout_data["response_lengths"],
        rollout_data["total_lengths"],
        rollout_data["kl"],
        event_masks,
        strict=True,
    ):
        event_counts = all_gather_with_cp(
            torch.as_tensor(event_counts, dtype=torch.float32, device=kl.device),
            total_length,
            response_length,
        )
        sample_returns = calculate_privilege_returns(
            reward=reward,
            loss_mask=torch.as_tensor(loss_mask, device=kl.device),
            event_counts=event_counts,
            return_discount=return_discount,
        )
        if len(sample_returns) != response_length:
            raise ValueError(f"Privilege return length {len(sample_returns)} does not match response length {response_length}")
        returns.append(slice_log_prob_with_cp(sample_returns, total_length, response_length))
        discount_event_counts.append(int(event_counts.sum()))

    rollout_data["returns"] = returns
    rollout_data["advantages"] = [sample_returns.clone() for sample_returns in returns]
    rollout_data["discount_event_counts"] = discount_event_counts
