"""
Generalized Advantage Estimation (GAE) for PPO.
Computes advantages and returns from rewards, values, dones.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
    last_value: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute GAE advantages and returns.

    Args:
        rewards: [T]
        values: [T]  V(s_t)
        dones: [T] boolean (True = episode ended)
        gamma: discount
        lam: GAE lambda
        last_value: optional V(s_T) for bootstrap when trajectory is truncated (not done at T).
                   If None, use 0 for the last step when not done.

    Returns:
        advantages: [T]
        returns: [T]  (advantages + values)
    """
    T = rewards.size(0)
    device = rewards.device
    rewards = rewards.float()
    values = values.float()
    dones = dones.float()

    advantages = torch.zeros(T, device=device, dtype=torch.float32)
    lastgaelam = 0.0

    for t in reversed(range(T)):
        if t == T - 1:
            nextnonterminal = 1.0 - dones[t]
            nextvalue = (last_value.to(device) if last_value is not None else torch.tensor(0.0, device=device))
        else:
            nextnonterminal = 1.0 - dones[t]
            nextvalue = values[t + 1]
        delta = rewards[t] + gamma * nextvalue * nextnonterminal - values[t]
        advantages[t] = lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam

    returns = advantages + values
    return advantages, returns
