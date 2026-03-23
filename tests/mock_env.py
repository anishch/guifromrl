"""
Fake environment for testing PPO plumbing. Not part of project logic.
Implements the same API as BrowserEnv: reset(task_id, variant_id=0), step(action).
Returns hardcoded observations and a scripted reward/done sequence (no Playwright).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch


class MockEnv:
    """
    Deterministic fake env for PPO tests.
    Each episode: step 0 -> reward 0.0, done False; step 1 -> 1.0, False; step 2 -> 10.0, done True, success_reason "success".
    """

    def __init__(self) -> None:
        self.t = 0

    def _obs(self) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": torch.ones(1, 8, dtype=torch.long),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
            "image": torch.zeros(1, 3, 224, 224),
            "dom_features": torch.zeros(1, 128),
        }

    def reset(self, task_id: str, variant_id: int = 0) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        self.t = 0
        return self._obs(), {"success_reason": None}

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], float, bool, Dict[str, Any]]:
        rewards = [0.0, 1.0, 10.0]
        dones = [False, False, True]
        reasons: Tuple[Any, ...] = (None, None, "success")
        r = rewards[self.t]
        d = dones[self.t]
        info = {"success_reason": reasons[self.t]}
        self.t += 1
        return self._obs(), r, d, info

    def close(self) -> None:
        pass
