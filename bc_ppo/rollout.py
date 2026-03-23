"""
Rollout collector for PPO v1.
Stores (obs, action, logprob, value, reward, done, next_obs) per step.
Env provides next_obs, reward, done, info; collector adds action, logprob, value
using the policy with masked action-type (click / scroll / stop only).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REWARD_BREAKDOWN_KEYS = ("success_bonus", "progress_1", "progress_2", "invalid_penalty", "offsite_penalty")

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from action_predictor import PolicyConfig, TextConditionedGUIPolicy, sample_action_ppo_v1


def _to_device(x: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in x.items()}


def _to_cpu(x: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Detach and move to CPU for storage or for env.step()."""
    return {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in x.items()}


class RolloutBuffer:
    """
    Stores one or more episodes of (obs, action, logprob, value, reward, done, next_obs).
    Each entry is a dict; lists are aligned by step index.
    """

    def __init__(self):
        self.obs: List[Dict[str, torch.Tensor]] = []
        self.actions: List[Dict[str, torch.Tensor]] = []
        self.logprobs: List[torch.Tensor] = []
        self.values: List[torch.Tensor] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.next_obs: List[Optional[Dict[str, torch.Tensor]]] = []

    def append(
        self,
        obs: Dict[str, torch.Tensor],
        action: Dict[str, torch.Tensor],
        logprob: torch.Tensor,
        value: torch.Tensor,
        reward: float,
        done: bool,
        next_obs: Optional[Dict[str, torch.Tensor]],
    ) -> None:
        # Store detached CPU tensors to avoid holding GPU memory
        self.obs.append(_to_cpu(obs))
        self.actions.append(_to_cpu(action))
        self.logprobs.append(logprob.detach().cpu())
        self.values.append(value.detach().cpu())
        self.rewards.append(reward)
        self.dones.append(done)
        self.next_obs.append(_to_cpu(next_obs) if next_obs is not None else None)

    def clear(self) -> None:
        self.obs.clear()
        self.actions.clear()
        self.logprobs.clear()
        self.values.clear()
        self.rewards.clear()
        self.dones.clear()
        self.next_obs.clear()

    def __len__(self) -> int:
        return len(self.rewards)


class RolloutCollector:
    """
    Collects rollouts from BrowserEnv using a policy with PPO v1 action masking.
    One episode: reset(task_id), then step until done, appending to buffer.
    """

    def __init__(
        self,
        env: Any,
        policy: TextConditionedGUIPolicy,
        device: torch.device,
        *,
        std_click: float = 0.2,
        std_scroll: float = 1.0,
    ):
        self.env = env
        self.policy = policy
        self.device = device
        self.std_click = std_click
        self.std_scroll = std_scroll
        self.buffer = RolloutBuffer()

    def collect_episode(
        self,
        task_id: str,
        variant_id: int = 0,
    ) -> Tuple[int, Optional[str], float, Dict[str, int]]:
        """
        Run one episode: reset, then step until done. Append each transition
        (obs, action, logprob, value, reward, done, next_obs) to self.buffer.
        Does not clear the buffer; call buffer.clear() before the first episode
        of a new PPO batch, or use collect_n_episodes(n, ...).
        Returns (num_steps, success_reason, episode_reward, episode_reward_breakdown).
        """
        obs, info = self.env.reset(task_id, variant_id)
        obs = _to_device(obs, self.device)
        steps = 0
        success_reason = None
        episode_reward = 0.0
        episode_breakdown: Dict[str, int] = {k: 0 for k in REWARD_BREAKDOWN_KEYS}

        while True:
            self.policy.eval()
            with torch.no_grad():
                outputs = self.policy(
                    input_ids=obs["input_ids"],
                    attention_mask=obs["attention_mask"],
                    image=obs["image"],
                    dom_features=obs["dom_features"],
                )
                action, logprob = sample_action_ppo_v1(
                    outputs,
                    std_click=self.std_click,
                    std_scroll=self.std_scroll,
                )
                value = outputs["value"]  # [1]
            # Pass CPU action to env (Playwright / step expect CPU values)
            action_for_env = _to_cpu(action)
            next_obs, reward, done, info = self.env.step(action_for_env)
            success_reason = info.get("success_reason")
            episode_reward += reward
            for k in REWARD_BREAKDOWN_KEYS:
                episode_breakdown[k] += info.get("reward_breakdown", {}).get(k, 0)
            next_obs_device = _to_device(next_obs, self.device) if next_obs else None

            lp = logprob.squeeze(0) if logprob.dim() > 0 else logprob
            val = value.squeeze(0) if value.dim() > 0 else value
            self.buffer.append(
                obs=obs,
                action=action,
                logprob=lp,
                value=val,
                reward=reward,
                done=done,
                next_obs=next_obs_device,
            )
            steps += 1
            if done:
                break
            obs = next_obs_device

        return steps, success_reason, episode_reward, episode_breakdown

    def collect_n_episodes(
        self,
        n: int,
        task_id: str,
        variant_id: int = 0,
    ) -> Tuple[int, List[Optional[str]], List[float], List[Dict[str, int]]]:
        """
        Clear buffer, then collect n full episodes, appending all to self.buffer.
        Returns (total_steps, reasons, episode_rewards, episode_reward_breakdowns).
        """
        self.buffer.clear()
        total_steps = 0
        reasons: List[Optional[str]] = []
        episode_rewards: List[float] = []
        episode_breakdowns: List[Dict[str, int]] = []
        for _ in range(n):
            steps, reason, ep_rew, ep_breakdown = self.collect_episode(task_id, variant_id)
            total_steps += steps
            reasons.append(reason)
            episode_rewards.append(ep_rew)
            episode_breakdowns.append(ep_breakdown)
        return total_steps, reasons, episode_rewards, episode_breakdowns
