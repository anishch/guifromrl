#!/usr/bin/env python3
"""
PPO for DOM-based trajectories.

Takes a trajectory of DOM states/actions (similar to events.jsonl in
behavior_cloning/current_work) and assigns a reward at each step:

  r_t = w_success * r_success(s_t) + w_step * r_step_cost + w_forward * r_forward(s_t, a_t)

- r_success(s_t): terminal success reward when task goal is satisfied (only at end or when done).
- r_step_cost: penalty for each step to mitigate inefficiency (e.g. constant negative).
- r_forward(s_t, a_t): forward reward from an LLM critic (e.g. how much the action advances the task).

Hyperparameters w_success, w_step, w_forward control the weights. Assumes a policy like
action_predictor.py has been finetuned on behavior cloning trajectories; this module
uses that policy for PPO (actor-critic) with the above reward.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from action_predictor import PolicyConfig, TextConditionedGUIPolicy


# ---------------------------------------------------------------------------
# Reward hyperparameters
# ---------------------------------------------------------------------------
@dataclass
class RewardWeights:
    w_success: float = 1.0
    w_step_cost: float = -0.01
    w_forward: float = 0.1


# ---------------------------------------------------------------------------
# Reward components (stubs; replace with real logic / LLM critic)
# ---------------------------------------------------------------------------

def r_success(st: Dict[str, Any], task: Optional[str] = None) -> float:
    """
    Terminal success reward: 1.0 if task goal is satisfied at state st, else 0.
    Replace with real success detector (e.g. URL check, content check).
    """
    if task is None:
        return 0.0
    # Placeholder: could check st.get("url"), st.get("title"), state elements
    return 0.0


def r_step_cost() -> float:
    """Per-step penalty to encourage efficiency."""
    return -1.0  # constant small penalty per step


def r_forward(st: Dict[str, Any], at: Dict[str, Any], task: Optional[str] = None) -> float:
    """
    Forward reward from LLM critic: how much does action at from state st
    advance the task? Replace with actual LLM call or learned critic.
    """
    # Placeholder: return 0; in practice call LLM with (task, state_summary, action) -> score
    return 0.0


def compute_trajectory_rewards(
    states: List[Dict],
    actions: List[Dict],
    task: Optional[str],
    weights: RewardWeights,
    done_at_end: bool = True,
) -> List[float]:
    """
    Compute r_t for each step t.
    states[i] = s_t, actions[i] = a_t. len(actions) == len(states) - 1 typically
    (state after last action is states[-1]).
    """
    T = len(actions)
    rewards = []
    for t in range(T):
        st = states[min(t, len(states) - 1)]
        at = actions[t]
        r_s = r_success(st, task) if (done_at_end and t == T - 1) else 0.0
        r_step = r_step_cost()
        r_fwd = r_forward(st, at, task)
        r_t = weights.w_success * r_s + weights.w_step_cost * r_step + weights.w_forward * r_fwd
        rewards.append(r_t)
    return rewards


# ---------------------------------------------------------------------------
# Load trajectory from events.jsonl
# ---------------------------------------------------------------------------

def load_trajectory(events_path: Path) -> Tuple[Optional[str], List[Dict], List[Dict]]:
    """
    Returns (task, states, actions).
    states[i] is state before actions[i]; states have keys like url, title, elements.
    """
    events = []
    with events_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))

    task = None
    states_by_id: Dict[int, Dict] = {}
    ordered_states: List[Dict] = []
    actions: List[Dict] = []

    for evt in events:
        t = evt.get("type")
        if t == "session_start" and "task" in evt:
            task = evt["task"]
        if t == "state":
            sid = evt.get("state_id")
            if sid is not None:
                states_by_id[sid] = evt.get("state", {})
        if t == "transition":
            sb = evt.get("state_before_id")
            sa = evt.get("state_after_id")
            action = evt.get("action")
            if sb is not None and sa is not None and action is not None:
                s_before = states_by_id.get(sb)
                s_after = states_by_id.get(sa)
                if s_before is not None:
                    ordered_states.append(s_before)
                    actions.append(action)
    if actions and states_by_id:
        last_sa = events[-1].get("state_after_id") if events[-1].get("type") == "transition" else None
        if last_sa is not None and last_sa in states_by_id:
            ordered_states.append(states_by_id[last_sa])
    return task, ordered_states, actions


# ---------------------------------------------------------------------------
# PPO rollout / update (simplified: use rewards with policy from action_predictor)
# ---------------------------------------------------------------------------

def compute_returns(rewards: List[float], gamma: float = 0.99) -> List[float]:
    R = 0.0
    returns = []
    for r in reversed(rewards):
        R = r + gamma * R
        returns.append(R)
    return list(reversed(returns))


def ppo_loss(
    logits: torch.Tensor,
    actions: torch.Tensor,
    returns: torch.Tensor,
    values: torch.Tensor,
    old_log_probs: torch.Tensor,
    clip_eps: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    PPO clipped objective. logits/actions/returns/values/old_log_probs are 1D or 2D as needed.
    """
    dist = torch.distributions.Categorical(logits=logits)
    log_probs = dist.log_prob(actions)
    entropy = dist.entropy().mean()
    ratio = torch.exp(log_probs - old_log_probs)
    adv = returns - values.detach()
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = F.mse_loss(values, returns)
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
    return loss, {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, default=Path("behavior_cloning/current_work/events.jsonl"), help="events.jsonl trajectory")
    parser.add_argument("--w-success", type=float, default=1.0, help="Weight for terminal success reward")
    parser.add_argument("--w-step-cost", type=float, default=-0.01, help="Weight for step cost (negative = penalty)")
    parser.add_argument("--w-forward", type=float, default=0.1, help="Weight for LLM forward reward")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Load BC-finetuned policy checkpoint")
    parser.add_argument("--output", type=Path, default=None, help="Save PPO-updated checkpoint")
    args = parser.parse_args()

    task, states, actions = load_trajectory(args.events)
    if not actions:
        print("No actions in trajectory. Exiting.")
        return

    weights = RewardWeights(
        w_success=args.w_success,
        w_step_cost=args.w_step_cost,
        w_forward=args.w_forward,
    )
    rewards = compute_trajectory_rewards(states, actions, task, weights)
    returns = compute_returns(rewards)
    print(f"Task: {task!r}, Steps: {len(actions)}, Mean reward: {sum(rewards)/len(rewards):.4f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PolicyConfig(use_dom=True)
    model = TextConditionedGUIPolicy(config).to(device)
    if args.checkpoint and args.checkpoint.exists():
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        print(f"Loaded checkpoint {args.checkpoint}")

    # Optional: one PPO update using action_type logits and value from model
    # (would need to run forward on trajectory states; here we just illustrate reward computation)
    if args.output:
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": config,
            "reward_weights": weights,
        }, args.output)
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
