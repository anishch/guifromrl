"""
Evaluate baselines on one task: random policy, BC only, or BC+PPO.
Reports success rate, mean episode reward, mean steps over n_episodes.
Usage:
  python -m bc_ppo.eval_baselines random --task_id 18 --n_episodes 10 --headless
  python -m bc_ppo.eval_baselines bc --checkpoint baseline/checkpoints/bc_final.pt --task_id 18 --n_episodes 10 --headless
  python -m bc_ppo.eval_baselines ppo --checkpoint bc_ppo/checkpoints/ppo_best.pt --task_id 18 --n_episodes 10 --headless
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from action_predictor import PolicyConfig, TextConditionedGUIPolicy
from bc_ppo.env import BrowserEnv
from bc_ppo.rollout import RolloutCollector

ACTION_TYPE_INDEX_TYPE = 1  # 0=click, 1=type, 2=scroll, 3=stop


class RandomPolicy(nn.Module):
    """Policy that returns uniform action-type (click/scroll/stop) and random click_xy, scroll. For baseline eval."""

    def __init__(self):
        super().__init__()

    def forward(self, input_ids, attention_mask, image, dom_features):
        B = input_ids.size(0)
        device = input_ids.device
        # Logits: TYPE (1) masked; others equal -> uniform over click, scroll, stop
        logits = torch.zeros(B, 4, device=device)
        logits[:, ACTION_TYPE_INDEX_TYPE] = -1e9
        click_xy = torch.rand(B, 2, device=device)
        scroll = torch.randn(B, 2, device=device)
        value = torch.zeros(B, 1, device=device)
        return {
            "action_type_logits": logits,
            "click_xy": click_xy,
            "scroll": scroll,
            "value": value,
        }


def main():
    p = argparse.ArgumentParser(description="Evaluate random / BC / PPO on one task")
    p.add_argument("policy", choices=["random", "bc", "ppo"], help="Policy to evaluate")
    p.add_argument("--checkpoint", type=Path, help="Path to checkpoint (required for bc and ppo)")
    p.add_argument("--task_id", type=str, default="18")
    p.add_argument("--n_episodes", type=int, default=10)
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()

    if args.policy in ("bc", "ppo") and not args.checkpoint:
        p.error("--checkpoint required for bc and ppo")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.policy == "random":
        policy = RandomPolicy().to(device)
    else:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        cfg = ckpt.get("config")
        if cfg is None:
            config = PolicyConfig(use_dom=True)
        elif isinstance(cfg, dict):
            config = PolicyConfig(**cfg)
        else:
            config = cfg
        policy = TextConditionedGUIPolicy(config).to(device)
        policy.load_state_dict(ckpt["model_state_dict"], strict=True)

    env = BrowserEnv(headless=args.headless)
    collector = RolloutCollector(env, policy, device, std_click=0.2, std_scroll=1.0)
    try:
        total_steps, reasons, episode_rewards, _ = collector.collect_n_episodes(
            args.n_episodes, args.task_id
        )
    finally:
        env.close()

    n_success = sum(1 for r in reasons if r == "success")
    success_rate = n_success / len(reasons) if reasons else 0.0
    mean_reward = sum(episode_rewards) / len(episode_rewards) if episode_rewards else 0.0
    mean_steps = total_steps / args.n_episodes

    print(f"Policy={args.policy} task_id={args.task_id} n_episodes={args.n_episodes}")
    print(f"  success_rate={success_rate:.2%}  mean_ep_reward={mean_reward:.2f}  mean_steps={mean_steps:.1f}")


if __name__ == "__main__":
    main()
