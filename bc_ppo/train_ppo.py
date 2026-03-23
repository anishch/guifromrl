"""
PPO trainer: BC init, n_episodes rollout, GAE, clipped loss, value loss, entropy.
One PPO update = collect n_episodes, then PPO epochs over minibatches.
train_ppo must convert the buffer (dict obs/actions per step) into batched tensors:
  input_ids, attention_mask, image, dom_features, action_type, click_xy, scroll,
  old_logprob, value, advantage, return.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from action_predictor import (
    PolicyConfig,
    TextConditionedGUIPolicy,
    action_log_prob_ppo_v1,
    entropy_action_type_ppo_v1,
)
from bc_ppo.env import BrowserEnv
from bc_ppo.gae import compute_gae
from bc_ppo.rollout import RolloutBuffer, RolloutCollector

# PPO caveat: click is sampled from Normal then clamped to [0,1]; logprob uses the
# unclamped Normal. That makes the logprob approximation imperfect. Fine for MVP.
DEFAULT_GAMMA = 0.99
DEFAULT_LAM = 0.95
DEFAULT_CLIP_EPS = 0.2
DEFAULT_VF_COEF = 0.5
DEFAULT_ENT_COEF = 0.01
DEFAULT_PPO_EPOCHS = 4
DEFAULT_MINIBATCH_SIZE = 32
DEFAULT_LR = 3e-5
DEFAULT_N_EPISODES = 4
DEFAULT_STD_CLICK = 0.2
DEFAULT_STD_SCROLL = 1.0


def flatten_buffer(
    buffer: RolloutBuffer,
    advantages: torch.Tensor,
    returns: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Convert buffer (dict obs/actions per step) into batched tensors for PPO.
    Returns dict with: input_ids, attention_mask, image, dom_features,
    action_type, click_xy, scroll, old_logprob, value, advantage, return.
    All on CPU; caller moves minibatches to device.
    """
    B = len(buffer)
    assert advantages.shape == (B,) and returns.shape == (B,)

    input_ids = torch.cat([o["input_ids"] for o in buffer.obs], dim=0)
    attention_mask = torch.cat([o["attention_mask"] for o in buffer.obs], dim=0)
    image = torch.cat([o["image"] for o in buffer.obs], dim=0)
    dom_features = torch.cat([o["dom_features"] for o in buffer.obs], dim=0)

    action_type = torch.cat(
        [a["action_type"].flatten().unsqueeze(0) for a in buffer.actions], dim=0
    ).squeeze(1).long()
    click_xy = torch.cat([a["click_xy"] for a in buffer.actions], dim=0)
    scroll = torch.cat([a["scroll"] for a in buffer.actions], dim=0)

    old_logprob = torch.stack(buffer.logprobs)
    value = torch.stack(buffer.values)
    advantage = advantages
    return_ = returns

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "image": image,
        "dom_features": dom_features,
        "action_type": action_type,
        "click_xy": click_xy,
        "scroll": scroll,
        "old_logprob": old_logprob,
        "value": value,
        "advantage": advantage,
        "return": return_,
    }


def minibatch_indices(B: int, minibatch_size: int, shuffle: bool) -> Iterator[List[int]]:
    """Yield indices for minibatches; optionally shuffled."""
    indices = torch.randperm(B).tolist() if shuffle else list(range(B))
    for start in range(0, B, minibatch_size):
        yield indices[start : start + minibatch_size]


def run_ppo_training(args: argparse.Namespace) -> None:
    """
    Run PPO training: load BC checkpoint, collect rollouts with BrowserEnv,
    GAE, then PPO epochs over minibatches. args must have: bc_checkpoint, out_dir,
    task_id, n_episodes, num_updates, lr, gamma, lam, clip_eps, vf_coef, ent_coef,
    ppo_epochs, minibatch_size, std_click, std_scroll, headless, seed.
    Optional: tasks_path (Path) to use a custom task YAML (e.g. BC-derived tasks).
    If task_id == "all", each episode samples a random task from the task list.
    """
    import random
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load BC checkpoint
    ckpt = torch.load(args.bc_checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config")
    if cfg is None:
        config = PolicyConfig(use_dom=True)
    elif isinstance(cfg, dict):
        config = PolicyConfig(**cfg)
    else:
        config = cfg
    policy = TextConditionedGUIPolicy(config).to(device)
    policy.load_state_dict(ckpt["model_state_dict"], strict=True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr)

    tasks_path = getattr(args, "tasks_path", None)
    env = BrowserEnv(tasks_path=tasks_path, headless=args.headless)
    collector = RolloutCollector(
        env,
        policy,
        device,
        std_click=args.std_click,
        std_scroll=args.std_scroll,
    )
    best_success_rate = -1.0

    try:
        use_all_tasks = getattr(args, "task_id", None) == "all"
        task_ids = None
        if use_all_tasks and env._tasks:
            task_ids = [str(t.get("task_id", "")) for t in env._tasks if t.get("task_id")]
            if not task_ids:
                task_ids = [str(i) for i in range(len(env._tasks))]
            print(f"[PPO] Sampling across {len(task_ids)} BC-derived tasks each episode")

        for update in range(args.num_updates):
            # 1. Collect rollouts (one PPO update = n_episodes)
            if use_all_tasks and task_ids:
                collector.buffer.clear()
                total_steps = 0
                reasons: List[Optional[str]] = []
                episode_rewards: List[float] = []
                episode_breakdowns: List[Dict[str, int]] = []
                for _ in range(args.n_episodes):
                    tid = random.choice(task_ids)
                    steps, reason, ep_rew, ep_breakdown = collector.collect_episode(tid)
                    total_steps += steps
                    reasons.append(reason)
                    episode_rewards.append(ep_rew)
                    episode_breakdowns.append(ep_breakdown)
            else:
                total_steps, reasons, episode_rewards, episode_breakdowns = collector.collect_n_episodes(
                    args.n_episodes, args.task_id
                )
            buffer = collector.buffer
            if len(buffer) == 0:
                print(f"Update {update}: no steps collected, skipping")
                continue

            # Terminal reason counts and action counts (for debugging signal)
            n_success = sum(1 for r in reasons if r == "success")
            n_stop = sum(1 for r in reasons if r == "stop")
            n_offsite = sum(1 for r in reasons if r == "offsite")
            n_timeout = sum(1 for r in reasons if r == "timeout")
            action_types = [a["action_type"].flatten()[0].item() for a in buffer.actions]
            n_click = sum(1 for at in action_types if at == 0)
            n_scroll = sum(1 for at in action_types if at == 2)
            n_stop_actions = sum(1 for at in action_types if at == 3)
            # Reward breakdown (sum over episodes this update)
            total_breakdown = {"success_bonus": 0, "progress_1": 0, "progress_2": 0, "invalid_penalty": 0, "offsite_penalty": 0}
            for b in episode_breakdowns:
                for k in total_breakdown:
                    total_breakdown[k] += b.get(k, 0)

            # 2. Batched tensors from buffer
            rewards = torch.tensor(buffer.rewards, dtype=torch.float32)
            values = torch.stack(buffer.values)
            dones = torch.tensor(buffer.dones, dtype=torch.float32)
            advantages, returns = compute_gae(rewards, values, dones, args.gamma, args.lam)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            batch = flatten_buffer(buffer, advantages, returns)
            B = batch["input_ids"].size(0)

            # 3. Episode bookkeeping (for success rate and mean reward)
            n_success = sum(1 for r in reasons if r == "success")
            success_rate = n_success / len(reasons) if reasons else 0.0
            mean_ep_reward = sum(episode_rewards) / len(episode_rewards) if episode_rewards else 0.0
            mean_steps = total_steps / args.n_episodes

            # 4. PPO epochs over minibatches (accumulate losses for logging)
            policy.train()
            n_mb = 0
            sum_policy_loss = 0.0
            sum_value_loss = 0.0
            sum_entropy = 0.0
            sum_approx_kl = 0.0
            sum_clip_frac = 0.0
            for epoch in range(args.ppo_epochs):
                for mb_idx in minibatch_indices(B, args.minibatch_size, shuffle=True):
                    mb = {k: v[mb_idx].to(device) for k, v in batch.items()}

                    outputs = policy(
                        input_ids=mb["input_ids"],
                        attention_mask=mb["attention_mask"],
                        image=mb["image"],
                        dom_features=mb["dom_features"],
                    )
                    new_logprob = action_log_prob_ppo_v1(
                        outputs,
                        mb["action_type"],
                        mb["click_xy"],
                        mb["scroll"],
                        std_click=args.std_click,
                        std_scroll=args.std_scroll,
                    )
                    ratio = torch.exp(new_logprob - mb["old_logprob"])
                    adv = mb["advantage"]
                    pg1 = ratio * adv
                    pg2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    policy_loss = -torch.min(pg1, pg2).mean()

                    value_loss = 0.5 * (outputs["value"].squeeze(-1) - mb["return"]).pow(2).mean()
                    entropy = entropy_action_type_ppo_v1(outputs["action_type_logits"]).mean()

                    # Approx KL: (old_logprob - new_logprob).mean(); clip frac: fraction of steps where ratio was clipped
                    with torch.no_grad():
                        approx_kl = (mb["old_logprob"] - new_logprob).mean().item()
                        clip_frac = ((ratio < 1.0 - args.clip_eps) | (ratio > 1.0 + args.clip_eps)).float().mean().item()

                    loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    optimizer.step()

                    n_mb += 1
                    sum_policy_loss += policy_loss.item()
                    sum_value_loss += value_loss.item()
                    sum_entropy += entropy.item()
                    sum_approx_kl += approx_kl
                    sum_clip_frac += clip_frac

            mean_policy_loss = sum_policy_loss / n_mb if n_mb else 0.0
            mean_value_loss = sum_value_loss / n_mb if n_mb else 0.0
            mean_entropy = sum_entropy / n_mb if n_mb else 0.0
            mean_approx_kl = sum_approx_kl / n_mb if n_mb else 0.0
            mean_clip_frac = sum_clip_frac / n_mb if n_mb else 0.0

            print(
                f"Update {update}  steps={total_steps}  success_rate={success_rate:.2%}  "
                f"mean_ep_reward={mean_ep_reward:.2f}  mean_steps={mean_steps:.1f}  "
                f"policy_loss={mean_policy_loss:.4f}  value_loss={mean_value_loss:.4f}  entropy={mean_entropy:.4f}  "
                f"approx_kl={mean_approx_kl:.4f}  clip_frac={mean_clip_frac:.2%}"
            )
            print(
                f"  term: success={n_success} stop={n_stop} offsite={n_offsite} timeout={n_timeout}  "
                f"actions: click={n_click} scroll={n_scroll} stop={n_stop_actions}"
            )
            print(
                f"  reward_breakdown: total_rew={sum(episode_rewards):.2f}  "
                f"success_bonus={total_breakdown['success_bonus']} progress_1={total_breakdown['progress_1']} "
                f"progress_2={total_breakdown['progress_2']} invalid_penalty={total_breakdown['invalid_penalty']} "
                f"offsite_penalty={total_breakdown['offsite_penalty']}"
            )

            # 5. Checkpoints: latest + best by success rate
            ckpt_dict = {
                "update": update,
                "model_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "success_rate": success_rate,
                "mean_ep_reward": mean_ep_reward,
            }
            torch.save(ckpt_dict, args.out_dir / "ppo_latest.pt")
            if success_rate >= best_success_rate:
                best_success_rate = success_rate
                torch.save(ckpt_dict, args.out_dir / "ppo_best.pt")
                print(f"  Saved best (success_rate={success_rate:.2%})")
    finally:
        env.close()
    print("Done.")


def main() -> None:
    p = argparse.ArgumentParser(description="PPO trainer: BC init, rollouts, GAE, PPO update")
    p.add_argument("bc_checkpoint", type=Path, help="Path to BC checkpoint (e.g. baseline/checkpoints/bc_final.pt)")
    p.add_argument("--out_dir", type=Path, default=Path("bc_ppo/checkpoints"), help="Save latest and best checkpoints here")
    p.add_argument("--tasks_path", type=Path, default=None, help="Custom task YAML (e.g. BC-derived tasks). Default: bc_ppo/tasks.yaml")
    p.add_argument("--task_id", type=str, default="18", help="Task ID for rollout collection, or 'all' to sample a random task each episode")
    p.add_argument("--n_episodes", type=int, default=DEFAULT_N_EPISODES, help="Episodes per PPO update")
    p.add_argument("--num_updates", type=int, default=100, help="Number of PPO updates")
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    p.add_argument("--lam", type=float, default=DEFAULT_LAM)
    p.add_argument("--clip_eps", type=float, default=DEFAULT_CLIP_EPS)
    p.add_argument("--vf_coef", type=float, default=DEFAULT_VF_COEF)
    p.add_argument("--ent_coef", type=float, default=DEFAULT_ENT_COEF)
    p.add_argument("--ppo_epochs", type=int, default=DEFAULT_PPO_EPOCHS)
    p.add_argument("--minibatch_size", type=int, default=DEFAULT_MINIBATCH_SIZE)
    p.add_argument("--std_click", type=float, default=DEFAULT_STD_CLICK)
    p.add_argument("--std_scroll", type=float, default=DEFAULT_STD_SCROLL)
    p.add_argument("--headless", action="store_true", help="Run browser headless (default: False)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_ppo_training(args)


if __name__ == "__main__":
    main()
