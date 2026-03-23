#!/usr/bin/env python3
"""
End-to-end RL GUI agent training: BC (multi-trajectory) -> PPO (online or offline) -> optional DPO stub.

Trains on tasks similar to behavior_cloning/current_work/final_code/trajectory0..101:
1. Discover all events.jsonl under --data_root
2. Behavior cloning with TextConditionedGUIPolicy on aggregated (task, transition) data
3. PPO with DOM observation (online via BrowserEnv or offline from trajectory files)
4. Optional: collect preference pairs via LLM ranker and placeholder DPO step

Usage:
  python end_to_end.py --data_root behavior_cloning/current_work/final_code --output_dir end_to_end_out
  python end_to_end.py --ppo_mode online --num_updates 5
  python end_to_end.py --ppo_mode skip --run_dpo
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

# Repo root
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bc_pipeline import find_events_files
from behavior_cloning.train_behavior_cloning import (
    load_events,
    parse_trajectory,
    state_to_dom_features,
    action_to_targets,
    train_step,
)
from action_predictor import (
    PolicyConfig,
    TextConditionedGUIPolicy,
    imitation_loss,
)


# ---------------------------------------------------------------------------
# 1. Data discovery and aggregation
# ---------------------------------------------------------------------------

def aggregate_transitions_from_event_paths(
    event_paths: List[Path],
) -> List[Tuple[Optional[str], Dict[str, Any]]]:
    """
    Load each events.jsonl, parse to (task, transitions), and return a flat list
    of (task, transition) so each transition carries its task for batching.
    """
    out: List[Tuple[Optional[str], Dict[str, Any]]] = []
    for path in event_paths:
        if not path.exists():
            continue
        events = load_events(path)
        task, transitions = parse_trajectory(events)
        for tr in transitions:
            out.append((task, tr))
    return out


def build_batch_multi_task(
    transitions_with_task: List[Tuple[Optional[str], Dict[str, Any]]],
    config: PolicyConfig,
    device: torch.device,
    use_placeholder_image: bool = True,
) -> Optional[Dict[str, torch.Tensor]]:
    """
    Build a single batch from a list of (task, transition) with per-row task
    for input_ids (instruction encoding).
    """
    if not transitions_with_task:
        return None
    B = len(transitions_with_task)
    T = config.text_max_len
    H = W = config.image_size
    vocab_size = config.vocab_size
    max_type_tokens = config.max_type_tokens

    # Per-row instruction token ids from task string (same scheme as build_batch)
    input_ids_list = []
    for task, _ in transitions_with_task:
        instruction = (task or "Complete the task.")[:64]
        token_ids = [min(ord(c) % vocab_size, vocab_size - 1) for c in instruction[:T]]
        token_ids = token_ids + [0] * (T - len(token_ids))
        input_ids_list.append(token_ids)
    input_ids = torch.tensor(input_ids_list, dtype=torch.long, device=device)
    attention_mask = torch.ones(B, T, device=device)

    image = torch.randn(B, 3, H, W, device=device) if use_placeholder_image else torch.zeros(B, 3, H, W, device=device)

    dom_list = []
    for _, tr in transitions_with_task:
        dom_list.append(state_to_dom_features(tr["state_before"], config.dom_input_dim))
    dom_features = torch.cat(dom_list, dim=0).to(device)

    action_types = []
    click_xy_list = []
    scroll_list = []
    type_ids_list = []
    type_mask_list = []
    for _, tr in transitions_with_task:
        act = tr["action"]
        atype, click_xy, scroll_xy, type_ids, type_mask = action_to_targets(act)
        action_types.append(atype)
        click_xy_list.append(click_xy if click_xy is not None else torch.zeros(1, 2))
        scroll_list.append(scroll_xy if scroll_xy is not None else torch.zeros(1, 2))
        type_ids_list.append(type_ids if type_ids is not None else torch.zeros(1, max_type_tokens, dtype=torch.long))
        type_mask_list.append(type_mask if type_mask is not None else torch.zeros(1, max_type_tokens))

    action_type = torch.tensor(action_types, dtype=torch.long, device=device)
    click_xy_target = torch.cat(click_xy_list, dim=0).to(device)
    scroll_target = torch.cat(scroll_list, dim=0).to(device)
    type_token_targets = torch.cat(type_ids_list, dim=0).to(device)
    type_token_mask = torch.cat(type_mask_list, dim=0).to(device)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "image": image,
        "dom_features": dom_features,
        "action_type": action_type,
        "click_xy_target": click_xy_target,
        "scroll_target": scroll_target,
        "type_token_targets": type_token_targets,
        "type_token_mask": type_token_mask,
    }


# ---------------------------------------------------------------------------
# 2. Behavior cloning phase
# ---------------------------------------------------------------------------

def run_bc_training(
    transitions_with_task: List[Tuple[Optional[str], Dict[str, Any]]],
    output_path: Path,
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 1e-4,
    seed: int = 42,
) -> Path:
    if not transitions_with_task:
        raise ValueError("No transitions to train on")
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PolicyConfig(use_dom=True)
    model = TextConditionedGUIPolicy(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    indices = list(range(len(transitions_with_task)))
    step = 0
    for epoch in range(epochs):
        random.shuffle(indices)
        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            batch_data = [transitions_with_task[j] for j in batch_idx]
            batch = build_batch_multi_task(batch_data, config, device, use_placeholder_image=True)
            if batch is None:
                continue
            loss_dict = train_step(model, batch, optimizer, config, device)
            step += 1
            if step % 10 == 0:
                print(f"[BC] Epoch {epoch} step {step} loss={loss_dict.get('total', 0):.4f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config}, output_path)
    print(f"[BC] Saved checkpoint to {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# 3. PPO phase: online (call bc_ppo.train_ppo) or offline (trajectory PPO)
# ---------------------------------------------------------------------------

def run_ppo_online(
    bc_checkpoint: Path,
    output_dir: Path,
    task_id: str = "18",
    n_episodes: int = 4,
    num_updates: int = 5,
    ppo_epochs: int = 4,
    lr: float = 3e-5,
    headless: bool = False,
    seed: int = 42,
) -> None:
    """Invoke the existing PPO trainer (BrowserEnv rollouts, GAE, PPO update)."""
    from bc_ppo.train_ppo import run_ppo_training
    args = argparse.Namespace(
        bc_checkpoint=bc_checkpoint,
        out_dir=output_dir,
        task_id=task_id,
        n_episodes=n_episodes,
        num_updates=num_updates,
        lr=lr,
        gamma=0.99,
        lam=0.95,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        ppo_epochs=ppo_epochs,
        minibatch_size=32,
        std_click=0.2,
        std_scroll=1.0,
        headless=headless,
        seed=seed,
    )
    run_ppo_training(args)


def run_ppo_offline(
    event_paths: List[Path],
    bc_checkpoint: Path,
    output_path: Path,
    w_success: float = 1.0,
    w_step_cost: float = -0.01,
    w_forward: float = 0.1,
    ppo_epochs: int = 2,
    lr: float = 3e-5,
    seed: int = 42,
) -> None:
    """
    Offline PPO over trajectory data: load each events.jsonl, compute rewards,
    run policy forward for logits/values, then PPO updates. Uses state_to_dom_features
    (BC-style DOM) for consistency with BC training on event states.
    """
    from ppo.dom_eval.ppo_dom_trajectory import (
        load_trajectory,
        compute_trajectory_rewards,
        compute_returns,
        RewardWeights,
    )
    from action_predictor import action_log_prob_ppo_v1, entropy_action_type_ppo_v1

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = RewardWeights(w_success=w_success, w_step_cost=w_step_cost, w_forward=w_forward)

    ckpt = torch.load(bc_checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config")
    if cfg is None:
        config = PolicyConfig(use_dom=True)
    elif isinstance(cfg, dict):
        config = PolicyConfig(**cfg)
    else:
        config = cfg
    policy = TextConditionedGUIPolicy(config).to(device)
    policy.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)

    all_obs: List[Dict[str, torch.Tensor]] = []
    all_actions: List[Dict[str, torch.Tensor]] = []
    all_returns: List[torch.Tensor] = []
    all_old_logprob: List[torch.Tensor] = []

    vocab_size = config.vocab_size
    text_max_len = config.text_max_len

    def _tokenize_task(task: Optional[str]) -> torch.Tensor:
        instruction = (task or "Complete the task.")[:64]
        token_ids = [min(ord(c) % vocab_size, vocab_size - 1) for c in instruction[:text_max_len]]
        token_ids = token_ids + [0] * (text_max_len - len(token_ids))
        return torch.tensor([token_ids], dtype=torch.long)

    for events_path in event_paths:
        if not events_path.exists():
            continue
        task, states, actions = load_trajectory(events_path)
        if not actions:
            continue
        rewards = compute_trajectory_rewards(states, actions, task, weights)
        returns = compute_returns(rewards)
        returns_t = torch.tensor(returns, dtype=torch.float32)

        for t in range(len(actions)):
            st = states[min(t, len(states) - 1)]
            at = actions[t]
            dom_feat = state_to_dom_features(st, config.dom_input_dim).unsqueeze(0)
            input_ids = _tokenize_task(task).to(device)
            attention_mask = (input_ids != 0).long().to(device)
            image = torch.zeros(1, 3, config.image_size, config.image_size, device=device)
            obs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "image": image,
                "dom_features": dom_feat.to(device),
            }
            with torch.no_grad():
                out = policy(**obs)
                action_type_logits = out["action_type_logits"]
                atype_int = 3
                if at.get("type") == "mouse_click":
                    atype_int = 0
                elif at.get("type") in ("text_input", "key_down"):
                    atype_int = 1
                elif at.get("type") == "mouse_scroll":
                    atype_int = 2
                action_type = torch.tensor([[atype_int]], dtype=torch.long, device=device)
                click_xy = torch.tensor([[0.0, 0.0]], device=device)
                scroll = torch.tensor([[0.0, 0.0]], device=device)
                if atype_int == 0 and "x" in at and "y" in at:
                    click_xy = torch.tensor([[at["x"] / 1440.0, at["y"] / 900.0]], device=device)
                elif atype_int == 2:
                    scroll = torch.tensor([[float(at.get("dx", 0)), float(at.get("dy", 0))]], device=device)
                lp = action_log_prob_ppo_v1(out, action_type, click_xy, scroll, std_click=0.2, std_scroll=1.0)
            all_obs.append(obs)
            all_actions.append({
                "action_type": action_type,
                "click_xy": click_xy,
                "scroll": scroll,
            })
            all_returns.append(returns_t[t].unsqueeze(0))
            all_old_logprob.append(lp.detach())

    if not all_obs:
        print("[PPO offline] No trajectory steps collected. Skipping offline PPO.")
        return

    # Flatten to single batch (concatenate)
    B = len(all_obs)
    input_ids = torch.cat([o["input_ids"] for o in all_obs], dim=0)
    attention_mask = torch.cat([o["attention_mask"] for o in all_obs], dim=0)
    image = torch.cat([o["image"] for o in all_obs], dim=0)
    dom_features = torch.cat([o["dom_features"] for o in all_obs], dim=0)
    action_type = torch.cat([a["action_type"] for a in all_actions], dim=0)
    click_xy = torch.cat([a["click_xy"] for a in all_actions], dim=0)
    scroll = torch.cat([a["scroll"] for a in all_actions], dim=0)
    returns_tensor = torch.cat(all_returns, dim=0).to(device)
    old_logprob = torch.cat(all_old_logprob, dim=0).to(device)

    policy.train()
    for epoch in range(ppo_epochs):
        perm = torch.randperm(B, device=device)
        for start in range(0, B, 32):
            idx = perm[start : start + 32]
            if len(idx) == 0:
                continue
            mb_input_ids = input_ids[idx]
            mb_attention_mask = attention_mask[idx]
            mb_image = image[idx]
            mb_dom = dom_features[idx]
            mb_at = action_type[idx]
            mb_click = click_xy[idx]
            mb_scroll = scroll[idx]
            mb_returns = returns_tensor[idx]
            mb_old_lp = old_logprob[idx]

            out = policy(
                input_ids=mb_input_ids,
                attention_mask=mb_attention_mask,
                image=mb_image,
                dom_features=mb_dom,
            )
            new_lp = action_log_prob_ppo_v1(out, mb_at, mb_click, mb_scroll, std_click=0.2, std_scroll=1.0)
            values = out["value"].squeeze(-1)
            ratio = torch.exp(new_lp - mb_old_lp)
            adv = mb_returns - values.detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * (values - mb_returns).pow(2).mean()
            ent = entropy_action_type_ppo_v1(out["action_type_logits"]).mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * ent
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": policy.state_dict(),
        "config": config,
    }, output_path)
    print(f"[PPO offline] Saved checkpoint to {output_path}")


# ---------------------------------------------------------------------------
# 4. DPO phase: collect preferences + placeholder train_dpo
# ---------------------------------------------------------------------------

def collect_preferences(
    event_paths: List[Path],
    output_path: Path,
    max_pairs: int = 20,
) -> Path:
    """Sample pairs of trajectories, call LLM ranker, write preferences.jsonl."""
    try:
        from dpo_with_llm_as_a_preference.llm_ranker import load_trajectory_from_events, rank_with_llm
    except ImportError:
        print("[DPO] llm_ranker not available; writing empty preferences.jsonl")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            pass
        return output_path

    if len(event_paths) < 2:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            pass
        return output_path

    records = []
    pairs = min(max_pairs, len(event_paths) * (len(event_paths) - 1) // 2)
    for _ in range(pairs):
        i, j = random.sample(range(len(event_paths)), 2)
        path_a, path_b = event_paths[i], event_paths[j]
        task_a, trans_a = load_trajectory_from_events(path_a)
        task_b, trans_b = load_trajectory_from_events(path_b)
        traj_a = [t.get("action", t) for t in trans_a]
        traj_b = [t.get("action", t) for t in trans_b]
        task = task_a or task_b
        pref = rank_with_llm(traj_a, traj_b, task=task)
        records.append({
            "trajectory_a": str(path_a),
            "trajectory_b": str(path_b),
            "task": task,
            "preference": pref,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[DPO] Wrote {len(records)} preference pairs to {output_path}")
    return output_path


def train_dpo(
    preferences_path: Path,
    bc_or_ppo_checkpoint: Path,
    output_path: Path,
) -> None:
    """
    Placeholder: load preference data and report that DPO training is not implemented.
    Use llm_ranker.py to produce preferences.jsonl; add DPO loss and training loop later.
    """
    if preferences_path.exists():
        n = sum(1 for _ in preferences_path.open())
        print(f"[DPO] Loaded {n} preference pairs from {preferences_path}")
    print("[DPO] DPO training not implemented. Use dpo_with_llm_as_a_preference/llm_ranker.py to produce preference pairs; add dpo_train.py for the actual DPO step.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write('{"dpo": "not_implemented"}\n')
    print(f"[DPO] Wrote placeholder artifact to {output_path}")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end RL GUI: BC -> PPO -> optional DPO")
    p.add_argument("--data_root", type=Path, default=Path("behavior_cloning/current_work/final_code"), help="Directory under which to find all events.jsonl")
    p.add_argument("--output_dir", type=Path, default=Path("end_to_end_out"), help="BC/PPO checkpoints and artifacts")
    p.add_argument("--bc_epochs", type=int, default=3)
    p.add_argument("--bc_batch_size", type=int, default=8)
    p.add_argument("--bc_lr", type=float, default=1e-4)
    p.add_argument("--bc_output", type=Path, default=None, help="Explicit BC checkpoint path (default: output_dir/bc_checkpoint.pt)")
    p.add_argument("--ppo_mode", choices=("online", "offline", "skip"), default="online", help="PPO: online (BrowserEnv), offline (trajectory), or skip")
    p.add_argument("--ppo_epochs", type=int, default=4, help="PPO epochs per update (online) or total (offline)")
    p.add_argument("--n_episodes", type=int, default=4, help="Episodes per PPO update (online)")
    p.add_argument("--num_updates", type=int, default=5, help="Number of PPO updates (online)")
    p.add_argument("--task_id", type=str, default="18", help="Task ID for online PPO")
    p.add_argument("--ppo_lr", type=float, default=3e-5)
    p.add_argument("--w_success", type=float, default=1.0, help="Offline PPO reward weight")
    p.add_argument("--w_step_cost", type=float, default=-0.01)
    p.add_argument("--w_forward", type=float, default=0.1)
    p.add_argument("--headless", action="store_true", help="Run browser headless (online PPO)")
    p.add_argument("--run_dpo", action="store_true", help="Run DPO stage: collect preferences + placeholder train_dpo")
    p.add_argument("--skip_dpo", action="store_true", help="Skip DPO (default if not --run_dpo)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bc_output = args.bc_output or (args.output_dir / "bc_checkpoint.pt")

    # 1. Discover events
    event_paths = find_events_files(args.data_root)
    if not event_paths:
        print(
            f"No events.jsonl files found under {args.data_root}. "
            "Run the recorder (e.g. behavior_cloning/current_work/final_code/ultimate_cloner.py) "
            "or point --data_root to a directory containing trajectory dirs with events.jsonl."
        )
        sys.exit(1)
    print(f"[Data] Found {len(event_paths)} events.jsonl files")

    # 2. Aggregate and BC
    transitions_with_task = aggregate_transitions_from_event_paths(event_paths)
    if not transitions_with_task:
        print("No transitions parsed from events. Exiting.")
        sys.exit(1)
    print(f"[BC] Aggregated {len(transitions_with_task)} transitions")
    run_bc_training(
        transitions_with_task,
        bc_output,
        epochs=args.bc_epochs,
        batch_size=args.bc_batch_size,
        lr=args.bc_lr,
        seed=args.seed,
    )

    # 3. PPO
    if args.ppo_mode == "online":
        run_ppo_online(
            bc_checkpoint=bc_output,
            output_dir=args.output_dir,
            task_id=args.task_id,
            n_episodes=args.n_episodes,
            num_updates=args.num_updates,
            ppo_epochs=args.ppo_epochs,
            lr=args.ppo_lr,
            headless=args.headless,
            seed=args.seed,
        )
    elif args.ppo_mode == "offline":
        run_ppo_offline(
            event_paths=event_paths,
            bc_checkpoint=bc_output,
            output_path=args.output_dir / "ppo_checkpoint.pt",
            w_success=args.w_success,
            w_step_cost=args.w_step_cost,
            w_forward=args.w_forward,
            ppo_epochs=args.ppo_epochs,
            lr=args.ppo_lr,
            seed=args.seed,
        )

    # 4. DPO (optional)
    if args.run_dpo:
        prefs_path = args.output_dir / "preferences.jsonl"
        collect_preferences(event_paths, prefs_path, max_pairs=20)
        train_dpo(prefs_path, bc_output, args.output_dir / "dpo_placeholder.json")

    print("Done.")


if __name__ == "__main__":
    main()
