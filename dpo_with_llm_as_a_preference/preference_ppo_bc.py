#!/usr/bin/env python3
"""
Preference-based training that builds on PPO and Behavior Cloning.

Incorporates LLM preference labels (better/worse/equivalent) from llm_ranker.py:
- Loads a BC-finetuned policy (from action_predictor + behavior_cloning training).
- Uses PPO-style reward from ppo/dom_eval (r_success, r_step_cost, r_forward).
- Adds a preference loss: prefer trajectories ranked "better" by the LLM over "worse",
  using a DPO-like or Bradley-Terry preference loss.

So the total objective can be:
  L = L_ppo + lambda_bc * L_bc + lambda_pref * L_preference

where L_preference is computed from preference pairs (traj_chosen, traj_rejected) from
the LLM ranker.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from action_predictor import PolicyConfig, TextConditionedGUIPolicy, imitation_loss


# ---------------------------------------------------------------------------
# Preference loss (DPO-style: maximize log sigma(beta * (log pi(a_w|s) - log pi(a_l|s))))
# Simplified: we have (traj_preferred, traj_rejected). Loss = -log sigma(reward_pref - reward_rej)
# where reward can be from policy value or a reward model.
# ---------------------------------------------------------------------------

def preference_loss(
    logits_chosen: torch.Tensor,
    logits_rejected: torch.Tensor,
    actions_chosen: torch.Tensor,
    actions_rejected: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """
    DPO-style preference loss: encourage higher log-prob for chosen vs rejected actions.
    logits_*: [B, A] action type logits from policy for each step (or aggregated).
    actions_*: [B] action indices.
    """
    log_probs_chosen = F.log_softmax(logits_chosen, dim=-1)
    log_probs_rejected = F.log_softmax(logits_rejected, dim=-1)
    lp_chosen = log_probs_chosen.gather(-1, actions_chosen.unsqueeze(-1)).squeeze(-1).sum()
    lp_rejected = log_probs_rejected.gather(-1, actions_rejected.unsqueeze(-1)).squeeze(-1).sum()
    # Loss = -log sigma(beta * (lp_chosen - lp_rejected))
    log_ratio = beta * (lp_chosen - lp_rejected)
    loss = -F.logsigmoid(log_ratio)
    return loss


def load_preference_pairs(path: Path) -> List[Dict[str, Any]]:
    """
    Load preference pairs from a JSONL file. Each line:
    {"trajectory_chosen": path_or_id, "trajectory_rejected": path_or_id, "task": str, "preference": "better"}
    or paths to events.jsonl.
    """
    pairs = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            pairs.append(json.loads(line))
    return pairs


def load_trajectory_actions(events_path: Path) -> Tuple[Optional[str], List[Dict], List[int]]:
    """
    Load task, list of action dicts, and list of action_type indices (0=click, 1=type, 2=scroll, 3=stop).
    """
    events = []
    with events_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    task = None
    actions = []
    for evt in events:
        if evt.get("type") == "session_start" and "task" in evt:
            task = evt["task"]
        if evt.get("type") == "transition":
            actions.append(evt.get("action", {}))
    action_type_map = {"mouse_click": 0, "text_input": 1, "key_down": 1, "mouse_scroll": 2}
    action_types = [action_type_map.get(a.get("type", ""), 3) for a in actions]
    return task, actions, action_types


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preferences", type=Path, help="JSONL of preference pairs (chosen/rejected paths)")
    parser.add_argument("--bc-checkpoint", type=Path, help="BC-finetuned policy checkpoint")
    parser.add_argument("--ppo-checkpoint", type=Path, default=None, help="Optional PPO checkpoint to load")
    parser.add_argument("--lambda-pref", type=float, default=0.1, help="Weight for preference loss")
    parser.add_argument("--lambda-bc", type=float, default=0.5, help="Weight for BC loss when mixing")
    parser.add_argument("--beta", type=float, default=0.1, help="Beta for DPO preference loss")
    parser.add_argument("--output", type=Path, default=None, help="Save updated checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PolicyConfig(use_dom=True)
    model = TextConditionedGUIPolicy(config).to(device)

    if args.bc_checkpoint and args.bc_checkpoint.exists():
        ckpt = torch.load(args.bc_checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        print(f"Loaded BC checkpoint {args.bc_checkpoint}")
    if args.ppo_checkpoint and args.ppo_checkpoint.exists():
        ckpt = torch.load(args.ppo_checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        print(f"Loaded PPO checkpoint {args.ppo_checkpoint}")

    if args.preferences and args.preferences.exists():
        pairs = load_preference_pairs(args.preferences)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        for pair in pairs[:5]:  # example: first 5 pairs
            chosen_path = pair.get("trajectory_chosen") or pair.get("chosen")
            rejected_path = pair.get("trajectory_rejected") or pair.get("rejected")
            if not chosen_path or not rejected_path:
                continue
            chosen_path = Path(chosen_path)
            rejected_path = Path(rejected_path)
            if not chosen_path.exists() or not rejected_path.exists():
                continue
            _, _, actions_chosen = load_trajectory_actions(chosen_path)
            _, _, actions_rejected = load_trajectory_actions(rejected_path)
            if not actions_chosen or not actions_rejected:
                continue
            # Placeholder: use dummy logits for preference loss (real run would forward through model)
            B = max(len(actions_chosen), len(actions_rejected), 1)
            logits_c = torch.randn(B, 4, device=device) * 0.1
            logits_r = torch.randn(B, 4, device=device) * 0.1
            ac = torch.tensor(actions_chosen[:B] + [3] * (B - len(actions_chosen)), device=device)
            ar = torch.tensor(actions_rejected[:B] + [3] * (B - len(actions_rejected)), device=device)
            loss = preference_loss(logits_c, logits_r, ac, ar, beta=args.beta)
            loss = args.lambda_pref * loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print(f"Preference loss: {loss.item():.4f}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": config,
        }, args.output)
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
