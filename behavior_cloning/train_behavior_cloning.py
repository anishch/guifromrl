#!/usr/bin/env python3
"""
Behavior cloning training that extends action_predictor.py.

Loads trajectories from events.jsonl (state/transition format as in
behavior_cloning/current_work), converts them to (instruction, image, dom, action)
batches, and trains the TextConditionedGUIPolicy with imitation_loss.

Usage:
  python -m behavior_cloning.train_behavior_cloning --events behavior_cloning/current_work/events.jsonl --epochs 3

Expects events.jsonl with:
  - session_start (optional "task" for instruction)
  - type "state" with state_id, state (url, title, elements, ...)
  - type "transition" with state_before_id, action, state_after_id

When screenshot_path is present (e.g. after scroll), images can be loaded;
otherwise uses placeholder tensors of the correct shape.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# Add project root for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from action_predictor import (
    PolicyConfig,
    TextConditionedGUIPolicy,
    imitation_loss,
)


# Action type mapping: click=0, type=1, scroll=2, stop=3
ACTION_TYPE_MAP = {
    "mouse_click": 0,
    "text_input": 1,
    "key_down": 1,  # treat key_down as type for simplicity when no text_input
    "mouse_scroll": 2,
}


def load_events(path: Path) -> List[Dict[str, Any]]:
    events = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    return events


def parse_trajectory(events: List[Dict]) -> Tuple[Optional[str], List[Dict]]:
    """
    Extract task string and list of (state_before, action, state_after) from events.
    state_before/state_after are the full state dicts; action is the action dict.
    """
    task: Optional[str] = None
    states_by_id: Dict[int, Dict] = {}
    transitions: List[Dict] = []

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
                if s_before is not None and s_after is not None:
                    transitions.append({
                        "state_before": s_before,
                        "action": action,
                        "state_after": s_after,
                        "screenshot_path": evt.get("screenshot_path"),
                    })

    return task, transitions


def state_to_dom_features(state: Dict, dim: int = 128) -> torch.Tensor:
    """
    Convert a state dict (url, title, elements, scroll, ...) to a fixed-size
    dom_features vector for the policy. Simple hand-crafted features.
    """
    import hashlib
    feats = []
    url = state.get("url") or ""
    title = (state.get("title") or "")[:64]
    scroll = state.get("scroll") or {}
    sx = scroll.get("x", 0) / 10000.0
    sy = scroll.get("y", 1000) / 10000.0  # normalize
    elements = state.get("elements") or state.get("nodes") or []
    n_el = min(len(elements), 50) / 50.0
    h = hashlib.sha256((url + title).encode()).hexdigest()
    h_val = int(h[:8], 16) / (2**32)
    feats.extend([sx, sy, n_el, h_val])
    while len(feats) < dim:
        feats.append(0.0)
    return torch.tensor(feats[:dim], dtype=torch.float32).unsqueeze(0)


def action_to_targets(action: Dict, viewport_w: int = 1440, viewport_h: int = 900) -> Tuple[int, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Map raw action to action_type and optional click_xy, scroll, type targets.
    Returns (action_type, click_xy, scroll_xy, type_token_ids, type_mask).
    """
    atype_str = action.get("type", "")
    action_type = ACTION_TYPE_MAP.get(atype_str, 3)  # 3 = stop

    click_xy = None
    scroll_xy = None
    type_token_ids = None
    type_token_mask = None

    if atype_str == "mouse_click":
        x = action.get("x", 0) / max(viewport_w, 1)
        y = action.get("y", 0) / max(viewport_h, 1)
        click_xy = torch.tensor([[x, y]], dtype=torch.float32)
    elif atype_str == "mouse_scroll":
        dx = float(action.get("dx", 0))
        dy = float(action.get("dy", 0))
        scroll_xy = torch.tensor([[dx, dy]], dtype=torch.float32)
    elif atype_str in ("text_input", "key_down"):
        text = action.get("text") or action.get("key") or ""
        # Simple tokenization: ord(c) % vocab_size for each char, pad to max_type_tokens
        max_tokens = 32
        vocab_size = 30522
        ids = [min(ord(c) % vocab_size, vocab_size - 1) for c in text[:max_tokens]]
        if not ids:
            ids = [0]
        type_token_ids = torch.tensor([ids + [0] * (max_tokens - len(ids))], dtype=torch.long)
        type_token_mask = torch.tensor([[1.0] * len(ids) + [0.0] * (max_tokens - len(ids))])

    return action_type, click_xy, scroll_xy, type_token_ids, type_token_mask


def build_batch(
    transitions: List[Dict],
    task: Optional[str],
    config: PolicyConfig,
    device: torch.device,
    use_placeholder_image: bool = True,
) -> Optional[Dict[str, torch.Tensor]]:
    """
    Build a single batch from a list of transitions. Uses placeholder images
    if use_placeholder_image else tries to load from screenshot_path (not implemented here).
    """
    if not transitions:
        return None
    B = len(transitions)
    T = config.text_max_len
    H = W = config.image_size
    vocab_size = config.vocab_size
    max_type_tokens = config.max_type_tokens

    # Instruction: repeat task or use placeholder token ids
    instruction = (task or "Complete the task.")[:64]
    token_ids = [min(ord(c) % vocab_size, vocab_size - 1) for c in instruction[:T]]
    token_ids = token_ids + [0] * (T - len(token_ids))
    input_ids = torch.tensor([token_ids] * B, dtype=torch.long, device=device)
    attention_mask = torch.ones(B, T, device=device)

    # Placeholder image [B, 3, H, W]
    image = torch.randn(B, 3, H, W, device=device) if use_placeholder_image else torch.zeros(B, 3, H, W, device=device)

    # DOM features from state_before
    dom_list = []
    for tr in transitions:
        dom_list.append(state_to_dom_features(tr["state_before"], config.dom_input_dim))
    dom_features = torch.cat(dom_list, dim=0).to(device)

    action_types = []
    click_xy_list = []
    scroll_list = []
    type_ids_list = []
    type_mask_list = []

    for tr in transitions:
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


def train_step(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    config: PolicyConfig,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad()
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        image=batch["image"],
        dom_features=batch["dom_features"],
    )
    losses = imitation_loss(
        outputs=outputs,
        action_type=batch["action_type"],
        click_xy_target=batch["click_xy_target"],
        scroll_target=batch["scroll_target"],
        type_token_targets=batch["type_token_targets"],
        type_token_mask=batch["type_token_mask"],
    )
    losses["total"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return {k: v.item() for k, v in losses.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, default=Path("behavior_cloning/current_work/events.jsonl"), help="Path to events.jsonl")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--use-dom", action="store_true", default=True)
    parser.add_argument("--output", type=Path, default=None, help="Save checkpoint path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PolicyConfig(use_dom=args.use_dom)
    model = TextConditionedGUIPolicy(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    events = load_events(args.events)
    task, transitions = parse_trajectory(events)
    if not transitions:
        print("No transitions found in events. Exiting.")
        return

    print(f"Task: {task!r}, Transitions: {len(transitions)}")
    step = 0
    for epoch in range(args.epochs):
        for i in range(0, len(transitions), args.batch_size):
            batch_trans = transitions[i : i + args.batch_size]
            batch = build_batch(batch_trans, task, config, device, use_placeholder_image=True)
            if batch is None:
                continue
            loss_dict = train_step(model, batch, optimizer, config, device)
            step += 1
            if step % 10 == 0:
                print(f"Epoch {epoch} step {step} loss={loss_dict.get('total', 0):.4f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "config": config}, args.output)
        print(f"Saved checkpoint to {args.output}")


if __name__ == "__main__":
    main()
