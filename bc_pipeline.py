#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    import torchvision.transforms as T
    import torchvision.models as tv_models
    HAS_TORCHVISION = True
except Exception:
    HAS_TORCHVISION = False


# ----------------------------
# IO
# ----------------------------

def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON in {path} line {i}: {e}") from e
    return out


def write_jsonl(records: Iterable[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------
# Build raw examples
# ----------------------------

MODIFIER_KEYS = {"shift", "cmd", "ctrl", "alt", "option", "meta"}
SPECIAL_KEYS = {"enter", "tab", "backspace", "escape", "esc", "space"}


def normalize_key_name(key: str) -> str:
    mapping = {
        "Key.space": "space",
        "Key.shift": "shift",
        "Key.cmd": "cmd",
        "Key.ctrl": "ctrl",
        "Key.alt": "alt",
        "Key.enter": "enter",
        "Key.tab": "tab",
        "Key.esc": "esc",
        "backspace": "backspace",
        "enter": "enter",
        "tab": "tab",
        "esc": "esc",
    }
    return mapping.get(key, key)


def build_state_to_screenshot_map(events: List[Dict[str, Any]]) -> Dict[int, str]:
    out = {}
    fallback = {}
    for ev in events:
        if ev.get("type") != "screenshot":
            continue
        sid = ev.get("state_id")
        path = ev.get("path")
        scope = ev.get("scope")
        if sid is None or not path:
            continue
        sid = int(sid)
        fallback[sid] = path
        if scope == "full_screen":
            out[sid] = path
    for sid, path in fallback.items():
        out.setdefault(sid, path)
    return out


def build_state_index(events: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    idx = {}
    for ev in events:
        if ev.get("type") == "state" and "state_id" in ev:
            idx[int(ev["state_id"])] = ev
    return idx


def extract_session_meta(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    for ev in events:
        if ev.get("type") == "session_start":
            return {
                "task": ev.get("task"),
                "trajectory_dir": ev.get("trajectory_dir"),
                "url": ev.get("url"),
            }
    return {"task": None, "trajectory_dir": None, "url": None}


def canonicalize_raw_action(action: Dict[str, Any]) -> Dict[str, Any]:
    t = action.get("type")
    if t == "text_input":
        return {"action_type": "text_input", "text": action.get("text", ""), "raw": action}
    if t == "key_down":
        return {
            "action_type": "key_down",
            "key": normalize_key_name(str(action.get("key", ""))),
            "key_kind": action.get("key_kind"),
            "raw": action,
        }
    if t == "mouse_click":
        return {
            "action_type": "mouse_click",
            "x": action.get("x"),
            "y": action.get("y"),
            "button": action.get("button", "Button.left"),
            "raw": action,
        }
    if t == "mouse_scroll":
        return {
            "action_type": "mouse_scroll",
            "dx": action.get("dx", 0),
            "dy": action.get("dy", 0),
            "raw": action,
        }
    return {"action_type": t or "unknown", "raw": action}


def build_examples_from_events(events: List[Dict[str, Any]], require_screenshot: bool = True) -> List[Dict[str, Any]]:
    meta = extract_session_meta(events)
    state_to_img = build_state_to_screenshot_map(events)
    state_idx = build_state_index(events)

    transitions = [ev for ev in events if ev.get("type") == "transition"]
    transitions.sort(key=lambda x: x.get("transition_id", 10**18))

    out = []
    for tr in transitions:
        sb = tr.get("state_before_id")
        sa = tr.get("state_after_id")
        if sb is None or sa is None:
            continue
        sb, sa = int(sb), int(sa)
        pre = state_to_img.get(sb)
        post = state_to_img.get(sa)
        if require_screenshot and pre is None:
            continue

        out.append({
            "trajectory_dir": meta["trajectory_dir"],
            "task": meta["task"],
            "url": meta["url"],
            "transition_id": tr.get("transition_id"),
            "state_before_id": sb,
            "state_after_id": sa,
            "image_path": pre,
            "next_image_path": post,
            "action": canonicalize_raw_action(tr.get("action", {})),
            "raw_action": tr.get("action", {}),
            "timestamp_t": tr.get("t"),
            "timestamp_t_wall": tr.get("t_wall"),
            "state_before_same_as_previous": state_idx.get(sb, {}).get("same_as_previous"),
            "state_after_same_as_previous": state_idx.get(sa, {}).get("same_as_previous"),
        })
    return out


def find_events_files(root: str | Path) -> List[Path]:
    root = Path(root)
    return sorted([p for p in root.rglob("events.jsonl") if p.is_file()])


# ----------------------------
# Cleaning / merging
# ----------------------------

def _is_text_like(a: Dict[str, Any]) -> bool:
    if a["action"]["action_type"] == "text_input":
        return True
    if a["action"]["action_type"] == "key_down" and a["action"].get("key") == "space":
        return True
    return False


def _text_piece(a: Dict[str, Any]) -> Optional[str]:
    act = a["action"]
    if act["action_type"] == "text_input":
        return act.get("text", "")
    if act["action_type"] == "key_down" and act.get("key") == "space":
        return " "
    return None


def merge_text_actions(examples: List[Dict[str, Any]], merge_backspace: bool = False) -> List[Dict[str, Any]]:
    """
    Merges consecutive text_input / space actions into one type_text action.
    Operates within a trajectory.
    """
    by_traj = defaultdict(list)
    for ex in examples:
        by_traj[ex["trajectory_dir"]].append(ex)

    merged_all = []

    for traj, items in by_traj.items():
        items = sorted(items, key=lambda x: x["transition_id"])
        i = 0
        out = []
        while i < len(items):
            cur = items[i]
            if not _is_text_like(cur):
                out.append(cur)
                i += 1
                continue

            parts = []
            start = cur
            end = cur
            j = i

            while j < len(items) and _is_text_like(items[j]):
                piece = _text_piece(items[j])
                if piece is not None:
                    parts.append(piece)
                    end = items[j]
                j += 1

            text = "".join(parts)
            text = re.sub(r"[ ]{2,}", " ", text)

            if text.strip() == "" and text != " ":
                out.append(cur)
                i += 1
                continue

            new_ex = dict(start)
            new_ex["state_after_id"] = end["state_after_id"]
            new_ex["next_image_path"] = end["next_image_path"]
            new_ex["timestamp_t"] = end["timestamp_t"]
            new_ex["timestamp_t_wall"] = end["timestamp_t_wall"]
            new_ex["action"] = {
                "action_type": "type_text",
                "text": text,
                "raw_merged_actions": [k["raw_action"] for k in items[i:j]],
            }
            new_ex["raw_action"] = {"type": "type_text", "text": text}
            out.append(new_ex)
            i = j

        merged_all.extend(out)

    merged_all.sort(key=lambda x: (x["trajectory_dir"], x["transition_id"]))
    return merged_all


def merge_hotkeys_and_drop_modifiers(examples: List[Dict[str, Any]], drop_lone_modifiers: bool = True) -> List[Dict[str, Any]]:
    by_traj = defaultdict(list)
    for ex in examples:
        by_traj[ex["trajectory_dir"]].append(ex)

    merged_all = []

    for traj, items in by_traj.items():
        items = sorted(items, key=lambda x: x["transition_id"])
        i = 0
        out = []
        while i < len(items):
            cur = items[i]
            act = cur["action"]

            if act["action_type"] == "key_down" and act.get("key") in MODIFIER_KEYS:
                if i + 1 < len(items):
                    nxt = items[i + 1]
                    nact = nxt["action"]
                    if nact["action_type"] == "key_down" and nact.get("key") not in MODIFIER_KEYS:
                        new_ex = dict(cur)
                        new_ex["state_after_id"] = nxt["state_after_id"]
                        new_ex["next_image_path"] = nxt["next_image_path"]
                        new_ex["timestamp_t"] = nxt["timestamp_t"]
                        new_ex["timestamp_t_wall"] = nxt["timestamp_t_wall"]
                        new_ex["action"] = {
                            "action_type": "hotkey",
                            "keys": [act["key"], nact["key"]],
                            "raw_merged_actions": [cur["raw_action"], nxt["raw_action"]],
                        }
                        new_ex["raw_action"] = {"type": "hotkey", "keys": [act["key"], nact["key"]]}
                        out.append(new_ex)
                        i += 2
                        continue

                if drop_lone_modifiers:
                    i += 1
                    continue

            if act["action_type"] == "key_down":
                key = act.get("key")
                if key in SPECIAL_KEYS:
                    new_ex = dict(cur)
                    new_ex["action"] = {
                        "action_type": "press_key",
                        "key": key,
                        "raw": cur["raw_action"],
                    }
                    out.append(new_ex)
                    i += 1
                    continue

            out.append(cur)
            i += 1

        merged_all.extend(out)

    merged_all.sort(key=lambda x: (x["trajectory_dir"], x["transition_id"]))
    return merged_all


def clean_examples(examples: List[Dict[str, Any]], merge_text: bool = True, drop_lone_modifiers: bool = True) -> List[Dict[str, Any]]:
    out = examples
    out = merge_hotkeys_and_drop_modifiers(out, drop_lone_modifiers=drop_lone_modifiers)
    if merge_text:
        out = merge_text_actions(out)
    return out


# ----------------------------
# Stats / split
# ----------------------------

def dataset_stats(path: str | Path) -> None:
    rows = load_jsonl(path)
    action_counter = Counter()
    key_counter = Counter()
    text_lens = []
    missing_images = 0
    missing_next = 0
    trajs = set()

    for r in rows:
        trajs.add(r.get("trajectory_dir"))
        a = r.get("action", {})
        t = a.get("action_type", "unknown")
        action_counter[t] += 1
        if t in {"press_key", "key_down"}:
            key_counter[a.get("key")] += 1
        if t == "hotkey":
            key_counter["+".join(a.get("keys", []))] += 1
        if t in {"type_text", "text_input"}:
            text_lens.append(len(a.get("text", "")))
        if r.get("image_path") is None or not os.path.exists(r["image_path"]):
            missing_images += 1
        if r.get("next_image_path") is None or not os.path.exists(r["next_image_path"]):
            missing_next += 1

    print(f"rows: {len(rows)}")
    print(f"trajectories: {len(trajs)}")
    print(f"missing image_path: {missing_images}")
    print(f"missing next_image_path: {missing_next}")
    print("\naction counts:")
    for k, v in action_counter.most_common():
        print(f"  {k:>12}: {v}")
    if key_counter:
        print("\nkey counts:")
        for k, v in key_counter.most_common(20):
            print(f"  {k:>12}: {v}")
    if text_lens:
        print("\ntext stats:")
        print(f"  count: {len(text_lens)}")
        print(f"  avg len: {sum(text_lens) / max(1, len(text_lens)):.2f}")
        print(f"  max len: {max(text_lens)}")


def split_by_trajectory(input_path: str | Path, out_dir: str | Path, seed: int = 0,
                        train_frac: float = 0.8, val_frac: float = 0.1) -> None:
    rows = load_jsonl(input_path)
    by_traj = defaultdict(list)
    for r in rows:
        by_traj[r["trajectory_dir"]].append(r)

    trajs = sorted(by_traj.keys())
    rng = random.Random(seed)
    rng.shuffle(trajs)

    n = len(trajs)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))
    train_trajs = set(trajs[:n_train])
    val_trajs = set(trajs[n_train:n_train + n_val])
    test_trajs = set(trajs[n_train + n_val:])

    train_rows, val_rows, test_rows = [], [], []
    for traj, items in by_traj.items():
        if traj in train_trajs:
            train_rows.extend(items)
        elif traj in val_trajs:
            val_rows.extend(items)
        else:
            test_rows.extend(items)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(train_rows, out_dir / "train.jsonl")
    write_jsonl(val_rows, out_dir / "val.jsonl")
    write_jsonl(test_rows, out_dir / "test.jsonl")

    print(f"train rows: {len(train_rows)}  trajectories: {len(train_trajs)}")
    print(f"val rows:   {len(val_rows)}  trajectories: {len(val_trajs)}")
    print(f"test rows:  {len(test_rows)}  trajectories: {len(test_trajs)}")


# ----------------------------
# Training
# ----------------------------

def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Vocab:
    def __init__(self, tokens: List[str], min_freq: int = 1):
        c = Counter(tokens)
        self.itos = ["<pad>", "<unk>"] + [t for t, n in c.items() if n >= min_freq]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.stoi.get(t, 1) for t in tokens]

    def __len__(self) -> int:
        return len(self.itos)


@dataclass
class LabelMaps:
    action_type_to_idx: Dict[str, int]
    idx_to_action_type: List[str]
    key_to_idx: Dict[str, int]
    idx_to_key: List[str]
    text_to_idx: Dict[str, int]
    idx_to_text: List[str]
    hotkey_to_idx: Dict[str, int]
    idx_to_hotkey: List[str]


def build_label_maps(train_rows: List[Dict[str, Any]], top_text_k: int = 1000) -> LabelMaps:
    action_types = sorted({r["action"]["action_type"] for r in train_rows})

    keys = sorted({
        r["action"]["key"]
        for r in train_rows
        if r["action"]["action_type"] == "press_key"
    })

    hotkeys = sorted({
        "+".join(r["action"]["keys"])
        for r in train_rows
        if r["action"]["action_type"] == "hotkey"
    })

    text_counter = Counter(
        r["action"]["text"]
        for r in train_rows
        if r["action"]["action_type"] == "type_text"
    )
    text_labels = ["<unk_text>"] + [t for t, _ in text_counter.most_common(top_text_k)]

    return LabelMaps(
        action_type_to_idx={k: i for i, k in enumerate(action_types)},
        idx_to_action_type=action_types,
        key_to_idx={k: i for i, k in enumerate(keys or ["<none>"])},
        idx_to_key=(keys or ["<none>"]),
        text_to_idx={k: i for i, k in enumerate(text_labels)},
        idx_to_text=text_labels,
        hotkey_to_idx={k: i for i, k in enumerate(hotkeys or ["<none>"])},
        idx_to_hotkey=(hotkeys or ["<none>"]),
    )


class BCDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], label_maps: LabelMaps,
                 task_vocab: Vocab, image_size: int = 224, use_images: bool = True):
        self.rows = rows
        self.maps = label_maps
        self.task_vocab = task_vocab
        self.use_images = use_images
        self.image_size = image_size

        if HAS_TORCHVISION:
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.ToTensor(),
            ])
        else:
            self.transform = None

    def __len__(self) -> int:
        return len(self.rows)

    def _load_image(self, path: Optional[str]) -> torch.Tensor:
        if not self.use_images:
            return torch.zeros(3, self.image_size, self.image_size)
        if path is None or not os.path.exists(path):
            return torch.zeros(3, self.image_size, self.image_size)
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            return self.transform(img)
        img = img.resize((self.image_size, self.image_size))
        arr = torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes()))
        arr = arr.view(self.image_size, self.image_size, 3).permute(2, 0, 1).float() / 255.0
        return arr

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        task_tokens = self.task_vocab.encode(tokenize(row.get("task", "") or ""))
        if not task_tokens:
            task_tokens = [1]

        img = self._load_image(row.get("image_path"))
        act = row["action"]
        action_type = act["action_type"]

        item = {
            "image": img,
            "task_ids": torch.tensor(task_tokens, dtype=torch.long),
            "action_type_idx": torch.tensor(self.maps.action_type_to_idx[action_type], dtype=torch.long),
            "click_xy": torch.tensor([0.0, 0.0], dtype=torch.float32),
            "scroll_dy": torch.tensor([0.0], dtype=torch.float32),
            "key_idx": torch.tensor(0, dtype=torch.long),
            "text_idx": torch.tensor(0, dtype=torch.long),
            "hotkey_idx": torch.tensor(0, dtype=torch.long),
            "row": row,
        }

        if action_type == "mouse_click":
            x = float(act.get("x", 0.0))
            y = float(act.get("y", 0.0))
            # screen size is unknown here, so assume 1440x900 as your common case.
            item["click_xy"] = torch.tensor([x / 1440.0, y / 900.0], dtype=torch.float32)
        elif action_type == "mouse_scroll":
            dy = float(act.get("dy", 0.0))
            item["scroll_dy"] = torch.tensor([dy / 1000.0], dtype=torch.float32)
        elif action_type == "press_key":
            item["key_idx"] = torch.tensor(self.maps.key_to_idx.get(act.get("key"), 0), dtype=torch.long)
        elif action_type == "type_text":
            item["text_idx"] = torch.tensor(self.maps.text_to_idx.get(act.get("text"), 0), dtype=torch.long)
        elif action_type == "hotkey":
            hk = "+".join(act.get("keys", []))
            item["hotkey_idx"] = torch.tensor(self.maps.hotkey_to_idx.get(hk, 0), dtype=torch.long)

        return item


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_len = max(len(b["task_ids"]) for b in batch)
    task_ids = []
    task_mask = []
    for b in batch:
        ids = b["task_ids"]
        pad_len = max_len - len(ids)
        task_ids.append(F.pad(ids, (0, pad_len), value=0))
        task_mask.append(torch.tensor([1] * len(ids) + [0] * pad_len, dtype=torch.float32))

    return {
        "image": torch.stack([b["image"] for b in batch]),
        "task_ids": torch.stack(task_ids),
        "task_mask": torch.stack(task_mask),
        "action_type_idx": torch.stack([b["action_type_idx"] for b in batch]),
        "click_xy": torch.stack([b["click_xy"] for b in batch]),
        "scroll_dy": torch.stack([b["scroll_dy"] for b in batch]),
        "key_idx": torch.stack([b["key_idx"] for b in batch]),
        "text_idx": torch.stack([b["text_idx"] for b in batch]),
        "hotkey_idx": torch.stack([b["hotkey_idx"] for b in batch]),
        "rows": [b["row"] for b in batch],
    }


class TinyImageEncoder(nn.Module):
    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x).flatten(1)
        return self.proj(x)


class TaskEncoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, out_dim: int = 128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.proj = nn.Linear(emb_dim, out_dim)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)  # [B, T, D]
        mask = mask.unsqueeze(-1)
        summed = (x * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean = summed / denom
        return self.proj(mean)


class BCPolicy(nn.Module):
    def __init__(self, vocab_size: int, label_maps: LabelMaps, use_images: bool = True, hidden_dim: int = 256):
        super().__init__()
        self.use_images = use_images
        img_dim = 256 if use_images else 0
        task_dim = 128

        if use_images:
            if HAS_TORCHVISION:
                try:
                    backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
                except Exception:
                    backbone = tv_models.resnet18(weights=None)
                backbone.fc = nn.Identity()
                self.image_encoder = nn.Sequential(backbone, nn.Linear(512, img_dim))
            else:
                self.image_encoder = TinyImageEncoder(img_dim)
        else:
            self.image_encoder = None

        self.task_encoder = TaskEncoder(vocab_size, emb_dim=128, out_dim=task_dim)
        joint_dim = img_dim + task_dim

        self.trunk = nn.Sequential(
            nn.Linear(joint_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.action_type_head = nn.Linear(hidden_dim, len(label_maps.idx_to_action_type))
        self.click_head = nn.Linear(hidden_dim, 2)
        self.scroll_head = nn.Linear(hidden_dim, 1)
        self.key_head = nn.Linear(hidden_dim, len(label_maps.idx_to_key))
        self.text_head = nn.Linear(hidden_dim, len(label_maps.idx_to_text))
        self.hotkey_head = nn.Linear(hidden_dim, len(label_maps.idx_to_hotkey))

    def forward(self, image: torch.Tensor, task_ids: torch.Tensor, task_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = []
        if self.use_images:
            feats.append(self.image_encoder(image))
        feats.append(self.task_encoder(task_ids, task_mask))
        x = torch.cat(feats, dim=1)
        h = self.trunk(x)
        return {
            "action_type_logits": self.action_type_head(h),
            "click_xy": torch.sigmoid(self.click_head(h)),
            "scroll_dy": self.scroll_head(h),
            "key_logits": self.key_head(h),
            "text_logits": self.text_head(h),
            "hotkey_logits": self.hotkey_head(h),
        }


def read_rows(path: str | Path) -> List[Dict[str, Any]]:
    return load_jsonl(path)


def train_loop(split_dir: str | Path, out_dir: str | Path, no_images: bool = False,
               epochs: int = 5, batch_size: int = 32, lr: float = 1e-4, seed: int = 0) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    split_dir = Path(split_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = read_rows(split_dir / "train.jsonl")
    val_rows = read_rows(split_dir / "val.jsonl")
    if len(train_rows) == 0:
        raise ValueError("No training rows found.")

    task_tokens = []
    for r in train_rows:
        task_tokens.extend(tokenize(r.get("task", "") or ""))
    task_vocab = Vocab(task_tokens, min_freq=1)
    label_maps = build_label_maps(train_rows)

    train_ds = BCDataset(train_rows, label_maps, task_vocab, use_images=not no_images)
    val_ds = BCDataset(val_rows, label_maps, task_vocab, use_images=not no_images)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = BCPolicy(len(task_vocab), label_maps, use_images=not no_images).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr)

    with open(out_dir / "label_maps.json", "w", encoding="utf-8") as f:
        json.dump({
            "action_types": label_maps.idx_to_action_type,
            "keys": label_maps.idx_to_key,
            "texts": label_maps.idx_to_text,
            "hotkeys": label_maps.idx_to_hotkey,
            "task_vocab": task_vocab.itos,
        }, f, ensure_ascii=False)

    def run_epoch(loader: DataLoader, train: bool) -> Dict[str, float]:
        model.train(train)
        total_loss = 0.0
        total = 0
        action_type_correct = 0

        for batch in loader:
            image = batch["image"].to(device)
            task_ids = batch["task_ids"].to(device)
            task_mask = batch["task_mask"].to(device)
            action_type_idx = batch["action_type_idx"].to(device)
            click_xy = batch["click_xy"].to(device)
            scroll_dy = batch["scroll_dy"].to(device)
            key_idx = batch["key_idx"].to(device)
            text_idx = batch["text_idx"].to(device)
            hotkey_idx = batch["hotkey_idx"].to(device)

            out = model(image, task_ids, task_mask)

            loss = F.cross_entropy(out["action_type_logits"], action_type_idx)

            # conditional losses
            action_types = [label_maps.idx_to_action_type[i] for i in action_type_idx.detach().cpu().tolist()]
            for i, at in enumerate(action_types):
                if at == "mouse_click":
                    loss = loss + F.mse_loss(out["click_xy"][i], click_xy[i])
                elif at == "mouse_scroll":
                    loss = loss + F.mse_loss(out["scroll_dy"][i], scroll_dy[i])
                elif at == "press_key":
                    loss = loss + F.cross_entropy(out["key_logits"][i:i+1], key_idx[i:i+1])
                elif at == "type_text":
                    loss = loss + F.cross_entropy(out["text_logits"][i:i+1], text_idx[i:i+1])
                elif at == "hotkey":
                    loss = loss + F.cross_entropy(out["hotkey_logits"][i:i+1], hotkey_idx[i:i+1])

            if train:
                optim.zero_grad()
                loss.backward()
                optim.step()

            preds = out["action_type_logits"].argmax(dim=1)
            action_type_correct += (preds == action_type_idx).sum().item()
            bs = image.size(0)
            total_loss += loss.item() * bs
            total += bs

        return {
            "loss": total_loss / max(1, total),
            "action_type_acc": action_type_correct / max(1, total),
        }

    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(train_loader, train=True)
        val_metrics = run_epoch(val_loader, train=False) if len(val_ds) > 0 else {"loss": float("nan"), "action_type_acc": float("nan")}
        print(
            f"epoch {epoch:02d} | "
            f"train loss {train_metrics['loss']:.4f} acc {train_metrics['action_type_acc']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} acc {val_metrics['action_type_acc']:.4f}"
        )

        if len(val_ds) == 0 or val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"] if len(val_ds) > 0 else train_metrics["loss"]
            torch.save({"model": model.state_dict()}, out_dir / "best.pt")

    print(f"saved best checkpoint to {out_dir / 'best.pt'}")


# ----------------------------
# CLI
# ----------------------------

def cmd_build(args: argparse.Namespace) -> None:
    files = find_events_files(args.root)
    all_examples = []
    for f in files:
        ev = load_jsonl(f)
        examples = build_examples_from_events(ev, require_screenshot=not args.allow_missing_screenshots)
        all_examples.extend(examples)

    print(f"raw examples before cleaning: {len(all_examples)}")
    if args.clean:
        all_examples = clean_examples(
            all_examples,
            merge_text=not args.no_merge_text,
            drop_lone_modifiers=not args.keep_lone_modifiers,
        )
    print(f"examples after cleaning: {len(all_examples)}")
    write_jsonl(all_examples, args.output)
    print(f"wrote {args.output}")


def cmd_stats(args: argparse.Namespace) -> None:
    dataset_stats(args.input)


def cmd_split(args: argparse.Namespace) -> None:
    split_by_trajectory(args.input, args.out_dir, seed=args.seed,
                        train_frac=args.train_frac, val_frac=args.val_frac)


def cmd_train(args: argparse.Namespace) -> None:
    train_loop(args.split_dir, args.out_dir, no_images=args.no_images,
               epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build")
    p_build.add_argument("--root", type=str, required=True)
    p_build.add_argument("--output", type=str, required=True)
    p_build.add_argument("--allow_missing_screenshots", action="store_true")
    p_build.add_argument("--clean", action="store_true")
    p_build.add_argument("--no_merge_text", action="store_true")
    p_build.add_argument("--keep_lone_modifiers", action="store_true")
    p_build.set_defaults(func=cmd_build)

    p_stats = sub.add_parser("stats")
    p_stats.add_argument("--input", type=str, required=True)
    p_stats.set_defaults(func=cmd_stats)

    p_split = sub.add_parser("split")
    p_split.add_argument("--input", type=str, required=True)
    p_split.add_argument("--out_dir", type=str, required=True)
    p_split.add_argument("--seed", type=int, default=0)
    p_split.add_argument("--train_frac", type=float, default=0.8)
    p_split.add_argument("--val_frac", type=float, default=0.1)
    p_split.set_defaults(func=cmd_split)

    p_train = sub.add_parser("train")
    p_train.add_argument("--split_dir", type=str, required=True)
    p_train.add_argument("--out_dir", type=str, required=True)
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.add_argument("--batch_size", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--no_images", action="store_true")
    p_train.set_defaults(func=cmd_train)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()