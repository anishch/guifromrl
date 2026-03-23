#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Shared utilities
# ============================================================

def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON in {path} line {i}: {e}") from e
    return rows


def write_jsonl(rows: List[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class Vocab:
    def __init__(self, tokens: List[str], min_freq: int = 1):
        c = Counter(tokens)
        self.itos = ["<pad>", "<unk>"] + [t for t, n in c.items() if n >= min_freq]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode(self, toks: List[str]) -> List[int]:
        return [self.stoi.get(t, 1) for t in toks]

    def __len__(self) -> int:
        return len(self.itos)


# ============================================================
# Task family heuristics
# ============================================================

def infer_task_family(task: str) -> str:
    t = (task or "").lower()

    if "google" in t and "search" in t:
        return "google_search"
    if "youtube" in t and "play" in t:
        return "youtube_play"
    if "outlook" in t or "send an email" in t or "email to" in t:
        return "outlook_email"
    if "weather" in t:
        return "weather"
    if "amazon" in t and "cart" in t:
        return "shopping_cart"
    if "linkedin" in t or "instagram" in t:
        return "social_media"
    if "facetime" in t:
        return "facetime"
    if "imessage" in t or "text " in t:
        return "messaging"
    if "microsoft word" in t or "write" in t:
        return "document_edit"
    return "other"


def canonical_task_prefix(task: str) -> str:
    t = (task or "").strip().lower()

    patterns = [
        r"^search google for ",
        r"^play .* on youtube$",
        r"^play .* on youtube music$",
        r"^open the outlook app and send an email to ",
        r"^pull up the weather in ",
        r"^open microsoft word and write ",
        r"^add a .* random item to cart on ",
        r"^open the website of the .* establishment in ",
    ]
    for p in patterns:
        if re.match(p, t):
            return p
    return infer_task_family(task)


def extract_entities(task: str) -> List[str]:
    """
    Very rough entity extraction for holdout splits.
    """
    t = (task or "").strip()

    entities = set()

    quoted = re.findall(r"'([^']+)'", t)
    quoted += re.findall(r'"([^"]+)"', t)
    for q in quoted:
        q = q.strip().lower()
        if q:
            entities.add(q)

    words = tokenize(t)
    stop = {
        "search", "google", "for", "best", "near", "play", "on", "youtube",
        "open", "the", "app", "and", "send", "an", "email", "to", "with",
        "subject", "body", "weather", "in", "write", "random", "item", "cart",
        "website", "of", "establishment", "microsoft", "word"
    }
    for w in words:
        if w not in stop and len(w) > 2:
            entities.add(w)

    return sorted(entities)


# ============================================================
# Dataset analysis
# ============================================================

def cmd_analyze(args: argparse.Namespace) -> None:
    rows = load_jsonl(args.input)

    action_counter = Counter()
    family_counter = Counter()
    family_action_counter = defaultdict(Counter)
    trajs = set()

    for r in rows:
        trajs.add(r.get("trajectory_dir"))
        fam = infer_task_family(r.get("task", ""))
        act = r.get("action", {}).get("action_type", "unknown")
        family_counter[fam] += 1
        action_counter[act] += 1
        family_action_counter[fam][act] += 1

    print(f"rows: {len(rows)}")
    print(f"trajectories: {len(trajs)}")
    print("\naction counts:")
    for k, v in action_counter.most_common():
        print(f"  {k:>15}: {v}")

    print("\ntask family counts:")
    for k, v in family_counter.most_common():
        print(f"  {k:>15}: {v}")

    print("\nfamily -> top actions:")
    for fam, ctr in sorted(family_action_counter.items()):
        top = ", ".join(f"{k}:{v}" for k, v in ctr.most_common(5))
        print(f"  {fam:>15}: {top}")


# ============================================================
# Majority baseline
# ============================================================

def cmd_majority_baseline(args: argparse.Namespace) -> None:
    train_rows = load_jsonl(args.train)
    val_rows = load_jsonl(args.val)

    global_majority = Counter(r["action"]["action_type"] for r in train_rows).most_common(1)[0][0]
    global_acc = sum(r["action"]["action_type"] == global_majority for r in val_rows) / max(1, len(val_rows))

    by_family = defaultdict(list)
    for r in train_rows:
        by_family[infer_task_family(r.get("task", ""))].append(r)

    family_majority = {}
    for fam, items in by_family.items():
        family_majority[fam] = Counter(r["action"]["action_type"] for r in items).most_common(1)[0][0]

    family_acc_numer = 0
    for r in val_rows:
        fam = infer_task_family(r.get("task", ""))
        pred = family_majority.get(fam, global_majority)
        family_acc_numer += int(pred == r["action"]["action_type"])
    family_acc = family_acc_numer / max(1, len(val_rows))

    print(f"global majority action: {global_majority}")
    print(f"global-majority val accuracy: {global_acc:.4f}")
    print(f"family-majority val accuracy: {family_acc:.4f}")
    print("\nfamily majorities:")
    for fam, maj in sorted(family_majority.items()):
        print(f"  {fam:>15}: {maj}")


# ============================================================
# Filtering
# ============================================================

def cmd_filter_family(args: argparse.Namespace) -> None:
    rows = load_jsonl(args.input)
    keep = set(args.families)
    out = [r for r in rows if infer_task_family(r.get("task", "")) in keep]
    write_jsonl(out, args.output)
    print(f"kept {len(out)} rows from families: {sorted(keep)}")
    print(f"wrote {args.output}")


# ============================================================
# Splits
# ============================================================

def split_rows_by_group(rows: List[Dict[str, Any]], key_fn, seed: int, train_frac: float, val_frac: float):
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n = len(group_keys)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))

    train_keys = set(group_keys[:n_train])
    val_keys = set(group_keys[n_train:n_train + n_val])
    test_keys = set(group_keys[n_train + n_val:])

    train_rows, val_rows, test_rows = [], [], []
    for k, items in groups.items():
        if k in train_keys:
            train_rows.extend(items)
        elif k in val_keys:
            val_rows.extend(items)
        else:
            test_rows.extend(items)

    return train_rows, val_rows, test_rows, train_keys, val_keys, test_keys


def write_split(out_dir: str | Path, train_rows, val_rows, test_rows) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(train_rows, out_dir / "train.jsonl")
    write_jsonl(val_rows, out_dir / "val.jsonl")
    write_jsonl(test_rows, out_dir / "test.jsonl")


def cmd_split_by_family(args: argparse.Namespace) -> None:
    rows = load_jsonl(args.input)
    train_rows, val_rows, test_rows, train_keys, val_keys, test_keys = split_rows_by_group(
        rows,
        key_fn=lambda r: infer_task_family(r.get("task", "")),
        seed=args.seed,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
    )
    write_split(args.out_dir, train_rows, val_rows, test_rows)
    print(f"train families: {sorted(train_keys)}")
    print(f"val families:   {sorted(val_keys)}")
    print(f"test families:  {sorted(test_keys)}")
    print(f"train rows: {len(train_rows)}")
    print(f"val rows:   {len(val_rows)}")
    print(f"test rows:  {len(test_rows)}")


def cmd_split_by_prefix(args: argparse.Namespace) -> None:
    rows = load_jsonl(args.input)
    train_rows, val_rows, test_rows, train_keys, val_keys, test_keys = split_rows_by_group(
        rows,
        key_fn=lambda r: canonical_task_prefix(r.get("task", "")),
        seed=args.seed,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
    )
    write_split(args.out_dir, train_rows, val_rows, test_rows)
    print(f"train prefixes: {sorted(train_keys)}")
    print(f"val prefixes:   {sorted(val_keys)}")
    print(f"test prefixes:  {sorted(test_keys)}")
    print(f"train rows: {len(train_rows)}")
    print(f"val rows:   {len(val_rows)}")
    print(f"test rows:  {len(test_rows)}")


def cmd_split_holdout_entity(args: argparse.Namespace) -> None:
    rows = load_jsonl(args.input)

    entity_to_rows = defaultdict(list)
    for r in rows:
        ents = extract_entities(r.get("task", ""))
        for e in ents:
            entity_to_rows[e].append(r)

    entities = sorted(entity_to_rows.keys())
    rng = random.Random(args.seed)
    rng.shuffle(entities)

    n_val = max(1, int(round(len(entities) * args.val_entity_frac)))
    val_entities = set(entities[:n_val])

    train_rows, val_rows = [], []
    for r in rows:
        ents = set(extract_entities(r.get("task", "")))
        if ents & val_entities:
            val_rows.append(r)
        else:
            train_rows.append(r)

    test_rows = []
    write_split(args.out_dir, train_rows, val_rows, test_rows)

    print(f"held-out entities ({len(val_entities)}): {sorted(list(val_entities))[:50]}")
    print(f"train rows: {len(train_rows)}")
    print(f"val rows:   {len(val_rows)}")


# ============================================================
# Lightweight text-only eval model
# ============================================================

class SimpleTextOnlyDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], vocab: Vocab, action_types: List[str]):
        self.rows = rows
        self.vocab = vocab
        self.action_types = action_types
        self.action_to_idx = {a: i for i, a in enumerate(action_types)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        ids = self.vocab.encode(tokenize(r.get("task", "")))
        if not ids:
            ids = [1]
        y = self.action_to_idx[r["action"]["action_type"]]
        return {
            "task_ids": torch.tensor(ids, dtype=torch.long),
            "y": torch.tensor(y, dtype=torch.long),
            "row": r,
        }


def collate_text(batch):
    max_len = max(len(b["task_ids"]) for b in batch)
    ids, mask, ys, rows = [], [], [], []
    for b in batch:
        cur = b["task_ids"]
        pad = max_len - len(cur)
        ids.append(F.pad(cur, (0, pad), value=0))
        mask.append(torch.tensor([1] * len(cur) + [0] * pad, dtype=torch.float32))
        ys.append(b["y"])
        rows.append(b["row"])
    return {
        "task_ids": torch.stack(ids),
        "task_mask": torch.stack(mask),
        "y": torch.stack(ys),
        "rows": rows,
    }


class TaskEncoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, out_dim: int = 128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.proj = nn.Linear(emb_dim, out_dim)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        mask = mask.unsqueeze(-1)
        summed = (x * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return self.proj(summed / denom)


class TextOnlyActionTypeModel(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int):
        super().__init__()
        self.enc = TaskEncoder(vocab_size, 128, 128)
        self.head = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, task_ids: torch.Tensor, task_mask: torch.Tensor):
        return self.head(self.enc(task_ids, task_mask))


def evaluate_action_type_checkpoint(split_dir: str | Path, ckpt_path: str | Path, batch_size: int = 64):
    split_dir = Path(split_dir)
    train_rows = load_jsonl(split_dir / "train.jsonl")
    val_rows = load_jsonl(split_dir / "val.jsonl")

    task_tokens = []
    for r in train_rows:
        task_tokens.extend(tokenize(r.get("task", "")))
    vocab = Vocab(task_tokens, min_freq=1)

    action_types = sorted({r["action"]["action_type"] for r in train_rows})

    ds = SimpleTextOnlyDataset(val_rows, vocab, action_types)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_text)

    model = TextOnlyActionTypeModel(len(vocab), len(action_types))
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    idx_to_action = action_types
    confusion = [[0 for _ in idx_to_action] for _ in idx_to_action]
    mistakes = []

    with torch.no_grad():
        for batch in dl:
            logits = model(batch["task_ids"], batch["task_mask"])
            pred = logits.argmax(dim=1)
            true = batch["y"]

            for i in range(len(pred)):
                p = int(pred[i])
                t = int(true[i])
                confusion[t][p] += 1
                if p != t:
                    row = batch["rows"][i]
                    mistakes.append({
                        "task": row.get("task"),
                        "true_action_type": idx_to_action[t],
                        "pred_action_type": idx_to_action[p],
                        "trajectory_dir": row.get("trajectory_dir"),
                        "transition_id": row.get("transition_id"),
                    })

    return idx_to_action, confusion, mistakes


def cmd_confusion_text_only(args: argparse.Namespace) -> None:
    idx_to_action, confusion, mistakes = evaluate_action_type_checkpoint(
        args.split_dir, args.ckpt, batch_size=args.batch_size
    )

    print("confusion matrix (rows=true, cols=pred):")
    print(",".join(["true\\pred"] + idx_to_action))
    for i, row in enumerate(confusion):
        print(",".join([idx_to_action[i]] + [str(x) for x in row]))

    if args.errors_out:
        write_jsonl(mistakes[:args.max_errors], args.errors_out)
        print(f"\nwrote {min(len(mistakes), args.max_errors)} mistakes to {args.errors_out}")
    else:
        print("\nexample mistakes:")
        for m in mistakes[:args.max_errors]:
            print(json.dumps(m, ensure_ascii=False))


# ============================================================
# CLI
# ============================================================

def build_parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("analyze")
    s.add_argument("--input", required=True)
    s.set_defaults(func=cmd_analyze)

    s = sub.add_parser("majority_baseline")
    s.add_argument("--train", required=True)
    s.add_argument("--val", required=True)
    s.set_defaults(func=cmd_majority_baseline)

    s = sub.add_parser("filter_family")
    s.add_argument("--input", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--families", nargs="+", required=True)
    s.set_defaults(func=cmd_filter_family)

    s = sub.add_parser("split_by_family")
    s.add_argument("--input", required=True)
    s.add_argument("--out_dir", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--train_frac", type=float, default=0.8)
    s.add_argument("--val_frac", type=float, default=0.1)
    s.set_defaults(func=cmd_split_by_family)

    s = sub.add_parser("split_by_prefix")
    s.add_argument("--input", required=True)
    s.add_argument("--out_dir", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--train_frac", type=float, default=0.8)
    s.add_argument("--val_frac", type=float, default=0.1)
    s.set_defaults(func=cmd_split_by_prefix)

    s = sub.add_parser("split_holdout_entity")
    s.add_argument("--input", required=True)
    s.add_argument("--out_dir", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--val_entity_frac", type=float, default=0.2)
    s.set_defaults(func=cmd_split_holdout_entity)

    s = sub.add_parser("confusion_text_only")
    s.add_argument("--split_dir", required=True)
    s.add_argument("--ckpt", required=True)
    s.add_argument("--batch_size", type=int, default=64)
    s.add_argument("--max_errors", type=int, default=100)
    s.add_argument("--errors_out", default=None)
    s.set_defaults(func=cmd_confusion_text_only)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()