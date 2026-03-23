#!/usr/bin/env python3
"""
Parse a trajectory JSONL file from your recorder into Behavior Cloning examples.

Assumptions:
- You are training on screenshots only, not DOM.
- Each supervised example is:
    (pre_action_screenshot, task_text) -> action
- There are N transitions and N+1 screenshots/states.
- Screenshot events include a `state_id`, which is the safest way to map them.

Output:
- A JSONL file where each line is one BC training example.

Example usage:
    python build_bc_dataset.py \
        --input /path/to/trajectory81/events.jsonl \
        --output /path/to/trajectory81/bc_examples.jsonl

Or for a whole directory of trajectories:
    python build_bc_dataset.py \
        --root /Users/anish/cs234-agentic-web/behavior_cloning/current_work/final_code \
        --output /Users/anish/cs234-agentic-web/behavior_cloning/current_work/final_code/all_bc_examples.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON on line {line_num} of {path}: {e}") from e
    return records


def normalize_key_name(key: str) -> str:
    """
    Normalizes common key strings a little.
    """
    mapping = {
        "Key.space": "space",
        "Key.shift": "shift",
        "Key.cmd": "cmd",
        "Key.ctrl": "ctrl",
        "Key.alt": "alt",
        "Key.enter": "enter",
        "backspace": "backspace",
        "enter": "enter",
    }
    return mapping.get(key, key)


def canonicalize_action(action: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keeps raw action, but adds a normalized version that is easier to train on later.
    """
    a_type = action.get("type")

    if a_type == "text_input":
        return {
            "action_type": "text_input",
            "text": action.get("text", ""),
            "raw": action,
        }

    if a_type == "key_down":
        return {
            "action_type": "key_down",
            "key": normalize_key_name(str(action.get("key", ""))),
            "key_kind": action.get("key_kind"),
            "raw": action,
        }

    if a_type == "mouse_click":
        return {
            "action_type": "mouse_click",
            "x": action.get("x"),
            "y": action.get("y"),
            "button": action.get("button"),
            "raw": action,
        }

    if a_type == "mouse_scroll":
        return {
            "action_type": "mouse_scroll",
            "dx": action.get("dx"),
            "dy": action.get("dy"),
            "raw": action,
        }

    return {
        "action_type": a_type or "unknown",
        "raw": action,
    }


def build_state_to_screenshot_map(
    events: List[Dict[str, Any]],
    prefer_scope: str = "full_screen",
) -> Dict[int, str]:
    """
    Build state_id -> screenshot_path from screenshot events.

    If multiple screenshots exist for the same state_id, prefer:
    - screenshots with matching scope
    - last one seen
    """
    state_to_shot: Dict[int, str] = {}
    fallback_state_to_shot: Dict[int, str] = {}

    for ev in events:
        if ev.get("type") != "screenshot":
            continue

        state_id = ev.get("state_id")
        path = ev.get("path")
        scope = ev.get("scope")

        if state_id is None or not path:
            continue

        fallback_state_to_shot[int(state_id)] = path

        if scope == prefer_scope:
            state_to_shot[int(state_id)] = path

    # Fill missing preferred shots with any shot for that state.
    for state_id, path in fallback_state_to_shot.items():
        state_to_shot.setdefault(state_id, path)

    return state_to_shot


def build_state_index(events: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    state_index: Dict[int, Dict[str, Any]] = {}
    for ev in events:
        if ev.get("type") == "state" and "state_id" in ev:
            state_index[int(ev["state_id"])] = ev
    return state_index


def extract_session_metadata(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    for ev in events:
        if ev.get("type") == "session_start":
            return {
                "task": ev.get("task"),
                "initial_url": ev.get("url"),
                "trajectory_dir": ev.get("trajectory_dir"),
                "session_start_t_wall": ev.get("t_wall"),
            }
    return {
        "task": None,
        "initial_url": None,
        "trajectory_dir": None,
        "session_start_t_wall": None,
    }


def extract_transitions(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    transitions = [ev for ev in events if ev.get("type") == "transition"]
    transitions.sort(key=lambda x: x.get("transition_id", 10**18))
    return transitions


def make_bc_examples(
    events: List[Dict[str, Any]],
    require_screenshot: bool = True,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Returns:
        examples, warnings
    """
    warnings: List[str] = []
    meta = extract_session_metadata(events)
    state_index = build_state_index(events)
    state_to_shot = build_state_to_screenshot_map(events)
    transitions = extract_transitions(events)

    examples: List[Dict[str, Any]] = []

    for tr in transitions:
        transition_id = tr.get("transition_id")
        state_before_id = tr.get("state_before_id")
        state_after_id = tr.get("state_after_id")
        action = tr.get("action", {})

        if state_before_id is None or state_after_id is None:
            warnings.append(
                f"Skipping transition {transition_id}: missing state_before_id/state_after_id."
            )
            continue

        state_before_id = int(state_before_id)
        state_after_id = int(state_after_id)

        pre_image = state_to_shot.get(state_before_id)
        post_image = state_to_shot.get(state_after_id)

        if require_screenshot and pre_image is None:
            warnings.append(
                f"Skipping transition {transition_id}: no screenshot found for state_before_id={state_before_id}."
            )
            continue

        example = {
            "trajectory_dir": meta.get("trajectory_dir"),
            "task": meta.get("task"),
            "transition_id": transition_id,
            "state_before_id": state_before_id,
            "state_after_id": state_after_id,
            "image_path": pre_image,          # main BC input
            "next_image_path": post_image,    # optional/debugging/future use
            "action": canonicalize_action(action),
            "raw_action": action,
            "timestamp_t": tr.get("t"),
            "timestamp_t_wall": tr.get("t_wall"),
            "state_before_same_as_previous": state_index.get(state_before_id, {}).get("same_as_previous"),
            "state_after_same_as_previous": state_index.get(state_after_id, {}).get("same_as_previous"),
        }

        examples.append(example)

    return examples, warnings


def write_jsonl(records: Iterable[Dict[str, Any]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def find_events_files(root: str | Path) -> List[Path]:
    root = Path(root)
    matches: List[Path] = []

    for p in root.rglob("*.jsonl"):
        if p.name == "events.jsonl":
            matches.append(p)

    return sorted(matches)


def process_single_file(input_path: str | Path, output_path: str | Path) -> None:
    events = load_jsonl(input_path)
    examples, warnings = make_bc_examples(events)

    write_jsonl(examples, output_path)

    print(f"[ok] Wrote {len(examples)} BC examples to {output_path}")
    if warnings:
        print(f"[warn] {len(warnings)} warnings")
        for w in warnings[:20]:
            print("  -", w)
        if len(warnings) > 20:
            print(f"  ... and {len(warnings) - 20} more")


def process_root_dir(root: str | Path, output_path: str | Path) -> None:
    events_files = find_events_files(root)
    if not events_files:
        raise FileNotFoundError(f"No events.jsonl files found under {root}")

    all_examples: List[Dict[str, Any]] = []
    total_warnings = 0

    for events_path in events_files:
        events = load_jsonl(events_path)
        examples, warnings = make_bc_examples(events)
        all_examples.extend(examples)
        total_warnings += len(warnings)

        print(f"[ok] {events_path}: {len(examples)} examples, {len(warnings)} warnings")

    write_jsonl(all_examples, output_path)
    print(f"\n[done] Wrote {len(all_examples)} total BC examples to {output_path}")
    print(f"[done] Total warnings: {total_warnings}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None, help="Path to one events.jsonl file")
    parser.add_argument("--root", type=str, default=None, help="Root directory containing trajectory folders")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL path")
    args = parser.parse_args()

    if bool(args.input) == bool(args.root):
        raise ValueError("Provide exactly one of --input or --root")

    if args.input:
        process_single_file(args.input, args.output)
    else:
        process_root_dir(args.root, args.output)


if __name__ == "__main__":
    main()