#!/usr/bin/env python3
"""
LLM ranker: given two trajectories, ask the LLM to rank which is better, worse, or equivalent.

Output: one of "better", "worse", "equivalent" (relative to the first trajectory).
Used to build preference pairs for DPO / preference-based PPO.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

# Optional: use openai or other API for LLM
try:
    import openai
except ImportError:
    openai = None


Preference = Literal["better", "worse", "equivalent"]


def trajectory_to_summary(trajectory: List[Dict[str, Any]], task: Optional[str] = None, max_steps: int = 20) -> str:
    """
    Summarize a trajectory (list of state/action or transition records) for the LLM.
    """
    parts = []
    if task:
        parts.append(f"Task: {task}")
    for i, step in enumerate(trajectory[:max_steps]):
        if isinstance(step, dict):
            action = step.get("action") or step
            atype = action.get("type", "unknown")
            if atype == "mouse_click":
                parts.append(f"  Step {i+1}: click at ({action.get('x')}, {action.get('y')})")
            elif atype == "mouse_scroll":
                parts.append(f"  Step {i+1}: scroll (dx={action.get('dx')}, dy={action.get('dy')})")
            elif atype in ("text_input", "key_down"):
                parts.append(f"  Step {i+1}: type/key {action.get('text') or action.get('key')!r}")
            else:
                parts.append(f"  Step {i+1}: {atype}")
        else:
            parts.append(f"  Step {i+1}: {step}")
    if len(trajectory) > max_steps:
        parts.append(f"  ... ({len(trajectory) - max_steps} more steps)")
    return "\n".join(parts)


def rank_with_llm(
    trajectory_a: List[Dict[str, Any]],
    trajectory_b: List[Dict[str, Any]],
    task: Optional[str] = None,
    *,
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
) -> Preference:
    """
    Call LLM to compare two trajectories. Returns "better" if B is better than A,
    "worse" if B is worse than A, "equivalent" if they are equivalent.
    """
    summary_a = trajectory_to_summary(trajectory_a, task=task)
    summary_b = trajectory_to_summary(trajectory_b, task=task)

    prompt = f"""You are comparing two browser interaction trajectories for the same task.
Task: {task or "Unspecified"}

Trajectory A:
{summary_a}

Trajectory B:
{summary_b}

Which trajectory is better at accomplishing the task? Consider success, efficiency (fewer steps), and correctness.
Reply with exactly one word: better (if B is better than A), worse (if B is worse than A), or equivalent (if they are roughly the same)."""

    if openai is None:
        # No API: return placeholder
        return "equivalent"

    client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10,
    )
    text = (resp.choices[0].message.content or "").strip().lower()
    if "better" in text:
        return "better"
    if "worse" in text:
        return "worse"
    return "equivalent"


def load_trajectory_from_events(path: Path) -> Tuple[Optional[str], List[Dict]]:
    """Load (task, list of transitions) from events.jsonl."""
    events = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    task = None
    transitions = []
    for evt in events:
        if evt.get("type") == "session_start" and "task" in evt:
            task = evt["task"]
        if evt.get("type") == "transition":
            transitions.append(evt)
    return task, transitions


def main():
    parser = argparse.ArgumentParser(description="Rank two trajectories with LLM")
    parser.add_argument("--trajectory-a", type=Path, required=True, help="Path to events.jsonl for trajectory A")
    parser.add_argument("--trajectory-b", type=Path, required=True, help="Path to events.jsonl for trajectory B")
    parser.add_argument("--task", type=str, default=None, help="Override task description")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--output", type=Path, default=None, help="Write result JSON here")
    args = parser.parse_args()

    task_a, trans_a = load_trajectory_from_events(args.trajectory_a)
    task_b, trans_b = load_trajectory_from_events(args.trajectory_b)
    task = args.task or task_a or task_b

    # Represent each trajectory as list of transitions (for summary we use action)
    traj_a = [t.get("action", t) for t in trans_a]
    traj_b = [t.get("action", t) for t in trans_b]

    preference = rank_with_llm(traj_a, traj_b, task=task, model=args.model)
    result = {
        "trajectory_a": args.trajectory_a.name,
        "trajectory_b": args.trajectory_b.name,
        "task": task,
        "preference": preference,
    }
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
