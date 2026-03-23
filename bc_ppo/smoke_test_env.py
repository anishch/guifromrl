#!/usr/bin/env python3
"""
Smoke-test BrowserEnv: reset task 18, take 5–10 random actions, print reward/done/info.
Verifies screenshots save and no crashes.
Usage (from repo root): PYTHONPATH=. python -m bc_ppo.smoke_test_env
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

# Repo root on path
_BC_PPO = Path(__file__).resolve().parent
_REPO = _BC_PPO.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from bc_ppo.env import BrowserEnv, ACTION_CLICK, ACTION_SCROLL, ACTION_STOP


def random_action():
    """Random action: click, scroll, or stop (no TYPE in v1)."""
    action_type = random.choice([ACTION_CLICK, ACTION_SCROLL, ACTION_STOP])
    action = {
        "action_type": action_type,
        "click_xy": (random.random(), random.random()),
        "scroll": (random.uniform(-2, 2), random.uniform(-2, 2)),
    }
    return action


def main():
    screenshot_dir = _BC_PPO / "smoke_screenshots"
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    print(f"Screenshot dir: {screenshot_dir}")

    env = BrowserEnv(headless=False, screenshot_dir=screenshot_dir)
    try:
        print("Reset task 18...")
        state, info = env.reset("18")
        print(f"  raw_url: {info.get('raw_url', '')[:60]}...")
        print(f"  raw_title: {info.get('raw_title', '')[:50]}")
        assert state is not None and "input_ids" in state
        time.sleep(1.5)  # let page paint so first screenshot and window show content

        num_steps = random.randint(5, 10)
        print(f"\nTaking {num_steps} random steps...")
        for step in range(1, num_steps + 1):
            action = random_action()
            next_state, reward, done, info = env.step(action)
            print(
                f"  step {step}: reward={reward:.2f} done={done} "
                f"success_reason={info.get('success_reason')!r} invalid_action={info.get('invalid_action')!r}"
            )
            if done:
                break
            time.sleep(5)  # 5s between actions so you can watch

        # Check screenshots exist
        screenshots = list(screenshot_dir.glob("18_*_step_*.png"))
        print(f"\nScreenshots saved: {len(screenshots)} files")
        if screenshots:
            print(f"  e.g. {screenshots[0].name}")
        else:
            print("  (none yet if episode ended before step 1 screenshot)")

        print("\nSmoke test passed (no crash).")
    finally:
        env.close()


if __name__ == "__main__":
    main()
