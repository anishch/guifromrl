"""
BrowserEnv: live browser environment for PPO.
reset(task_id, variant_id) -> state; step(action) -> next_state, reward, done, info.
New context per episode; termination and reward follow env_design.md and reward spec.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from action_predictor import PolicyConfig
from compact_dom import compact_dom_from_snapshot
from baseline.run_in_browser import capture_snapshot
from playwright.sync_api import Error as PlaywrightError

from bc_ppo.rewards import is_offsite, compute_step_reward
from bc_ppo.checkers import check_success, check_progress_rules
from bc_ppo.tasks_loader import load_tasks, get_task

# Action type enum (match action_predictor)
ACTION_CLICK = 0
ACTION_TYPE = 1
ACTION_SCROLL = 2
ACTION_STOP = 3

# Invalid action thresholds
SCROLL_DELTA_THRESHOLD = 5.0   # pixels; below this is no-op scroll
CLICK_VIEWPORT_TOLERANCE = 0.0  # click_xy must be in [0, 1]

# Wait after action for page to settle (ms)
WAIT_AFTER_ACTION_MS = 500


def _tokenize_instruction(instruction: str, vocab_size: int, max_len: int) -> np.ndarray:
    """Same logic as baseline.dataset for policy input."""
    words = instruction.strip().lower().split()
    ids = []
    for w in words:
        h = hash(w) % (vocab_size - 1)
        ids.append(h + 1)
    if len(ids) > max_len:
        ids = ids[:max_len]
    pad = max_len - len(ids)
    return np.array(ids + [0] * pad, dtype=np.int64)


def _state_from_snapshot(
    snapshot: Dict[str, Any],
    instruction: str,
    config: PolicyConfig,
) -> Dict[str, torch.Tensor]:
    """Build policy state dict from snapshot (no device; env uses cpu)."""
    dom_vec = compact_dom_from_snapshot(
        snapshot, dom_input_dim=config.dom_input_dim
    )
    dom_features = torch.from_numpy(dom_vec).float().unsqueeze(0)
    image = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    input_ids = torch.from_numpy(
        _tokenize_instruction(instruction, config.vocab_size, config.text_max_len)
    ).long().unsqueeze(0)
    attention_mask = (input_ids != 0).long()
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "image": image,
        "dom_features": dom_features,
    }


def _point_in_bbox(x: float, y: float, bbox: Dict[str, Any]) -> bool:
    bx = bbox.get("x", 0)
    by = bbox.get("y", 0)
    w = bbox.get("width", 0)
    h = bbox.get("height", 0)
    return bx <= x <= bx + w and by <= y <= by + h


def _check_invalid_click(
    click_xy: Tuple[float, float],
    viewport_w: int,
    viewport_h: int,
    snapshot: Dict[str, Any],
) -> Optional[str]:
    """
    Returns invalid reason string or None if valid.
    Invalid: outside viewport; or click not inside any visible element (hidden/detached area).
    """
    x_norm, y_norm = click_xy
    if not (0 <= x_norm <= 1 and 0 <= y_norm <= 1):
        return "click_outside_viewport"
    x = x_norm * viewport_w
    y = y_norm * viewport_h
    for el in snapshot.get("elements") or []:
        bbox = el.get("bbox") or {}
        if _point_in_bbox(x, y, bbox):
            return None
    return "click_hidden_or_detached"


def _check_invalid_scroll(dx: float, dy: float) -> Optional[str]:
    if abs(dx) < SCROLL_DELTA_THRESHOLD and abs(dy) < SCROLL_DELTA_THRESHOLD:
        return "tiny_scroll"
    return None


class BrowserEnv:
    """
    Live browser environment. Use reset() then step() until done.
    New context (and page) per reset to avoid cookie/session leakage.
    """

    def __init__(
        self,
        tasks_path: Optional[Path] = None,
        headless: bool = True,
        screenshot_dir: Optional[Path] = None,
        policy_config: Optional[PolicyConfig] = None,
        wait_after_action_ms: int = WAIT_AFTER_ACTION_MS,
    ):
        self.tasks_path = tasks_path or Path(__file__).resolve().parent / "tasks.yaml"
        self.headless = headless
        self.screenshot_dir = screenshot_dir
        self.config = policy_config or PolicyConfig(use_dom=True)
        self.wait_after_action_ms = wait_after_action_ms

        self._tasks = load_tasks(self.tasks_path)
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._task: Optional[Dict[str, Any]] = None
        self._step_count = 0
        self._bonus_1_given = False
        self._bonus_2_given = False
        self._last_snapshot: Optional[Dict[str, Any]] = None
        self._current_state: Optional[Dict[str, torch.Tensor]] = None  # obs at start of step (for PPO trajectory)
        self._trajectory: List[Dict[str, Any]] = []  # each: obs, action, reward, done (logprob/value added by trainer)
        self._episode_id = 0
        self._current_task_id: Optional[str] = None

    def _get_browser(self):
        if self._browser is None:
            from playwright.sync_api import sync_playwright
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(headless=self.headless)
        return self._browser

    def _close_context(self):
        if self._context:
            try:
                self._context.close()
            except Exception:
                pass
            self._context = None
            self._page = None

    def _capture_state(self) -> Dict[str, Any]:
        """Capture snapshot, add body_text, return state dict for policy. Retries on navigation race."""
        last_err = None
        for _ in range(5):
            try:
                snapshot = capture_snapshot(self._page)
                try:
                    snapshot["body_text"] = self._page.evaluate(
                        "() => document.body ? document.body.innerText : ''"
                    ) or ""
                except Exception:
                    snapshot["body_text"] = ""
                self._last_snapshot = snapshot
                instruction = (self._task or {}).get("instruction", "Complete the task")
                return _state_from_snapshot(snapshot, instruction, self.config)
            except PlaywrightError as e:
                last_err = e
                if "Execution context was destroyed" in str(e):
                    time.sleep(0.3)
                    continue
                raise
        raise last_err

    def _wait_for_settle(self):
        """Wait for navigation/load state so capture_snapshot has a valid execution context."""
        if not self._page:
            return
        try:
            self._page.wait_for_load_state("domcontentloaded", timeout=self.wait_after_action_ms)
        except Exception:
            pass
        try:
            self._page.wait_for_load_state("networkidle", timeout=1000)
        except Exception:
            pass
        time.sleep(0.2)

    def _log_screenshot(self, step: int):
        """Take screenshot 5s after the action so the page has time to settle."""
        if not self.screenshot_dir or not self._page:
            return
        time.sleep(5.0)
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        task_id = self._current_task_id or "unknown"
        path = self.screenshot_dir / f"{task_id}_{self._episode_id}_step_{step:04d}.png"
        try:
            self._page.screenshot(path=path)
        except Exception:
            pass

    def reset(
        self,
        task_id: str,
        variant_id: int = 0,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """
        Start new episode. New context and page; goto start_url.
        Returns (state, info). info has raw url, title, snapshot_meta.
        """
        self._close_context()
        self._task = get_task(self._tasks, task_id, variant_id)
        if not self._task:
            raise ValueError(f"Unknown task_id: {task_id}")

        browser = self._get_browser()
        self._context = browser.new_context(viewport={"width": 1440, "height": 900})
        self._page = self._context.new_page()
        start_url = self._task.get("start_url", "https://example.com")
        self._page.goto(start_url, wait_until="domcontentloaded", timeout=15000)
        self._step_count = 0
        self._bonus_1_given = False
        self._bonus_2_given = False
        self._trajectory = []
        self._episode_id += 1
        self._current_task_id = task_id

        state = self._capture_state()
        self._current_state = state
        meta = (self._last_snapshot or {}).get("meta") or {}
        info = {
            "raw_url": meta.get("url", ""),
            "raw_title": meta.get("title", ""),
            "success_reason": None,
            "timeout": False,
            "invalid_action": False,
            "snapshot_meta": meta,
        }
        self._log_screenshot(0)
        return state, info

    def step(
        self,
        action: Dict[str, Any],
    ) -> Tuple[Dict[str, torch.Tensor], float, bool, Dict[str, Any]]:
        """
        action: dict with action_type (0=click, 1=type, 2=scroll, 3=stop),
                click_xy (tuple or tensor [nx, ny] normalized 0-1),
                scroll (tuple or tensor [dx, dy]).
        Returns (next_state, reward, done, info).
        Termination precedence: success -> offsite -> stop -> timeout -> continue.
        Invalid actions (including TYPE in v1) add penalty but do not terminate.
        """
        obs = self._current_state  # for PPO trajectory; trainer adds logprob, value
        invalid_reason: Optional[str] = None
        meta = (self._last_snapshot or {}).get("meta") or {}
        vw = max(1, meta.get("viewport", {}).get("w", 1440))
        vh = max(1, meta.get("viewport", {}).get("h", 900))

        action_type = int(action.get("action_type", 0))
        if isinstance(action_type, torch.Tensor):
            action_type = action_type.item()

        # PPO v1: TYPE is not allowed; treat as invalid to avoid policy spamming type
        if action_type == ACTION_TYPE:
            invalid_reason = "type_not_allowed"

        # Normalize click_xy and scroll from tensors if needed (policy may output [1, 2])
        click_xy = (0.0, 0.0)
        if "click_xy" in action:
            c = action["click_xy"]
            if isinstance(c, torch.Tensor):
                c = c.flatten()
                click_xy = (c[0].item(), c[1].item() if c.numel() >= 2 else 0.0)
            else:
                click_xy = (float(c[0]), float(c[1]))
        scroll_dx, scroll_dy = 0.0, 0.0
        if "scroll" in action:
            s = action["scroll"]
            if isinstance(s, torch.Tensor):
                s = s.flatten()
                scroll_dx = s[0].item() if s.numel() >= 1 else 0.0
                scroll_dy = s[1].item() if s.numel() >= 2 else 0.0
            else:
                scroll_dx, scroll_dy = float(s[0]), float(s[1])
        scroll_dx *= 100.0
        scroll_dy *= 100.0

        # Check invalid before execute (viewport, tiny scroll); skip if already invalid (e.g. TYPE)
        if invalid_reason is None and action_type == ACTION_CLICK:
            invalid_reason = _check_invalid_click(click_xy, vw, vh, self._last_snapshot or {})
        elif invalid_reason is None and action_type == ACTION_SCROLL:
            invalid_reason = _check_invalid_scroll(scroll_dx, scroll_dy)

        nav_timeout = False
        try:
            if action_type == ACTION_CLICK:
                x = click_xy[0] * vw
                y = click_xy[1] * vh
                self._page.mouse.click(x, y)
            elif action_type == ACTION_SCROLL:
                self._page.mouse.wheel(scroll_dx, scroll_dy)
            # STOP and TYPE: no browser action (TYPE is invalid in v1)
        except Exception as e:
            if "timeout" in str(e).lower() or "Timeout" in str(type(e).__name__):
                nav_timeout = True
                if invalid_reason is None:
                    invalid_reason = "navigation_timeout"
            else:
                raise

        self._wait_for_settle()
        next_state = self._capture_state()
        self._step_count += 1

        snapshot = self._last_snapshot or {}
        task = self._task or {}
        success = check_success(snapshot, task)
        # Do not award progress bonuses on the step that succeeds (progress_2 ≈ success for 18/19)
        p1, p2 = check_progress_rules(snapshot, task)
        give_p1 = not success and p1 and not self._bonus_1_given
        give_p2 = not success and p2 and not self._bonus_2_given
        if give_p1:
            self._bonus_1_given = True
        if give_p2:
            self._bonus_2_given = True

        allowed = task.get("allowed_domains") or []
        url = (snapshot.get("meta") or {}).get("url", "")
        offsite = is_offsite(url, allowed)
        max_steps = int(task.get("max_steps", 50))
        timeout = self._step_count >= max_steps

        # Single reward computation via rewards.compute_step_reward
        reward = compute_step_reward(
            invalid_applied=bool(invalid_reason),
            progress_bonus_1=give_p1,
            progress_bonus_2=give_p2,
            success=False,  # set per branch below
            offsite=False,
        )

        info = {
            "raw_url": (snapshot.get("meta") or {}).get("url", ""),
            "raw_title": (snapshot.get("meta") or {}).get("title", ""),
            "success_reason": None,
            "timeout": False,
            "invalid_action": invalid_reason,
            "snapshot_meta": snapshot.get("meta"),
        }

        def _reward_breakdown(add_success: bool = False, add_offsite: bool = False) -> dict:
            """Per-step reward component counts (0 or 1) for logging."""
            return {
                "success_bonus": 1 if add_success else 0,
                "progress_1": 1 if give_p1 else 0,
                "progress_2": 1 if give_p2 else 0,
                "invalid_penalty": 1 if invalid_reason else 0,
                "offsite_penalty": 1 if add_offsite else 0,
            }

        def _append_and_return(done: bool, success_reason: str, add_success: bool = False, add_offsite: bool = False):
            r = reward  # default: already has step_penalty + invalid + progress
            info["reward_breakdown"] = _reward_breakdown(add_success=add_success, add_offsite=add_offsite)
            if add_success:
                r = compute_step_reward(
                    invalid_applied=bool(invalid_reason),
                    progress_bonus_1=give_p1,
                    progress_bonus_2=give_p2,
                    success=True,
                    offsite=False,
                )
            elif add_offsite:
                r = compute_step_reward(
                    invalid_applied=bool(invalid_reason),
                    progress_bonus_1=give_p1,
                    progress_bonus_2=give_p2,
                    success=False,
                    offsite=True,
                )
            info["success_reason"] = success_reason
            if success_reason == "timeout":
                info["timeout"] = True
            self._trajectory.append({"obs": obs, "action": action, "reward": r, "done": done})
            info["trajectory"] = self._trajectory
            self._current_state = next_state
            return next_state, r, done, info

        # 4. Success
        if success:
            return _append_and_return(True, "success", add_success=True)

        # 5. Offsite (before stop so agent cannot avoid penalty by stopping after going offsite)
        if offsite:
            return _append_and_return(True, "offsite", add_offsite=True)

        # 6. Stop
        if action_type == ACTION_STOP:
            return _append_and_return(True, "stop")

        # 7. Timeout
        if timeout:
            return _append_and_return(True, "timeout")

        # 8. Continue
        info["reward_breakdown"] = _reward_breakdown(add_success=False, add_offsite=False)
        self._trajectory.append({"obs": obs, "action": action, "reward": reward, "done": False})
        info["trajectory"] = self._trajectory
        self._current_state = next_state
        self._log_screenshot(self._step_count)
        return next_state, reward, False, info

    def close(self):
        self._close_context()
        if self._browser:
            try:
                self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._playwright:
            try:
                self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
