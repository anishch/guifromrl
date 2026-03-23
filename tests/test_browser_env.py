"""
Browser integration tests: real BrowserEnv with Playwright.
Tests that the live environment obeys the API and reward/termination contract.
Requires Playwright and browser binaries (playwright install). Skip when unavailable.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pytest

pytest.importorskip("playwright")

from bc_ppo.env import BrowserEnv

# Mark all tests in this module as browser integration (run with: pytest -m browser)
pytestmark = pytest.mark.browser


def _skip_if_browsers_not_installed() -> None:
    """Skip this test if Playwright browser executable is missing (e.g. CI without playwright install)."""
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True)
            b.close()
    except Exception as e:
        if "Executable doesn't exist" in str(e) or "playwright install" in str(e).lower():
            pytest.skip("Playwright browsers not installed (run: playwright install)")
        raise


def test_browser_env_reset_and_stop(tmp_path: Path) -> None:
    """reset() returns policy-shaped tensors; step(STOP) ends episode with valid success_reason."""
    _skip_if_browsers_not_installed()
    env = BrowserEnv(headless=True, screenshot_dir=tmp_path)
    try:
        obs, info = env.reset("19")
        assert obs["input_ids"].shape[0] == 1
        assert obs["input_ids"].ndim == 2
        assert obs["attention_mask"].shape[0] == 1
        assert obs["image"].shape == (1, 3, 224, 224)
        assert obs["dom_features"].shape[-1] == 128

        action = {
            "action_type": 3,  # STOP
            "click_xy": (0.0, 0.0),
            "scroll": (0.0, 0.0),
        }
        next_obs, reward, done, info = env.step(action)
        assert done is True
        assert info["success_reason"] in {"stop", "success", "offsite", "timeout"}
    finally:
        env.close()


def test_browser_env_invalid_click_penalized_not_done(tmp_path: Path) -> None:
    """Invalid click (e.g. outside viewport) gives penalty and done=False."""
    _skip_if_browsers_not_installed()
    env = BrowserEnv(headless=True, screenshot_dir=tmp_path)
    try:
        obs, info = env.reset("19")
        action = {
            "action_type": 0,  # click
            "click_xy": (-1.0, -1.0),  # outside viewport
            "scroll": (0.0, 0.0),
        }
        next_obs, reward, done, info = env.step(action)
        assert info["invalid_action"] is not None
        assert done is False
        assert reward < 0.0
    finally:
        env.close()


def test_browser_env_step_click_no_crash(tmp_path: Path) -> None:
    """step(click) with valid coordinates does not crash and returns (next_obs, reward, done, info)."""
    _skip_if_browsers_not_installed()
    env = BrowserEnv(headless=True, screenshot_dir=tmp_path)
    try:
        obs, info = env.reset("19")
        action = {
            "action_type": 0,
            "click_xy": (0.5, 0.5),
            "scroll": (0.0, 0.0),
        }
        next_obs, reward, done, info = env.step(action)
        assert next_obs["input_ids"].shape[0] == 1
        assert next_obs["image"].shape == (1, 3, 224, 224)
        assert next_obs["dom_features"].shape[-1] == 128
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)
        assert "success_reason" in info
    finally:
        env.close()


def test_browser_env_step_scroll_no_crash(tmp_path: Path) -> None:
    """step(scroll) does not crash and returns valid transition."""
    _skip_if_browsers_not_installed()
    env = BrowserEnv(headless=True, screenshot_dir=tmp_path)
    try:
        obs, info = env.reset("19")
        action = {
            "action_type": 2,  # scroll
            "click_xy": (0.0, 0.0),
            "scroll": (0.0, 100.0),  # small scroll
        }
        next_obs, reward, done, info = env.step(action)
        assert next_obs["image"].shape == (1, 3, 224, 224)
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)
    finally:
        env.close()


def test_browser_env_screenshot_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a continuing step, screenshot is written to screenshot_dir (patch sleep for speed)."""
    _skip_if_browsers_not_installed()
    monkeypatch.setattr(time, "sleep", lambda _: None)
    env = BrowserEnv(headless=True, screenshot_dir=tmp_path)
    try:
        obs, info = env.reset("19")
        # One scroll step that continues (no stop) so we hit the branch that calls _log_screenshot
        action = {
            "action_type": 2,
            "click_xy": (0.0, 0.0),
            "scroll": (0.0, 50.0),
        }
        next_obs, reward, done, info = env.step(action)
        # Screenshot is written asynchronously after sleep; with patched sleep it should exist
        screenshots = list(tmp_path.glob("*.png"))
        assert len(screenshots) >= 1, f"Expected at least one screenshot in {tmp_path}"
    finally:
        env.close()


if __name__ == "__main__":
    pytest.main([str(Path(__file__).resolve()), "-v"])
