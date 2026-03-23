"""
Unit tests for reward function (compute_step_reward, is_offsite) and termination precedence.
Deterministic, closed-form expected values. Termination precedence tested via a spec helper.
"""
from __future__ import annotations

import pytest
from typing import Optional, Tuple

from bc_ppo.rewards import (
    INVALID_PENALTY,
    OFFSITE_PENALTY,
    PROGRESS_BONUS_1,
    STEP_PENALTY,
    SUCCESS_BONUS,
    compute_step_reward,
    is_offsite,
)


# -----------------------------------------------------------------------------
# Reward composition: compute_step_reward
# -----------------------------------------------------------------------------


def test_compute_step_reward_base_step():
    """Base step: STEP_PENALTY only."""
    r = compute_step_reward(
        invalid_applied=False,
        progress_bonus_1=False,
        progress_bonus_2=False,
        success=False,
        offsite=False,
    )
    assert r == STEP_PENALTY


def test_compute_step_reward_invalid_only():
    """Invalid only: STEP_PENALTY + INVALID_PENALTY."""
    r = compute_step_reward(
        invalid_applied=True,
        progress_bonus_1=False,
        progress_bonus_2=False,
        success=False,
        offsite=False,
    )
    assert r == STEP_PENALTY + INVALID_PENALTY


def test_compute_step_reward_success_only():
    """Success only: STEP_PENALTY + SUCCESS_BONUS."""
    r = compute_step_reward(
        invalid_applied=False,
        progress_bonus_1=False,
        progress_bonus_2=False,
        success=True,
        offsite=False,
    )
    assert r == STEP_PENALTY + SUCCESS_BONUS


def test_compute_step_reward_offsite_only():
    """Offsite only: STEP_PENALTY + OFFSITE_PENALTY."""
    r = compute_step_reward(
        invalid_applied=False,
        progress_bonus_1=False,
        progress_bonus_2=False,
        success=False,
        offsite=True,
    )
    assert r == STEP_PENALTY + OFFSITE_PENALTY


@pytest.mark.parametrize(
    "invalid,progress_1,progress_2,success,offsite,expected",
    [
        (False, False, False, False, False, STEP_PENALTY),
        (True, False, False, False, False, STEP_PENALTY + INVALID_PENALTY),
        (False, True, False, False, False, STEP_PENALTY + PROGRESS_BONUS_1),
        (False, False, False, True, False, STEP_PENALTY + SUCCESS_BONUS),
        (False, False, False, False, True, STEP_PENALTY + OFFSITE_PENALTY),
        (True, True, False, True, False, STEP_PENALTY + INVALID_PENALTY + PROGRESS_BONUS_1 + SUCCESS_BONUS),
    ],
)
def test_compute_step_reward_composition(invalid, progress_1, progress_2, success, offsite, expected):
    """Parametrized reward composition."""
    r = compute_step_reward(
        invalid_applied=invalid,
        progress_bonus_1=progress_1,
        progress_bonus_2=progress_2,
        success=success,
        offsite=offsite,
    )
    assert r == expected


# -----------------------------------------------------------------------------
# is_offsite
# -----------------------------------------------------------------------------


def test_is_offsite_allowed_exact_match():
    """Exact domain match: not offsite."""
    assert is_offsite("https://amazon.com/path", ["amazon.com"]) is False


def test_is_offsite_subdomain_match():
    """Subdomain of allowed: not offsite."""
    assert is_offsite("https://www.amazon.com/foo", ["amazon.com"]) is False
    assert is_offsite("https://a.b.amazon.com", ["amazon.com"]) is False


def test_is_offsite_disallowed_domain():
    """Different domain: offsite."""
    assert is_offsite("https://evil.com", ["amazon.com"]) is True
    assert is_offsite("https://amazon.com.evil.com", ["amazon.com"]) is True


def test_is_offsite_empty_url():
    """Empty URL: offsite (no allowed page)."""
    assert is_offsite("", ["amazon.com"]) is True


def test_is_offsite_empty_allowed_list():
    """Empty allowed list: offsite."""
    assert is_offsite("https://amazon.com", []) is True


# -----------------------------------------------------------------------------
# Termination precedence (spec: success > offsite > stop > timeout)
# Mirrors env order so we can test the contract without Playwright.
# -----------------------------------------------------------------------------


def _resolve_termination(success: bool, offsite: bool, action_is_stop: bool, timeout: bool) -> Tuple[bool, Optional[str]]:
    """
    Spec: same order as env (success > offsite > stop > timeout).
    Returns (done, success_reason).
    """
    if success:
        return True, "success"
    if offsite:
        return True, "offsite"
    if action_is_stop:
        return True, "stop"
    if timeout:
        return True, "timeout"
    return False, None


def test_termination_precedence_success_over_offsite():
    """When success and offsite both true: done=True, success_reason='success'."""
    done, reason = _resolve_termination(success=True, offsite=True, action_is_stop=False, timeout=False)
    assert done is True
    assert reason == "success"


def test_termination_precedence_offsite_and_stop():
    """When offsite true and action is STOP: done=True, success_reason='offsite' (offsite before stop)."""
    done, reason = _resolve_termination(success=False, offsite=True, action_is_stop=True, timeout=False)
    assert done is True
    assert reason == "offsite"


def test_termination_precedence_stop_before_timeout():
    """When STOP and timeout both true: success_reason='stop' (stop before timeout)."""
    done, reason = _resolve_termination(success=False, offsite=False, action_is_stop=True, timeout=True)
    assert done is True
    assert reason == "stop"


def test_termination_precedence_timeout_only():
    """When only timeout: success_reason='timeout'."""
    done, reason = _resolve_termination(success=False, offsite=False, action_is_stop=False, timeout=True)
    assert done is True
    assert reason == "timeout"


def test_termination_precedence_invalid_no_termination():
    """Invalid action with no success/offsite/stop/timeout: done=False (continue)."""
    done, reason = _resolve_termination(success=False, offsite=False, action_is_stop=False, timeout=False)
    assert done is False
    assert reason is None
