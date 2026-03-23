"""
Reward model for PPO browser env.

Per step: reward = step_penalty + invalid_penalty + progress_bonus + success_bonus + offsite_penalty
Progress bonuses are one-time per episode (at most two).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# -----------------------------------------------------------------------------
# Constants (exact values from spec)
# -----------------------------------------------------------------------------
SUCCESS_BONUS = 10.0
STEP_PENALTY = -0.02
INVALID_PENALTY = -0.10
OFFSITE_PENALTY = -1.00

# One-time progress bonuses per episode (at most two)
PROGRESS_BONUS_1 = 1.0   # first time agent reaches target page / section
PROGRESS_BONUS_2 = 1.0   # first time target text/query appears

# -----------------------------------------------------------------------------
# Offsite check (same-website rule)
# -----------------------------------------------------------------------------


def _normalize_domain(domain: str) -> str:
    """Lowercase, strip scheme and path for comparison."""
    s = domain.strip().lower()
    if "://" in s:
        s = s.split("://", 1)[1]
    if "/" in s:
        s = s.split("/", 1)[0]
    # Remove port if present
    if ":" in s:
        s = s.split(":")[0]
    return s


def is_offsite(url: str, allowed_domains: List[str]) -> bool:
    """
    True if url's domain is not in allowed_domains.
    allowed_domains are e.g. ["amazon.com", "youtube.com"] (no scheme).
    """
    if not url or not allowed_domains:
        return True
    current = _normalize_domain(url)
    allowed_set = {_normalize_domain(d) for d in allowed_domains}
    # Check if current domain equals or is subdomain of any allowed
    for a in allowed_set:
        if current == a or current.endswith("." + a):
            return False
    return True


# -----------------------------------------------------------------------------
# Step reward composition (for use by env)
# -----------------------------------------------------------------------------


def compute_step_reward(
    *,
    invalid_applied: bool = False,
    progress_bonus_1: bool = False,
    progress_bonus_2: bool = False,
    success: bool = False,
    offsite: bool = False,
) -> float:
    """
    Compute reward for one step.
    Caller ensures progress bonuses are only passed True once per episode.
    """
    r = STEP_PENALTY
    if invalid_applied:
        r += INVALID_PENALTY
    if progress_bonus_1:
        r += PROGRESS_BONUS_1
    if progress_bonus_2:
        r += PROGRESS_BONUS_2
    if success:
        r += SUCCESS_BONUS
    if offsite:
        r += OFFSITE_PENALTY
    return r
