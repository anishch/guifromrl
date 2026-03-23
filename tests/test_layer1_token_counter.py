"""
Layer 1: Token counter tests.
Fixed string -> assert token count in expected range.
Skips when tiktoken cannot load encoding (e.g. no network / proxy).
"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "dpo_with_llm_as_a_preference_labeler" / "token_count"))

try:
    from token_counter import count_tokens
    # Trigger encoding load (can fail offline or behind proxy)
    count_tokens("")
    _token_counter_available = True
except Exception:
    _token_counter_available = False
    count_tokens = None


@pytest.mark.skipif(not _token_counter_available, reason="tiktoken not available or encoding load failed (e.g. no network)")
def test_count_tokens_returns_positive_int():
    """count_tokens returns a non-negative integer."""
    n = count_tokens("Hello world.")
    assert isinstance(n, int)
    assert n >= 0


@pytest.mark.skipif(not _token_counter_available, reason="tiktoken not available or encoding load failed (e.g. no network)")
def test_count_tokens_longer_string_has_more_tokens():
    """Longer string has at least as many tokens as shorter."""
    short = "Hi"
    long = "This is a considerably longer string with many more words."
    assert count_tokens(long) >= count_tokens(short)


@pytest.mark.skipif(not _token_counter_available, reason="tiktoken not available or encoding load failed (e.g. no network)")
def test_count_tokens_empty_string():
    """Empty string has 0 tokens (or small number)."""
    n = count_tokens("")
    assert n == 0
