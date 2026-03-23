"""
Layer 1: Postprocess events-to-bins tests.
Use events_to_bins() on fixture events and assert output structure.
"""
import sys
from pathlib import Path

import pytest

# Import postprocess_events from behavior_cloning/data_old (no package layout)
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "behavior_cloning" / "data_old"))
from postprocess_events import read_events, events_to_bins

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
EVENTS_SMALL = FIXTURES_DIR / "events_small.jsonl"


def test_events_to_bins_empty():
    """Empty event list returns empty bins."""
    bins = events_to_bins([], hz=20.0)
    assert bins == []


def test_events_to_bins_structure():
    """Bins have required keys and sensible types."""
    events = read_events(EVENTS_SMALL)
    assert len(events) >= 1

    bins = events_to_bins(events, hz=20.0)
    assert len(bins) >= 1

    for row in bins:
        assert "t" in row
        assert "mouse_x" in row
        assert "mouse_y" in row
        assert "scroll_dx" in row
        assert "scroll_dy" in row
        assert "clicks" in row
        assert "keys_down" in row
        assert "markers" in row
        assert isinstance(row["clicks"], list)
        assert isinstance(row["keys_down"], list)
        assert isinstance(row["markers"], list)


def test_events_to_bins_timestamps():
    """Bin timestamps advance by dt."""
    events = read_events(EVENTS_SMALL)
    bins = events_to_bins(events, hz=20.0)
    dt = 1.0 / 20.0

    for i in range(1, len(bins)):
        assert abs((bins[i]["t"] - bins[i - 1]["t"]) - dt) < 1e-9


def test_events_to_bins_mouse_propagates():
    """Mouse position from events appears in bins."""
    events = read_events(EVENTS_SMALL)
    bins = events_to_bins(events, hz=20.0)

    # We have mouse_move at (100,200) and (105,205); later mouse_click at (330,223).
    # Some bin should have mouse_x, mouse_y set (from move or click).
    has_mouse = any(
        row["mouse_x"] is not None or row["mouse_y"] is not None
        for row in bins
    )
    assert has_mouse or len(bins) == 0
