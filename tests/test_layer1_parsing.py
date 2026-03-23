"""
Layer 1: Event and snapshot parsing tests.
Load fixture events.jsonl and assert structure of browser_snapshot and event stream.
"""
import json
from pathlib import Path

import pytest


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
EVENTS_SMALL = FIXTURES_DIR / "events_small.jsonl"


def load_events(path: Path) -> list:
    """Load JSONL into list of dicts, sorted by t."""
    events = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    events.sort(key=lambda e: e.get("t", 0.0))
    return events


def test_fixture_exists():
    """Fixture file is present."""
    assert EVENTS_SMALL.exists(), f"Fixture missing: {EVENTS_SMALL}"


def test_events_load_and_sort():
    """Events load and have timestamp t."""
    events = load_events(EVENTS_SMALL)
    assert len(events) >= 4
    for e in events:
        assert "type" in e
        assert "t" in e


def test_browser_snapshot_structure():
    """At least one browser_snapshot has meta and elements."""
    events = load_events(EVENTS_SMALL)
    snapshots = [e for e in events if e.get("type") == "browser_snapshot"]
    assert len(snapshots) >= 1

    snap = snapshots[0]
    assert "meta" in snap
    meta = snap["meta"]
    assert "url" in meta
    assert "title" in meta
    assert "viewport" in meta
    assert "w" in meta["viewport"]
    assert "h" in meta["viewport"]
    assert "scroll" in meta
    assert "x" in meta["scroll"]
    assert "y" in meta["scroll"]

    assert "elements" in snap
    elements = snap["elements"]
    assert isinstance(elements, list)
    if elements:
        el = elements[0]
        assert "idx" in el
        assert "tag" in el
        assert "bbox" in el
        assert "x" in el["bbox"]
        assert "y" in el["bbox"]
        assert "width" in el["bbox"]
        assert "height" in el["bbox"]


def test_event_stream_structure():
    """Mouse and click events have expected fields."""
    events = load_events(EVENTS_SMALL)
    mouse_events = [e for e in events if e.get("type") == "mouse_move"]
    click_events = [e for e in events if e.get("type") == "mouse_click"]

    for e in mouse_events:
        assert "x" in e
        assert "y" in e
        assert "t" in e

    for e in click_events:
        assert "x" in e
        assert "y" in e
        assert "button" in e
        assert "pressed" in e
        assert "t" in e
