"""
Tests for dom package: compact_dom list output and evaluate_trace metrics.
"""
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dom.compact_dom import compact_dom
from dom.dom_utils import extract_candidates, nearest_element_to_click, score_candidates
from dom.eval_compact_dom import evaluate_trace

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
EVENTS_SMALL = FIXTURES_DIR / "events_small.jsonl"


def test_extract_candidates_from_fixture():
    events = []
    with EVENTS_SMALL.open() as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    snap = next(e for e in events if e.get("type") == "browser_snapshot")
    candidates = extract_candidates(snap)
    assert len(candidates) >= 1
    c = candidates[0]
    assert "id" in c and "tag" in c and "role" in c and "bbox" in c and "attrs" in c
    assert len(c["bbox"]) == 4  # [x1, y1, x2, y2]


def test_compact_dom_output_shape():
    events = []
    with EVENTS_SMALL.open() as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    snap = next(e for e in events if e.get("type") == "browser_snapshot")
    out = compact_dom(snap, instruction="click the link", top_k=5)
    assert isinstance(out, list)
    assert len(out) >= 1
    el = out[0]
    assert "id" in el and "tag" in el and "role" in el and "score" in el
    assert "label" in el and "bbox" in el and "attrs" in el
    assert el["bbox"] == [288, 214, 370, 233]


def test_nearest_element_to_click():
    events = []
    with EVENTS_SMALL.open() as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    snap = next(e for e in events if e.get("type") == "browser_snapshot")
    out = compact_dom(snap, top_k=5)
    nearest = nearest_element_to_click(out, 330, 223)
    assert nearest is not None
    elem, dist = nearest
    assert dist == 0.0  # click inside bbox
    assert elem.get("label") == "Learn more"


def test_evaluate_trace_returns_metrics():
    result = evaluate_trace(EVENTS_SMALL, instruction="click link", top_k=30)
    assert "avg_raw_html_chars" in result
    assert "avg_compact_dom_chars" in result
    assert "token_reduction" in result
    assert "recall_at_k" in result
    assert "mrr" in result
    assert "top_1_acc" in result
    assert "top_5_acc" in result
    assert result["n_snapshots"] >= 1
    assert result["recall_at_k"] >= 0 and result["recall_at_k"] <= 1
