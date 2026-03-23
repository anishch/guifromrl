"""
Tests for compact_dom: filter, sort, cap, encode.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from compact_dom import (
    compact_dom_from_snapshot,
    compact_dom_elements_list,
    filter_to_interactive,
    sort_elements_by_relevance,
    encode_elements_to_vector,
)


def test_filter_to_interactive_keeps_link_and_button():
    elements = [
        {"tag": "div", "role": "generic", "bbox": {"x": 0, "y": 0, "width": 100, "height": 50}},
        {"tag": "a", "bbox": {"x": 10, "y": 10, "width": 80, "height": 20}},
        {"tag": "button", "bbox": {"x": 100, "y": 100, "width": 60, "height": 24}},
    ]
    out = filter_to_interactive(elements)
    assert len(out) == 2
    tags = {el["tag"] for el in out}
    assert "a" in tags and "button" in tags
    assert "div" not in tags


def test_sort_by_relevance_larger_first():
    elements = [
        {"bbox": {"x": 0, "y": 0, "width": 10, "height": 10}},
        {"bbox": {"x": 0, "y": 0, "width": 100, "height": 100}},
        {"bbox": {"x": 0, "y": 0, "width": 50, "height": 50}},
    ]
    out = sort_elements_by_relevance(elements, 1440, 900)
    assert out[0]["bbox"]["width"] == 100
    assert out[1]["bbox"]["width"] == 50
    assert out[2]["bbox"]["width"] == 10


def test_compact_dom_from_snapshot_shape():
    snapshot = {
        "meta": {"viewport": {"w": 1440, "h": 900}, "scroll": {"x": 0, "y": 0}},
        "elements": [
            {"tag": "a", "bbox": {"x": 100, "y": 200, "width": 80, "height": 20}},
        ],
    }
    vec = compact_dom_from_snapshot(snapshot, dom_input_dim=128, max_elements=24)
    assert vec.shape == (128,)
    assert vec.dtype == np.float32
    assert np.isfinite(vec).all()


def test_compact_dom_elements_list_caps():
    snapshot = {
        "meta": {"viewport": {"w": 1440, "h": 900}},
        "elements": [{"tag": "button", "bbox": {"x": i * 10, "y": 0, "width": 5, "height": 5}} for i in range(50)],
    }
    list_out = compact_dom_elements_list(snapshot, max_elements=10, interactive_only=True)
    assert len(list_out) == 10


def test_encode_includes_role():
    """Encoding uses role_id (link=2) so vector differs from all-zeros in role slot."""
    meta = {"viewport": {"w": 100, "h": 100}, "scroll": {"x": 0, "y": 0}}
    elements = [{"tag": "a", "role": "link", "bbox": {"x": 10, "y": 10, "width": 20, "height": 10}}]
    vec = encode_elements_to_vector(elements, meta, max_elements=1, dom_input_dim=128)
    # Slot 4+4 = 8 is first element's role_norm (index 4 = meta, 5-8 = x,y,w,h,role)
    # So indices 0-3 = meta, 4-8 = first element (x,y,w,h,role_norm)
    assert vec[8] != 0  # role_norm for link
