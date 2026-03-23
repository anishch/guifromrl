"""
Layer 2: Data pipeline tests.
Load events.jsonl -> extract (state, action) -> build batch -> policy forward + loss.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from action_predictor import (
    PolicyConfig,
    TextConditionedGUIPolicy,
    imitation_loss,
)

# Compact DOM: use repo root module
from compact_dom import compact_dom_from_snapshot

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
EVENTS_SMALL = FIXTURES_DIR / "events_small.jsonl"


def load_events(path: Path) -> list:
    events = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    events.sort(key=lambda e: e.get("t", 0.0))
    return events


def extract_first_state_action(events: list):
    """
    Get first browser_snapshot as state and next meaningful action (first click/scroll/key).
    Returns (snapshot, action_dict) or (None, None) if not found.
    """
    snapshot = None
    action_event = None
    for e in events:
        if e.get("type") == "browser_snapshot" and snapshot is None:
            snapshot = e
        if snapshot is not None and action_event is None:
            if e.get("type") in ("mouse_click", "mouse_scroll", "key_down"):
                action_event = e
                break
    return snapshot, action_event


@pytest.fixture
def config():
    return PolicyConfig(use_dom=True, dom_input_dim=128)


@pytest.fixture
def events():
    return load_events(EVENTS_SMALL)


def test_extract_state_action_from_fixture(events):
    """Fixture contains at least one snapshot and one action after it."""
    snapshot, action_event = extract_first_state_action(events)
    assert snapshot is not None
    assert action_event is not None
    assert snapshot.get("meta") is not None
    assert snapshot.get("elements") is not None


def test_compact_dom_vector_shape(config):
    """Compact DOM vector has shape (dom_input_dim,)."""
    snapshot = {
        "meta": {"viewport": {"w": 1440, "h": 900}, "scroll": {"x": 0, "y": 0}},
        "elements": [{"tag": "a", "bbox": {"x": 100, "y": 200, "width": 50, "height": 20}}],
    }
    feats = compact_dom_from_snapshot(snapshot, dom_input_dim=config.dom_input_dim)
    assert isinstance(feats, np.ndarray)
    assert feats.dtype == np.float32
    assert feats.shape == (config.dom_input_dim,)
    assert np.isfinite(feats).all()


def test_build_one_batch_from_fixture(events, config):
    """
    From fixture: one snapshot -> dom_features, placeholder image, placeholder input_ids,
    one action target -> batch -> policy forward + imitation_loss; no crash, loss finite.
    """
    snapshot, action_event = extract_first_state_action(events)
    assert snapshot is not None
    assert action_event is not None

    meta = snapshot["meta"]
    dom_feats = compact_dom_from_snapshot(
        snapshot, dom_input_dim=config.dom_input_dim, interactive_only=True
    )
    dom_tensor = torch.from_numpy(dom_feats).unsqueeze(0)  # (1, dom_input_dim)

    # Placeholder image (1, 3, H, W)
    image = torch.randn(1, 3, config.image_size, config.image_size)

    # Placeholder input_ids (1, T) - no tokenizer in repo, use fake ids
    input_ids = torch.randint(0, config.vocab_size, (1, config.text_max_len))
    attention_mask = torch.ones(1, config.text_max_len)

    # Action target: from mouse_click -> action_type=0 (click), click_xy normalized
    viewport_w = meta.get("viewport", {}).get("w", 1440)
    viewport_h = meta.get("viewport", {}).get("h", 900)
    ax = action_event.get("x", 0)
    ay = action_event.get("y", 0)
    click_xy = torch.tensor(
        [[ax / max(1, viewport_w), ay / max(1, viewport_h)]],
        dtype=torch.float32,
    )
    action_type = torch.tensor([0], dtype=torch.long)  # click
    scroll_target = torch.zeros(1, 2)
    type_token_targets = torch.zeros(1, config.max_type_tokens, dtype=torch.long)
    type_token_mask = torch.zeros(1, config.max_type_tokens)

    model = TextConditionedGUIPolicy(config)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        image=image,
        dom_features=dom_tensor,
    )

    losses = imitation_loss(
        outputs=outputs,
        action_type=action_type,
        click_xy_target=click_xy,
        scroll_target=scroll_target,
        type_token_targets=type_token_targets,
        type_token_mask=type_token_mask,
    )

    assert "total" in losses
    assert torch.isfinite(losses["total"]).all()
    assert losses["total"].item() >= 0
