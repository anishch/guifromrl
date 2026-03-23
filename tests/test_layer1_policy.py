"""
Layer 1: Policy I/O tests.
Dummy batch -> forward, imitation_loss, sample_action; assert shapes and no NaNs.
"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch

from action_predictor import (
    PolicyConfig,
    TextConditionedGUIPolicy,
    imitation_loss,
    sample_action,
)


@pytest.fixture
def config():
    return PolicyConfig(use_dom=True)


@pytest.fixture
def model(config):
    return TextConditionedGUIPolicy(config)


@pytest.fixture
def dummy_batch(config):
    B, T, H, W = 2, 16, 224, 224
    return {
        "input_ids": torch.randint(0, config.vocab_size, (B, T)),
        "attention_mask": torch.ones(B, T),
        "image": torch.randn(B, 3, H, W),
        "dom_features": torch.randn(B, config.dom_input_dim),
        "action_type": torch.randint(0, config.num_action_types, (B,)),
        "click_xy_target": torch.rand(B, 2),
        "scroll_target": torch.randn(B, 2),
        "type_token_targets": torch.randint(0, config.vocab_size, (B, config.max_type_tokens)),
        "type_token_mask": torch.ones(B, config.max_type_tokens),
    }


def test_forward_output_shapes(model, dummy_batch, config):
    """Forward pass returns dict with expected keys and shapes."""
    B = dummy_batch["input_ids"].size(0)
    outputs = model(
        input_ids=dummy_batch["input_ids"],
        attention_mask=dummy_batch["attention_mask"],
        image=dummy_batch["image"],
        dom_features=dummy_batch["dom_features"],
    )

    assert "action_type_logits" in outputs
    assert outputs["action_type_logits"].shape == (B, config.num_action_types)
    assert "click_xy" in outputs
    assert outputs["click_xy"].shape == (B, 2)
    assert "scroll" in outputs
    assert outputs["scroll"].shape == (B, 2)
    assert "type_logits" in outputs
    assert outputs["type_logits"].shape == (B, config.max_type_tokens, config.vocab_size)
    assert "value" in outputs
    assert outputs["value"].shape == (B,)
    assert "state_embedding" in outputs
    assert "gui_pooled" in outputs
    assert "text_pooled" in outputs


def test_forward_no_nan(model, dummy_batch):
    """Forward pass produces no NaNs."""
    outputs = model(
        input_ids=dummy_batch["input_ids"],
        attention_mask=dummy_batch["attention_mask"],
        image=dummy_batch["image"],
        dom_features=dummy_batch["dom_features"],
    )
    for k, v in outputs.items():
        if isinstance(v, torch.Tensor):
            assert not torch.isnan(v).any(), f"NaN in {k}"


def test_imitation_loss_shapes_and_finite(dummy_batch, model):
    """imitation_loss returns total and component losses, all finite."""
    outputs = model(
        input_ids=dummy_batch["input_ids"],
        attention_mask=dummy_batch["attention_mask"],
        image=dummy_batch["image"],
        dom_features=dummy_batch["dom_features"],
    )
    losses = imitation_loss(
        outputs=outputs,
        action_type=dummy_batch["action_type"],
        click_xy_target=dummy_batch["click_xy_target"],
        scroll_target=dummy_batch["scroll_target"],
        type_token_targets=dummy_batch["type_token_targets"],
        type_token_mask=dummy_batch["type_token_mask"],
    )
    assert "total" in losses
    assert "action_type" in losses
    assert torch.isfinite(losses["total"]).all()
    assert torch.isfinite(losses["action_type"]).all()


def test_sample_action_valid(model, dummy_batch):
    """sample_action returns valid action_type in {0,1,2,3} and click in [0,1]."""
    outputs = model(
        input_ids=dummy_batch["input_ids"],
        attention_mask=dummy_batch["attention_mask"],
        image=dummy_batch["image"],
        dom_features=dummy_batch["dom_features"],
    )
    sampled = sample_action(outputs)
    assert "action_type" in sampled
    assert sampled["action_type"].min() >= 0
    assert sampled["action_type"].max() < 4
    assert "click_xy" in sampled
    assert (sampled["click_xy"] >= 0).all() and (sampled["click_xy"] <= 1).all()
