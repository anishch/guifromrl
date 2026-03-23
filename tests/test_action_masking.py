"""
Unit tests for PPO v1 action masking: TYPE (index 1) probability must be 0.
"""
import pytest
import torch

from action_predictor import get_masked_action_type_logits

# 0=click, 1=type, 2=scroll, 3=stop


def test_masked_type_logit_very_negative():
    """After masking, TYPE logit (index 1) is < -1e8."""
    torch.manual_seed(0)
    logits = torch.tensor([[1.0, 100.0, 2.0, 3.0]])
    masked = get_masked_action_type_logits(logits)
    assert masked[0, 1].item() < -1e8


def test_masked_type_probability_zero():
    """Softmax probability at index 1 (TYPE) is 0 up to numerical tolerance."""
    torch.manual_seed(0)
    logits = torch.tensor([[1.0, 100.0, 2.0, 3.0]])
    masked = get_masked_action_type_logits(logits)
    probs = torch.softmax(masked, dim=-1)
    assert probs[0, 1].item() < 1e-12


def test_masked_categorical_never_samples_type():
    """Sampling from Categorical(masked_logits) never yields action 1 (TYPE)."""
    torch.manual_seed(0)
    logits = torch.tensor([[1.0, 100.0, 2.0, 3.0]])
    masked = get_masked_action_type_logits(logits)
    dist = torch.distributions.Categorical(logits=masked)
    n_samples = 500
    actions = dist.sample((n_samples,))
    assert (actions != 1).all().item(), "TYPE (1) should never be sampled"
