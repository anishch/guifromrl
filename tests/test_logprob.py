"""
Unit tests for factorized logprob: click = type + click, scroll = type + scroll, stop = type only.
Plus invariance: irrelevant heads do not affect logprob.
"""
import pytest
import torch

from action_predictor import action_log_prob_ppo_v1, get_masked_action_type_logits

# 0=click, 1=type, 2=scroll, 3=stop
STD_CLICK = 0.2
STD_SCROLL = 1.0


def _make_outputs(action_type_logits, click_xy, scroll):
    """Minimal outputs dict for action_log_prob_ppo_v1."""
    return {
        "action_type_logits": action_type_logits,
        "click_xy": click_xy,
        "scroll": scroll,
    }


def test_logprob_click_matches_manual():
    """Click action: logprob = log p(action_type) + log p(click_xy)."""
    torch.manual_seed(0)
    # Single batch
    logits = torch.tensor([[0.0, -1e9, 0.5, 0.5]])  # TYPE masked in get_masked; click likely
    click_xy = torch.tensor([[0.5, 0.5]])
    scroll = torch.tensor([[0.0, 0.0]])
    outputs = _make_outputs(logits, click_xy, scroll)
    action_type = torch.tensor([0], dtype=torch.long)  # click
    click_xy_act = torch.tensor([[0.5, 0.5]])  # same as mean -> high density

    masked = get_masked_action_type_logits(outputs["action_type_logits"])
    lp_type = torch.distributions.Categorical(logits=masked).log_prob(action_type)
    lp_click = torch.distributions.Normal(outputs["click_xy"], STD_CLICK).log_prob(click_xy_act).sum(dim=-1)
    expected = lp_type + lp_click  # [1] to match actual shape

    actual = action_log_prob_ppo_v1(outputs, action_type, click_xy_act, scroll, std_click=STD_CLICK, std_scroll=STD_SCROLL)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_logprob_scroll_matches_manual():
    """Scroll action: logprob = log p(action_type) + log p(scroll)."""
    torch.manual_seed(0)
    logits = torch.tensor([[0.5, -1e9, 1.0, 0.5]])
    click_xy = torch.tensor([[0.0, 0.0]])
    scroll_mean = torch.tensor([[0.0, 1.0]])
    outputs = _make_outputs(logits, click_xy, scroll_mean)
    action_type = torch.tensor([2], dtype=torch.long)  # scroll
    scroll_act = torch.tensor([[0.0, 1.0]])  # same as mean

    masked = get_masked_action_type_logits(outputs["action_type_logits"])
    lp_type = torch.distributions.Categorical(logits=masked).log_prob(action_type)
    lp_scroll = torch.distributions.Normal(outputs["scroll"], STD_SCROLL).log_prob(scroll_act).sum(dim=-1)
    expected = lp_type + lp_scroll  # [1] to match actual shape

    actual = action_log_prob_ppo_v1(outputs, action_type, click_xy, scroll_act, std_click=STD_CLICK, std_scroll=STD_SCROLL)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_logprob_stop_matches_manual():
    """Stop action: logprob = log p(action_type) only."""
    torch.manual_seed(0)
    logits = torch.tensor([[0.0, -1e9, 0.0, 2.0]])  # stop most likely after mask
    click_xy = torch.tensor([[0.3, 0.7]])
    scroll = torch.tensor([[1.0, -1.0]])
    outputs = _make_outputs(logits, click_xy, scroll)
    action_type = torch.tensor([3], dtype=torch.long)  # stop
    click_xy_act = torch.tensor([[0.0, 0.0]])  # irrelevant
    scroll_act = torch.tensor([[0.0, 0.0]])   # irrelevant

    masked = get_masked_action_type_logits(outputs["action_type_logits"])
    expected = torch.distributions.Categorical(logits=masked).log_prob(action_type)

    actual = action_log_prob_ppo_v1(outputs, action_type, click_xy_act, scroll_act, std_click=STD_CLICK, std_scroll=STD_SCROLL)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_logprob_stop_unchanged_by_click_or_scroll():
    """For stop action, changing click_xy or scroll in outputs must not change logprob."""
    torch.manual_seed(0)
    logits = torch.tensor([[0.0, -1e9, 0.0, 1.0]])
    action_type = torch.tensor([3], dtype=torch.long)
    click_xy_act = torch.tensor([[0.5, 0.5]])
    scroll_act = torch.tensor([[0.0, 0.0]])

    outputs1 = _make_outputs(logits.clone(), torch.tensor([[0.0, 0.0]]), torch.tensor([[0.0, 0.0]]))
    outputs2 = _make_outputs(logits.clone(), torch.tensor([[1.0, 1.0]]), torch.tensor([[10.0, -10.0]]))
    logprob1 = action_log_prob_ppo_v1(outputs1, action_type, click_xy_act, scroll_act, std_click=STD_CLICK, std_scroll=STD_SCROLL)
    logprob2 = action_log_prob_ppo_v1(outputs2, action_type, click_xy_act, scroll_act, std_click=STD_CLICK, std_scroll=STD_SCROLL)
    torch.testing.assert_close(logprob1, logprob2, rtol=1e-5, atol=1e-6)


def test_logprob_click_unchanged_by_scroll():
    """For click action, changing scroll in outputs must not change logprob."""
    torch.manual_seed(0)
    logits = torch.tensor([[1.0, -1e9, 0.0, 0.0]])
    click_xy = torch.tensor([[0.5, 0.5]])
    action_type = torch.tensor([0], dtype=torch.long)
    click_xy_act = torch.tensor([[0.5, 0.5]])
    scroll_act = torch.tensor([[0.0, 0.0]])

    outputs1 = _make_outputs(logits.clone(), click_xy.clone(), torch.tensor([[0.0, 0.0]]))
    outputs2 = _make_outputs(logits.clone(), click_xy.clone(), torch.tensor([[100.0, -100.0]]))
    logprob1 = action_log_prob_ppo_v1(outputs1, action_type, click_xy_act, scroll_act, std_click=STD_CLICK, std_scroll=STD_SCROLL)
    logprob2 = action_log_prob_ppo_v1(outputs2, action_type, click_xy_act, scroll_act, std_click=STD_CLICK, std_scroll=STD_SCROLL)
    torch.testing.assert_close(logprob1, logprob2, rtol=1e-5, atol=1e-6)
