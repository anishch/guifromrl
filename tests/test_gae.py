"""
Unit tests for GAE: hand-computed 3-step trajectory and bootstrap.
Deterministic, closed-form expected values.
"""
import pytest
import torch

from bc_ppo.gae import compute_gae


def test_compute_gae_three_step_terminal():
    """GAE on 3-step trajectory with terminal last step (dones[-1]=1, last_value=None)."""
    torch.manual_seed(0)
    rewards = torch.tensor([1.0, 2.0, 3.0])
    values = torch.tensor([0.5, 1.0, 1.5])
    dones = torch.tensor([0.0, 0.0, 1.0])  # last step terminal
    gamma = 0.99
    lam = 0.95

    # Hand-computed backward: t=2 then t=1 then t=0
    # t=2: nextnonterminal=0, nextvalue=0 -> delta_2 = 3.0 - 1.5 = 1.5, adv_2 = 1.5
    # t=1: nextvalue=1.5 -> delta_1 = 2.0 + 0.99*1.5 - 1.0 = 2.485, adv_1 = 2.485 + 0.99*0.95*1.5 = 3.89575
    # t=0: nextvalue=1.0 -> delta_0 = 1.0 + 0.99*1.0 - 0.5 = 1.49, adv_0 = 1.49 + 0.99*0.95*3.89575 = 5.155199375
    expected_adv_0 = 1.49 + 0.99 * 0.95 * (2.485 + 0.99 * 0.95 * 1.5)
    expected_adv_1 = 2.485 + 0.99 * 0.95 * 1.5
    expected_adv_2 = 1.5
    expected_advantages = torch.tensor([expected_adv_0, expected_adv_1, expected_adv_2])
    expected_returns = expected_advantages + values

    advantages, returns = compute_gae(rewards, values, dones, gamma, lam, last_value=None)

    torch.testing.assert_close(advantages, expected_advantages, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(returns, advantages + values, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(returns, expected_returns, rtol=1e-5, atol=1e-6)


def test_compute_gae_bootstrap():
    """GAE with truncated trajectory: dones[-1]=0 and last_value provided."""
    torch.manual_seed(0)
    rewards = torch.tensor([1.0, 2.0, 3.0])
    values = torch.tensor([0.5, 1.0, 1.5])
    dones = torch.tensor([0.0, 0.0, 0.0])  # not terminal at end
    last_value = torch.tensor(2.0)
    gamma = 0.99
    lam = 0.95

    # t=2: nextnonterminal=1, nextvalue=2.0 -> delta_2 = 3.0 + 0.99*2.0 - 1.5 = 3.48, adv_2 = 3.48
    # t=1: nextvalue=values[2]=1.5 -> delta_1 = 2.485, adv_1 = 2.485 + 0.99*0.95*3.48
    # t=0: nextvalue=1.0 -> delta_0 = 1.49, adv_0 = 1.49 + 0.99*0.95*adv_1
    expected_adv_2 = 3.0 + gamma * 2.0 - 1.5  # 3.48
    expected_adv_1 = (2.0 + gamma * 1.5 - 1.0) + gamma * lam * expected_adv_2
    expected_adv_0 = (1.0 + gamma * 1.0 - 0.5) + gamma * lam * expected_adv_1
    expected_advantages = torch.tensor([expected_adv_0, expected_adv_1, expected_adv_2])
    expected_returns = expected_advantages + values

    advantages, returns = compute_gae(rewards, values, dones, gamma, lam, last_value=last_value)

    torch.testing.assert_close(advantages, expected_advantages, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(returns, expected_returns, rtol=1e-5, atol=1e-6)
