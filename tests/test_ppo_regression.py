"""
PPO regression test: load BC, tiny rollout (MockEnv), one PPO update.
Verifies: weights changed; no NaNs in reward, old_logprob, new_logprob, value, loss.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from action_predictor import (
    PolicyConfig,
    TextConditionedGUIPolicy,
    action_log_prob_ppo_v1,
    entropy_action_type_ppo_v1,
)
from bc_ppo.gae import compute_gae
from bc_ppo.rollout import RolloutCollector
from bc_ppo.train_ppo import flatten_buffer, minibatch_indices
from tests.mock_env import MockEnv

_REPO_ROOT = Path(__file__).resolve().parent.parent
BC_CHECKPOINT = _REPO_ROOT / "baseline" / "checkpoints" / "bc_final.pt"

STD_CLICK = 0.2
STD_SCROLL = 1.0
GAMMA = 0.99
LAM = 0.95
CLIP_EPS = 0.2
VF_COEF = 0.5
ENT_COEF = 0.01
LR = 3e-5
MINIBATCH_SIZE = 32


@pytest.mark.skipif(not BC_CHECKPOINT.exists(), reason="BC checkpoint not found (run BC training first)")
def test_ppo_regression_bc_load_tiny_rollout_one_update_no_nans():
    """Load BC, collect 1 episode with MockEnv, run one PPO update; assert no NaNs and weights changed."""
    torch.manual_seed(0)
    device = torch.device("cpu")

    # Load BC checkpoint
    ckpt = torch.load(BC_CHECKPOINT, map_location=device, weights_only=False)
    cfg = ckpt.get("config")
    if cfg is None:
        config = PolicyConfig(use_dom=True)
    elif isinstance(cfg, dict):
        config = PolicyConfig(**cfg)
    else:
        config = cfg
    policy = TextConditionedGUIPolicy(config).to(device)
    policy.load_state_dict(ckpt["model_state_dict"], strict=True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=LR)

    # Tiny rollout: 1 episode (3 steps) via MockEnv
    env = MockEnv()
    collector = RolloutCollector(
        env,
        policy,
        device,
        std_click=STD_CLICK,
        std_scroll=STD_SCROLL,
    )
    steps, reasons, episode_rewards, _ = collector.collect_n_episodes(1, task_id="18")
    buffer = collector.buffer
    assert len(buffer) == 3

    # No NaNs in reward, old_logprob, value (from buffer)
    rewards_t = torch.tensor(buffer.rewards, dtype=torch.float32)
    assert not torch.isnan(rewards_t).any(), "NaN in reward"
    old_logprobs_t = torch.stack(buffer.logprobs)
    assert not torch.isnan(old_logprobs_t).any(), "NaN in old_logprob"
    values_t = torch.stack(buffer.values)
    assert not torch.isnan(values_t).any(), "NaN in value (from buffer)"

    old_params = {k: v.detach().clone() for k, v in policy.state_dict().items()}

    # One PPO update
    rewards = torch.tensor(buffer.rewards, dtype=torch.float32)
    values = torch.stack(buffer.values)
    dones = torch.tensor(buffer.dones, dtype=torch.float32)
    advantages, returns = compute_gae(rewards, values, dones, GAMMA, LAM)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    batch = flatten_buffer(buffer, advantages, returns)
    B = batch["input_ids"].size(0)

    policy.train()
    for mb_idx in minibatch_indices(B, MINIBATCH_SIZE, shuffle=True):
        mb = {k: v[mb_idx].to(device) for k, v in batch.items()}
        outputs = policy(
            input_ids=mb["input_ids"],
            attention_mask=mb["attention_mask"],
            image=mb["image"],
            dom_features=mb["dom_features"],
        )
        new_logprob = action_log_prob_ppo_v1(
            outputs,
            mb["action_type"],
            mb["click_xy"],
            mb["scroll"],
            std_click=STD_CLICK,
            std_scroll=STD_SCROLL,
        )
        assert not torch.isnan(new_logprob).any(), "NaN in new_logprob"
        value = outputs["value"].squeeze(-1)
        assert not torch.isnan(value).any(), "NaN in value (policy output)"

        ratio = torch.exp(new_logprob - mb["old_logprob"])
        adv = mb["advantage"]
        pg1 = ratio * adv
        pg2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv
        policy_loss = -torch.min(pg1, pg2).mean()
        value_loss = 0.5 * (value - mb["return"]).pow(2).mean()
        entropy = entropy_action_type_ppo_v1(outputs["action_type_logits"]).mean()
        loss = policy_loss + VF_COEF * value_loss - ENT_COEF * entropy
        assert not torch.isnan(loss), "NaN in loss"

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

    # Weights changed
    changed = any(
        not torch.equal(old_params[k], policy.state_dict()[k])
        for k in old_params
    )
    assert changed, "One PPO update should change at least one parameter"
