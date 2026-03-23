"""
Deterministic mock-env test: PPO plumbing without Playwright.
Uses MockEnv (hardcoded obs and scripted rewards) to verify rollout collector,
GAE, flatten_buffer, PPO loss, and that one optimizer step changes weights.
"""
from __future__ import annotations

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

STD_CLICK = 0.2
STD_SCROLL = 1.0
GAMMA = 0.99
LAM = 0.95
CLIP_EPS = 0.2
VF_COEF = 0.5
ENT_COEF = 0.01
LR = 3e-5
MINIBATCH_SIZE = 32


def test_mock_env_rollout_and_ppo_step():
    torch.manual_seed(0)
    device = torch.device("cpu")
    config = PolicyConfig(use_dom=True)
    policy = TextConditionedGUIPolicy(config).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=LR)

    env = MockEnv()
    collector = RolloutCollector(
        env,
        policy,
        device,
        std_click=STD_CLICK,
        std_scroll=STD_SCROLL,
    )

    # Collect 2 episodes (each 3 steps) -> 6 transitions
    steps, reasons, episode_rewards, _ = collector.collect_n_episodes(2, task_id="18")
    assert len(collector.buffer) == 6
    assert reasons == ["success", "success"]
    assert episode_rewards == [0.0 + 1.0 + 10.0, 0.0 + 1.0 + 10.0]

    old_params = {k: v.detach().clone() for k, v in policy.state_dict().items()}

    # One PPO update: GAE -> flatten -> minibatches -> loss -> backward -> step
    buffer = collector.buffer
    rewards = torch.tensor(buffer.rewards, dtype=torch.float32)
    values = torch.stack(buffer.values)
    dones = torch.tensor(buffer.dones, dtype=torch.float32)
    advantages, returns = compute_gae(rewards, values, dones, GAMMA, LAM)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    batch = flatten_buffer(buffer, advantages, returns)
    B = batch["input_ids"].size(0)
    assert B == 6

    policy.train()
    total_loss = 0.0
    n_mb = 0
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
        ratio = torch.exp(new_logprob - mb["old_logprob"])
        adv = mb["advantage"]
        pg1 = ratio * adv
        pg2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv
        policy_loss = -torch.min(pg1, pg2).mean()
        value_loss = 0.5 * (outputs["value"].squeeze(-1) - mb["return"]).pow(2).mean()
        entropy = entropy_action_type_ppo_v1(outputs["action_type_logits"]).mean()
        loss = policy_loss + VF_COEF * value_loss - ENT_COEF * entropy
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        n_mb += 1

    loss = total_loss / n_mb if n_mb else 0.0
    assert torch.isfinite(torch.tensor(loss))
    changed = any(
        not torch.equal(old_params[k], policy.state_dict()[k])
        for k in old_params
    )
    assert changed, "One optimizer step should change at least one parameter"
