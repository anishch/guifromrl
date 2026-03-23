# PPO trainer plan

Plan for implementing the PPO trainer. Aligns with the proposal (BC → PPO, GAE, clipped objective, value loss) and with current implementation status. See also [ppo_v1_design.md](ppo_v1_design.md), [env_design.md](env_design.md), [memories/proposal_summary.md](../memories/proposal_summary.md), [memories/implementation_status.md](../memories/implementation_status.md).

---

## Mental model

The policy is already an **actor–critic** model: instruction text → text encoder, screenshot → CNN, optional DOM → MLP; then fusion and a head that predicts **action type** (click / type / scroll / stop), **continuous parameters** (click_xy, scroll), optional type tokens, and a **value head V(s)** for PPO. That is why PPO is the natural next step after BC in this repo.

The project defines PPO as: **BC initialization + rollouts + GAE + clipped objective + value loss**, with reward decomposed as **r_success + r_forward + r_step_cost**. In the MVP, the unimplemented LLM critic is replaced by **rule-based shaping** in the env (rewards.py, checkers). The value head exists in the policy but is not yet used; the PPO trainer will use it.

---

## What the PPO trainer has to do (high level)

1. **Load BC checkpoint**
2. **Collect live rollouts** in `BrowserEnv`
3. **Compute returns and GAE advantages**
4. **Run PPO updates** on the collected batch
5. **Repeat**

---

## 1) BC checkpoint load

Start PPO from the BC policy, not random init.

- Load checkpoint: `torch.load(bc_ckpt_path, map_location=device)`.
- Build policy: `TextConditionedGUIPolicy(config).to(device)`; use `config` from checkpoint if present, else `PolicyConfig(use_dom=True)`.
- Load weights: `policy.load_state_dict(ckpt["model_state_dict"])`.
- Optimizer: fresh `AdamW(policy.parameters(), lr=ppo_lr)` (no need to restore optimizer state for BC → PPO).

This matches the pipeline: BC produces π_θ₀, PPO fine-tunes it.

---

## 2) Rollout collection

The rollout collector and buffer are already implemented (`bc_ppo/rollout.py`).

**Per episode (conceptually):**

- `obs = env.reset(task_id)` (optionally `variant_id`).
- Run policy on `obs` (on device).
- Sample action with the **masked PPO v1 sampler** (click / scroll / stop only): `sample_action_ppo_v1(outputs)` → `action`, `old_logprob`.
- Store: **obs**, **action**, **old_logprob**, **value = V(obs)**.
- `next_obs, reward, done, info = env.step(action)` (pass CPU action to env).
- Store: **reward**, **done**, **next_obs**.

**Buffer format (already correct):**  
`(obs, action, logprob, value, reward, done, next_obs)`  
All stored on CPU; move minibatches to device during PPO update.

**Important:**  
- **old_logprob** is the log-prob at **collection time** (from the policy that collected the rollout).  
- During the PPO update we **recompute new_logprob** under the **current** policy and compare via the clipped ratio.

**Factorized logprob** (already in `action_log_prob_ppo_v1`):  
- **click:** `log p(action_type) + log p(click_xy)`  
- **scroll:** `log p(action_type) + log p(scroll)`  
- **stop:** `log p(action_type)` only  

Use the **same** `std_click` and `std_scroll` in the collector and in the PPO update.

---

## 3) Returns and GAE

Given: **rewards** r_t, **values** V(s_t), **dones**.

**TD residual:**  
`delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)`

**GAE (backward):**  
`adv_t = delta_t + (gamma * lam) * (1 - done_t) * adv_{t+1}`  
Iterate backward over t; at the last step of each episode, `nextvalue` is 0 (or bootstrap if you truncated by horizon).

**Returns:**  
`return_t = adv_t + V(s_t)`

**Bootstrap:**  
- If the rollout ended because an **episode** ended (`done_t = True`), use `nextvalue = 0` for that step.  
- If the rollout was **truncated** (e.g. max steps per update), use `last_value = V(s_T)` for the final state so you don’t bias returns.

**Practical defaults:**  
- `gamma = 0.99`  
- `lam = 0.95`  

**Normalize advantages** before PPO updates:  
`advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)`

Implementation: either a small **`bc_ppo/gae.py`** or a helper inside the trainer; input = buffer’s rewards, values, dones (+ optional last_value for truncation); output = advantages, returns (same length as buffer).

---

## 4) PPO clipped policy loss

For each **minibatch** (drawn from the buffer after flattening):

- Move **obs** and stored **actions** (action_type, click_xy, scroll) and **old_logprob**, **advantages** to device.
- Run **policy(minibatch_obs)** → `outputs`.
- **new_logprob** = `action_log_prob_ppo_v1(outputs, minibatch_action_type, minibatch_click_xy, minibatch_scroll, std_click=..., std_scroll=...)` (same stds as collector).

**Ratio:**  
`ratio = exp(new_logprob - old_logprob)`

**Clipped surrogate:**  
- `pg_loss_1 = ratio * advantages`  
- `pg_loss_2 = clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages`  
- **policy_loss = -min(pg_loss_1, pg_loss_2).mean()**

**Typical:** `clip_eps = 0.2`

This is the main PPO objective (clipped surrogate) from the proposal.

---

## 5) Value loss

The model already outputs **value**. Recompute it on the minibatch and regress to **returns**:

**value_loss = 0.5 * (new_value - returns).pow(2).mean()**

Plain MSE is enough for the MVP; value clipping can be added later.

---

## 6) Entropy bonus

PPO v1 masks out TYPE; entropy must be computed on the **masked** action-type distribution:

**entropy = entropy_action_type_ppo_v1(outputs["action_type_logits"]).mean()**

**Total loss:**  
`loss = policy_loss + vf_coef * value_loss - ent_coef * entropy`

**Typical:**  
- `vf_coef = 0.5`  
- `ent_coef = 0.01`  

For the MVP, **action-type entropy only** is fine (no continuous entropy).

---

## 7) Optimizer step

- `optimizer.zero_grad()`
- `loss.backward()`
- `torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)`
- `optimizer.step()`

---

## 8) Full training loop

**Outer loop (updates):**

1. **Collect rollouts**  
   `total_steps, reasons = collector.collect_n_episodes(n_episodes, task_id)`  
   (or sample `task_id` each time; optionally `variant_id`.)

2. **Flatten buffer to tensors**  
   The buffer stores dict-based `obs` and `actions` per step; **train_ppo must convert this into batched tensors:** `input_ids`, `attention_mask`, `image`, `dom_features`, `action_type`, `click_xy`, `scroll`, `old_logprob`, `value`, `advantage`, `return` (plus rewards/dones for GAE; advantages and returns come from GAE).

3. **Compute advantages and returns**  
   `advantages, returns = compute_gae(rewards, values, dones, gamma, lam, last_value?)`  
   Then normalize advantages.

4. **PPO epochs over minibatches**  
   For `epoch in range(ppo_epochs)`:
   - For each **minibatch** (shuffle or sequential over the buffer):
     - Move minibatch to device.
     - `outputs = policy(minibatch_obs)`.
     - `new_logprob = action_log_prob_ppo_v1(...)`.
     - `ratio = exp(new_logprob - minibatch_old_logprob)`.
     - **policy_loss** (clipped), **value_loss**, **entropy**.
     - **loss = policy_loss + vf_coef * value_loss - ent_coef * entropy**.
     - `optimizer.zero_grad()`, `loss.backward()`, `clip_grad_norm_`, `optimizer.step()`.

5. **Logging / checkpointing** (see section 10).

---

## 9) Action masking

PPO v1 uses only **click**, **scroll**, **stop**. Apply the same mask everywhere:

- **Rollout sampling** — use `sample_action_ppo_v1` (already uses `get_masked_action_type_logits`).
- **Stored old logprob** — computed from the masked distribution at collection time (already in collector).
- **Recomputed new logprob** — use `action_log_prob_ppo_v1`, which uses masked logits (already in action_predictor).
- **Entropy** — use `entropy_action_type_ppo_v1` (masked action-type only).

Design choice: keep the **4-way action head**, set the TYPE logit to a large negative value before building the Categorical. That preserves BC checkpoint compatibility and ensures PPO never wastes steps on TYPE; the env only penalizes invalid actions, so masking in the policy is essential.

---

## 10) Files to add and metrics to report

**Files to write:**

- **`bc_ppo/train_ppo.py`** — main trainer: BC load, collector, GAE, PPO epochs/minibatches, optimizer step, logging, checkpointing.
- **`bc_ppo/gae.py`** (or a helper inside `train_ppo.py`) — compute advantages and returns from rewards, values, dones, gamma, lam, and optional last_value for truncation.
- Optionally **`bc_ppo/minibatch.py`** — flatten rollout buffer into tensors and iterate minibatches (or do this inline in `train_ppo.py`).

**Metrics to report (aligned with live evaluation):**

- **Success rate** (fraction of episodes with `success_reason == "success"` from `reasons`).
- **Mean episode reward** (mean of per-episode sum of rewards).
- **Mean steps** (mean episode length).
- **Invalid action rate** (from env `info["invalid_action"]` if exposed per step or aggregated).

**Episode reward bookkeeping:** For success rate and mean reward, store **per-episode totals during collection** (e.g. in the collector: episode_reward per episode and reasons per episode), not by reconstructing from the buffer later.

These match the project’s live evaluation plan and implementation_status.

---

## 11) PPO caveat (click logprob)

Click is sampled from a **Normal** then **clamped to [0, 1]**; the stored logprob uses the unclamped Normal. That makes the logprob approximation imperfect. Fine for MVP; document this explicitly.

---

## 12) Initial hyperparameters

Rough defaults to use (can tune later):

- **gamma** = 0.99  
- **lam** = 0.95  
- **clip_eps** = 0.2  
- **vf_coef** = 0.5  
- **ent_coef** = 0.01  
- **ppo_epochs** = 4  
- **minibatch_size** = 32  
- **lr** = 1e-5 or 3e-5  

---

## 13) Checkpoint policy

- Save **latest** checkpoint every update (or every N updates): e.g. `ppo_latest.pt`.
- Save **best** checkpoint when the current success rate is the best so far: e.g. `ppo_best.pt`.
