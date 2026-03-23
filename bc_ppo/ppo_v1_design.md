# PPO v1 design: action masking and rollout collector

Spec for implementing the PPO trainer and rollout collection. Use this so masking and logprob are consistent everywhere.

---

## 1. Freeze action space (click, scroll, stop only)

- **Keep** the 4-way action-type head in the policy.
- **Mask out TYPE** everywhere PPO uses the action-type distribution.

### Rule: one helper, use everywhere

- Provide a helper, e.g. **`get_masked_action_type_logits(logits)`**, that returns logits with TYPE (index 1) set to large negative (or -inf) so its probability is 0.
- Use this helper in **all** of:
  - **Sampling** (rollout): sample action_type from the masked distribution so TYPE is never chosen.
  - **Stored old logprob**: when storing the rollout transition, old_logprob must be computed from the **masked** distribution.
  - **New logprob during PPO update**: when computing π(a|s) for the current policy, use the **masked** logits so gradients are consistent.
  - **Entropy** (if used in the PPO loss): compute entropy of the **masked** action-type distribution. MVP: action-type entropy only; continuous entropy is not included.

So: PPO never samples TYPE, and every place that touches the action-type distribution uses the same masked logits. Do not rely on “masking only in policy forward” unless every caller uses that output; centralizing in `get_masked_action_type_logits()` and using it in both rollout and PPO loss is the safest approach.

---

## 2. Rollout collector

### Ownership

- **Env** provides: `next_obs`, `reward`, `done`, `info`.
- **Trainer / collector** provides: `action`, `logprob`, `value`.
- **Collector buffer** stores: `(obs, action, logprob, value, reward, done, next_obs)` (or enough to compute returns and advantages).

### Conventions

- **obs** = state **before** the action (what the policy saw when it chose the action).
- **value** = **V(obs)** from the policy’s value head at collection time.
- **logprob** = log-probability of the **sampled action** under the policy **at collection time** (this is the “old” logprob for PPO).
- During the **PPO update**, recompute **new_logprob** from the **current** policy and compare to the stored **old logprob** (e.g. for the clipped objective).

### Factorized logprob by action type

The policy is factorized (action_type, click_xy, scroll, type_tokens). For v1 we only use click, scroll, stop. **logprob(action)** should sum only the terms that apply to the chosen action type:

- **click:** `log p(action_type) + log p(click_xy)`
- **scroll:** `log p(action_type) + log p(scroll)`
- **stop:** `log p(action_type)` only

So when storing `logprob` in the rollout (and when computing `new_logprob` in the PPO step), use this factorized formula so the likelihood matches the actual action structure.

---

## Implementation (DRY)

- **action_predictor.py**
  - `get_masked_action_type_logits(logits)` — masks TYPE (index 1) to -1e9.
  - `action_log_prob_ppo_v1(outputs, action_type, click_xy, scroll, std_click=..., std_scroll=...)` — factorized log prob (use same stds in rollout and PPO update). PPO trainer calls this to get new log prob during update.
  - `entropy_action_type_ppo_v1(logits)` — entropy of masked action-type distribution only (MVP: no continuous entropy).
  - `sample_action_ppo_v1(outputs, std_click=..., std_scroll=...)` — returns `(action_dict, logprob)`; TYPE is never sampled.
- **bc_ppo/rollout.py**
  - `RolloutBuffer` — stores lists: obs, actions, logprobs, values, rewards, dones, next_obs. All tensors stored **on CPU** (detached); move minibatches to device during PPO update.
  - `RolloutCollector(env, policy, device, std_click=..., std_scroll=...)` — `collect_episode(task_id, variant_id)` runs one episode and **appends** to buffer (does not clear). Pass CPU action to `env.step()`. Use `buffer.clear()` before the first episode of a new batch, or call `collect_n_episodes(n, task_id, variant_id)` which clears once then collects n episodes.
