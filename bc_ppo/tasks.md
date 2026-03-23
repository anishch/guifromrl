# BC → PPO Tasks

## Goal
Turn the finished BC baseline into a **live-browser PPO finetuning pipeline**. PPO needs a real env, task manifest, success checkers, and a simple reward. The value head is already in the policy, but the env/reward/PPO loop are not implemented yet. :contentReference[oaicite:0]{index=0}

## Scope
- [ ] Use a **small browser-only MVP task set**: `1, 2, 3, 11, 18, 19`
- [ ] Keep PPO **rule-based**, not LLM-critic-based, for now
- [ ] Initialize PPO from the **BC checkpoint**
- [ ] Report **success rate, mean steps, mean tokens** live; keep offline replay metrics too 

## 1. Environment
- [ ] Create `BrowserEnv`
  - [ ] `reset(task_id, variant_id) -> state`
  - [ ] `step(action) -> next_state, reward, done, info`
- [ ] State should match policy input:
  - [ ] instruction
  - [ ] screenshot / placeholder image
  - [ ] DOM / AX / compact DOM features
- [ ] Add `max_steps` termination
- [ ] Log trajectories for debugging

## 2. Task manifest
- [ ] Create `tasks.yaml` or `tasks.json`
- [ ] For each task store:
  - [ ] `task_id`
  - [ ] `instruction`
  - [ ] `start_url`
  - [ ] `max_steps`
  - [ ] `success_checker`
  - [ ] optional `variant_id`s 

## 3. Success checkers
- [ ] Implement simple rule-based checkers:
  - [ ] URL/domain contains target
  - [ ] page text/title contains target
  - [ ] optional DOM/action checks for search boxes / clicked elements :contentReference[oaicite:3]{index=3}

## 4. Reward
- [ ] `r_success = +10` on success
- [ ] `r_step_cost = -0.02` each step
- [ ] `r_forward` via simple shaping:
  - [ ] `+1` correct domain/page reached
  - [ ] `+1` target query/text appears
  - [ ] `+1` likely target element clicked
  - [ ] `-0.1` invalid/no-op click
- [ ] Skip the LLM critic for now; it is not implemented yet 

## 5. PPO trainer
- [ ] Load BC checkpoint as init policy
- [ ] Collect rollouts from `BrowserEnv`
- [ ] Compute returns / GAE
- [ ] PPO clipped policy loss + value loss + entropy bonus
- [ ] Save best checkpoint by live success

## 6. Experiments
- [ ] **BC only**
- [ ] **BC → PPO**
- [ ] Optional ablation: **full DOM vs AX vs compact DOM** 