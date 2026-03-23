# BrowserEnv design

Design spec for the PPO browser environment. Use this as the single source of truth when implementing.

---

## Plan: order of design decisions (when implementing)

Implement in this order so each step has clear inputs and no circular dependencies.

1. **State shape**  
   Reuse policy input format. Snapshot = `meta` + `elements` (same as baseline/run_in_browser and cloner). Build state with `compact_dom_from_snapshot` + existing tokenizer. No new state representation.

2. **Browser lifecycle**  
   One Playwright browser process. **New context (and page) per episode** on `reset` to avoid cookie/session leakage. Reset = create new context → goto `start_url` → capture state.

3. **Step flow**  
   Execute action (click/scroll/stop) → detect invalid actions (small penalty, **continue** episode) → optional short wait → capture snapshot → build next state → check success / timeout / stop → compute reward → return `(next_state, reward, done, info)` with **rich info** (see below).

4. **Invalid actions**  
   Define the set explicitly; on invalid: apply small penalty, do **not** terminate episode. (See “Invalid actions” below.)

5. **Stop semantics**  
   **stop** terminates the episode (done=True). Then run success checker on current state to set final reward. Stop is not a no-op.

6. **Success checker**  
   Rule-based: takes (url, title, body_text) or snapshot; returns bool. Env passes current page state into checker after each step and on stop.

7. **Reward**  
   Sparse and monotonic: +10 success, -0.02 step cost, at most one or two small shaping bonuses. Invalid-action penalty is separate. (See “Reward shaping” below.)

8. **Info and logging**  
   Every step (and at done) return rich `info`. Log trajectory in memory; optionally write to disk. **Log screenshots** during rollouts even if policy is DOM-only. (See “Richer info” and “Log screenshots” below.)

---

## 1. Richer `info`

Every step (and especially when `done`) return an `info` dict that includes:

| Field | Purpose |
|-------|--------|
| **raw url** | Current page URL for logging and debugging. |
| **raw title** | Current page title. |
| **success_reason** | Why the episode ended: e.g. `"success"`, `"timeout"`, `"invalid_action"`, `"stop"`. |
| **timeout** | Boolean: episode ended because `max_steps` was reached. |
| **invalid_action** | Boolean and/or code: was this step’s action invalid? If so, what kind (e.g. `"click_outside_viewport"`). |
| **snapshot_meta** (optional) | Current snapshot `meta` (url, viewport, scroll, etc.) so callers don’t need to re-query. |

This lets the trainer and logs know exactly what happened and why.

---

## 2. Invalid actions: define explicitly, penalize and continue

Define a small, explicit set of invalid cases:

- **Click outside viewport** — (x, y) not within [0, vw] × [0, vh].
- **Click on detached / hidden area** — target element not in DOM or not visible (e.g. `display:none`, off-screen).
- **Scroll with tiny delta** — e.g. |dx| and |dy| below a threshold (no-op scroll).
- **Navigation error / timeout** — action led to navigation timeout or load failure.

For any of these: apply a **small penalty** (e.g. -0.1) and **continue** the episode. Do **not** set done=True. The episode ends only on success, stop, or max_steps.

---

## 3. Reward shaping: sparse and monotonic

- **+10** on success (when success checker passes).
- **-0.02** per step (step cost).
- **At most one or two** small bonuses, e.g.:
  - “Correct domain reached” (+1 or similar),
  - “Target query/text appears” (+1 or similar).

Avoid many small bonuses or complex shaping so the reward doesn’t effectively hand-code the policy. Invalid-action penalty is a separate, fixed small penalty (not “progress” shaping).

---

## 4. Stop: terminate episode, then run success checker

- **stop is not a no-op.** When the agent outputs **stop**, the episode **ends** (done=True).
- After stop, run the **success checker** on the current page and set reward accordingly (e.g. +10 if success, else no success bonus). So “stop” means “I’m done; grade this state.”

---

## 5. New browser context per episode

- Do **not** launch a new browser process every episode.
- On **reset**: create a **new context** (and new page) within the same browser, use it for the episode, then dispose when done or on next reset. This gives fresh cookies/session/storage per task and avoids cross-episode leakage without the cost of a new browser.

---

## 6. Log screenshots during rollouts

- Even when the policy is DOM-only, **capture and log screenshots** at step (or at key steps / on done) during rollouts.
- Use for debugging and for later vision ablations; keep the pipeline ready for when screenshots are added to the state.

---

## Summary table

| Topic | Decision |
|-------|----------|
| State | Policy input format; snapshot = meta + elements; compact_dom + tokenizer. |
| Browser | One process; **new context + page per episode** on reset. |
| Step | Execute → invalid check (penalize, continue) → capture state → done/success/stop → reward → rich info. |
| Invalid actions | Explicit list; small penalty; **continue** episode. |
| Stop | **Terminates** episode; success checker decides final reward. |
| Reward | Sparse: +10 success, -0.02 step, 1–2 small bonuses max. Use `rewards.compute_step_reward()`. |
| Info | raw url, title, success_reason, timeout, invalid_action, snapshot_meta. |
| Logging | Trajectory: **obs, action, reward, done** (trainer adds logprob, value for PPO). Screenshots: `{task_id}_{episode_id}_step_{step}.png`. |
| TYPE (v1) | Treated as invalid (INVALID_PENALTY); not in effective action space. |
| Termination order | success → **offsite** → stop → timeout (offsite before stop to avoid penalty avoidance). |
