# bc_ppo: Browser env + rewards for PPO

Live browser environment and reward model for PPO finetuning after BC. See [tasks.md](tasks.md) and [env_design.md](env_design.md).

## Layout

- **rewards.py** — Constants (SUCCESS_BONUS, STEP_PENALTY, etc.), `is_offsite()`, `compute_step_reward()`. Import this for reward logic.
- **checkers.py** — Success checkers and progress rules per task (e.g. task 18, 19). Registry by `task_id`.
- **tasks.yaml** — Task manifest: `task_id`, `instruction`, `start_url`, `allowed_domains`, `max_steps`.
- **tasks_loader.py** — Loads `tasks.yaml` (requires PyYAML), `get_task(tasks, task_id, variant_id)`.
- **env.py** — `BrowserEnv`: `reset(task_id, variant_id)`, `step(action)`, termination precedence, invalid actions, rich `info`.
- **rollout.py** — `RolloutBuffer` and `RolloutCollector`: collect episodes with (obs, action, logprob, value, reward, done, next_obs). Uses masked action-type (click/scroll/stop) and factorized logprob; see [ppo_v1_design.md](ppo_v1_design.md).

## Dependencies

- **Playwright** (browser): `pip install playwright && playwright install chromium`
- **PyYAML** (task manifest): `pip install pyyaml`
- Repo root on `PYTHONPATH` so `action_predictor`, `compact_dom`, `baseline` resolve.

## Usage

```python
from bc_ppo.env import BrowserEnv

env = BrowserEnv(headless=True, screenshot_dir=Path("bc_ppo/screenshots"))
state, info = env.reset("18")  # task_id 18
# state = dict with input_ids, attention_mask, image, dom_features (policy input)
action = {"action_type": 0, "click_xy": (0.5, 0.5), "scroll": (0.0, 0.0)}
next_state, reward, done, info = env.step(action)
# info: raw_url, raw_title, success_reason, timeout, invalid_action, snapshot_meta, trajectory (if done)
# trajectory entries: obs, action, reward, done (PPO trainer adds logprob and value when collecting rollouts)
env.close()
```

## Reward (rewards.py)

- **SUCCESS_BONUS** = +10.0  
- **STEP_PENALTY** = -0.02  
- **INVALID_PENALTY** = -0.10  
- **OFFSITE_PENALTY** = -1.00  
- **PROGRESS_BONUS_1** = +1.0 (first time target page/section)  
- **PROGRESS_BONUS_2** = +1.0 (first time target text/query appears)  

Invalid actions (including TYPE in v1) do not terminate the episode. Termination order: success → offsite → stop → timeout (offsite before stop so the agent cannot avoid OFFSITE_PENALTY by stopping after going offsite).
