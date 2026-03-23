#!/usr/bin/env python3
"""
End-to-end RL GUI agent training (final): BC -> PPO on BC-mirrored tasks.

Same as end_to_end.py except PPO online uses tasks derived from the BC data:
- Task descriptions and start URLs are read from the first line (session_start)
  of each events.jsonl in the trajectory folders.
- A bc_tasks.yaml is written with one task per trajectory (task_id bc_0, bc_1, ...).
- PPO is run with task_id="all" so each episode samples a random BC-derived task.

Offline PPO can use an LLM as a judge to score progress from compressed DOM.
Use --use_llm_judge to enable. Requires OPENAI_API_KEY.

Optional evaluation (--run_eval): after training, the LLM generates evaluation
tasks it thinks the agent can do; we run both the BC and PPO policies on those
tasks in the browser, then the LLM judges each trajectory and counts successes
for both models.

Usage:
  python end_to_end_final.py --data_root ... --output_dir end_to_end_final_out
  python end_to_end_final.py --ppo_mode offline --use_llm_judge --run_eval
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

# Repo root
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bc_pipeline import find_events_files
from behavior_cloning.train_behavior_cloning import (
    load_events,
    parse_trajectory,
    state_to_dom_features,
    action_to_targets,
    train_step,
)
from action_predictor import (
    PolicyConfig,
    TextConditionedGUIPolicy,
    imitation_loss,
)


# ---------------------------------------------------------------------------
# 0. BC task extraction (first line of each events.jsonl)
# ---------------------------------------------------------------------------

def _domain_from_url(url: str) -> str:
    """Extract domain from URL for allowed_domains (e.g. https://www.google.com/search -> google.com)."""
    if not url or not url.strip():
        return "example.com"
    url = url.strip().lower()
    if "://" in url:
        url = url.split("://", 1)[1]
    host = url.split("/")[0]
    if host.startswith("www."):
        host = host[4:]
    return host or "example.com"


def extract_bc_tasks_from_events(event_paths: List[Path]) -> List[Dict[str, Any]]:
    """
    Read the first line (session_start) of each events.jsonl and build a task dict
    mirroring tasks.yaml format: task_id, instruction, start_url, allowed_domains, max_steps.
    One task per trajectory; task_id = bc_0, bc_1, ...
    """
    tasks: List[Dict[str, Any]] = []
    for i, path in enumerate(sorted(event_paths)):
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                first = f.readline()
            if not first.strip():
                continue
            ev = json.loads(first)
            if ev.get("type") != "session_start":
                continue
            task_str = ev.get("task") or "Complete the task."
            url = ev.get("url") or "https://example.com"
            domain = _domain_from_url(url)
            tasks.append({
                "task_id": f"bc_{i}",
                "instruction": task_str[:200],
                "start_url": url,
                "allowed_domains": [domain],
                "max_steps": 50,
            })
        except (json.JSONDecodeError, OSError):
            continue
    return tasks


# ---------------------------------------------------------------------------
# 0b. LLM judge: progress from compressed DOM (trajectory-style state)
# ---------------------------------------------------------------------------

def compress_dom_for_llm(
    state_dict: Dict[str, Any],
    max_elements: int = 30,
    max_text_len: int = 100,
) -> str:
    """
    Compress a trajectory-style state (url, title, scroll, elements) into a short
    string for the LLM. Elements have t (tag), txt (text/label), optional x,y,w,h.
    """
    url = (state_dict.get("url") or "").strip()
    title = (state_dict.get("title") or "").strip()[:200]
    scroll = state_dict.get("scroll") or {}
    sx = scroll.get("x", 0)
    sy = scroll.get("y", 0)
    lines = [f"URL: {url}", f"Title: {title}", f"Scroll: ({sx}, {sy})"]
    elements = state_dict.get("elements") or state_dict.get("nodes") or []
    for i, el in enumerate(elements[:max_elements]):
        tag = (el.get("t") or el.get("tag") or "?").strip()
        text = (el.get("txt") or el.get("label") or (el.get("attrs") or {}).get("value") or "").strip()
        if isinstance(text, str) and len(text) > max_text_len:
            text = text[:max_text_len] + "..."
        lines.append(f"  {tag}: {text}")
    return "\n".join(lines)


def llm_judge_progress(
    task: Optional[str],
    state_dict: Dict[str, Any],
    *,
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
) -> float:
    """
    Ask the LLM to score how much the current DOM state shows progress toward the task.
    Returns a float in [0.0, 1.0]: 0 = no progress, 1 = task accomplished.
    Uses OpenAI if available; otherwise returns 0.0.
    """
    import os
    try:
        import openai
    except ImportError:
        return 0.0
    dom_summary = compress_dom_for_llm(state_dict)
    instruction = (task or "Complete the task.")[:300]
    prompt = f"""You are judging a browser state for progress toward a user task.

Task: {instruction}

Current page (compressed DOM):
{dom_summary}

Score how much this page state shows progress toward the task. Reply with a single number from 0.0 to 1.0:
- 0.0: no relevant progress (wrong site, blank, or unrelated content)
- 0.3-0.5: some progress (e.g. on the right site or search box visible)
- 0.6-0.8: clear progress (e.g. search results, form filled, target visible)
- 1.0: task accomplished (goal clearly achieved)

Reply with only the number, e.g. 0.7"""

    try:
        client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        if not client.api_key:
            return 0.0
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10,
        )
        text = (resp.choices[0].message.content or "").strip()
        for part in text.replace(",", " ").split():
            try:
                v = float(part)
                return max(0.0, min(1.0, v))
            except ValueError:
                continue
        return 0.0
    except Exception:
        return 0.0


def compute_trajectory_rewards_with_llm_judge(
    task: Optional[str],
    states: List[Dict[str, Any]],
    actions: List[Dict[str, Any]],
    judge_fn: Any,
    w_step_cost: float = -0.01,
    w_forward: float = 0.5,
    max_steps_to_judge: Optional[int] = None,
) -> List[float]:
    """
    Compute per-step rewards using LLM judge progress on compressed DOM.
    r_t = w_step_cost * step_penalty + w_forward * (progress_after - progress_before).
    progress_after = judge(state at t+1), progress_before = judge(state at t).
    """
    T = len(actions)
    rewards = []
    cap = max_steps_to_judge if max_steps_to_judge is not None else T
    for t in range(T):
        if t >= cap:
            rewards.append(w_step_cost)
            continue
        st_before = states[min(t, len(states) - 1)]
        st_after = states[min(t + 1, len(states) - 1)]
        try:
            progress_before = judge_fn(task, st_before)
            progress_after = judge_fn(task, st_after)
        except Exception:
            progress_before = 0.0
            progress_after = 0.0
        delta = progress_after - progress_before
        r = w_step_cost + w_forward * delta
        rewards.append(r)
    return rewards


def write_bc_tasks_yaml(tasks: List[Dict[str, Any]], out_path: Path) -> Path:
    """Write task list to YAML in the same format as bc_ppo/tasks.yaml."""
    try:
        import yaml
    except ImportError:
        raise RuntimeError("PyYAML required: pip install pyyaml")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.dump(tasks, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    return out_path


# ---------------------------------------------------------------------------
# 0c. LLM evaluation: generate eval tasks, run policies, judge success
# ---------------------------------------------------------------------------

def snapshot_to_state_dict(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Convert env snapshot (meta + elements from capture_snapshot) to trajectory-style state for LLM judge."""
    meta = snapshot.get("meta") or {}
    elements_raw = snapshot.get("elements") or []
    scroll = meta.get("scroll") or {"x": 0, "y": 0}
    elements = []
    for el in elements_raw:
        bbox = el.get("bbox") or {}
        elements.append({
            "t": el.get("tag"),
            "txt": (el.get("label") or (el.get("attrs") or {}).get("value") or ""),
            "x": bbox.get("x", 0),
            "y": bbox.get("y", 0),
            "w": bbox.get("width", 0),
            "h": bbox.get("height", 0),
        })
    return {
        "url": meta.get("url", ""),
        "title": meta.get("title", ""),
        "scroll": scroll,
        "elements": elements,
    }


def llm_generate_eval_tasks(
    bc_tasks: List[Dict[str, Any]],
    num_tasks: int = 5,
    *,
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Ask the LLM to generate evaluation tasks (instruction + start_url) that the
    PPO-updated model might be able to do, given examples of BC training tasks.
    Returns list of {instruction, start_url} (we add task_id and allowed_domains when writing yaml).
    """
    import os
    try:
        import openai
    except ImportError:
        return []
    summary_lines = []
    for i, t in enumerate(bc_tasks[:15]):
        summary_lines.append(f"  - {t.get('instruction', '')[:80]} (start: {t.get('start_url', '')[:50]})")
    summary = "\n".join(summary_lines)
    prompt = f"""You are generating evaluation tasks for a browser automation agent. The agent was trained on tasks like these (instruction + start URL):

{summary}

Generate exactly {num_tasks} new evaluation tasks. Each task should be similar in difficulty and style (instruction + a start URL). The agent will be evaluated by starting at the URL and trying to complete the instruction. Use real, reachable URLs (e.g. google.com, wikipedia.org, amazon.com).

Reply with a JSON array of objects, each with keys "instruction" and "start_url". No other text.
Example: [{{"instruction": "Search Google for the weather in Paris", "start_url": "https://www.google.com"}}, ...]"""

    try:
        client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        if not client.api_key:
            return []
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=800,
        )
        text = (resp.choices[0].message.content or "").strip()
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        out = json.loads(text)
        if not isinstance(out, list):
            return []
        tasks = []
        for i, item in enumerate(out[:num_tasks]):
            if isinstance(item, dict) and item.get("instruction") and item.get("start_url"):
                tasks.append({
                    "task_id": f"eval_{i}",
                    "instruction": str(item["instruction"])[:200],
                    "start_url": str(item["start_url"]).strip(),
                    "allowed_domains": [_domain_from_url(str(item["start_url"]))],
                    "max_steps": 30,
                })
        return tasks
    except Exception:
        return []


def run_policy_episode(
    env: Any,
    policy: Any,
    task_id: str,
    max_steps: int,
    device: torch.device,
    instruction: str,
    *,
    std_click: float = 0.2,
    std_scroll: float = 1.0,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Run policy for one episode. Returns (trajectory_state_dicts, done_reason).
    trajectory_state_dicts are in trajectory format for LLM judge.
    """
    from action_predictor import sample_action_ppo_v1

    def _to_device(x: Dict[str, torch.Tensor], dev: torch.device) -> Dict[str, torch.Tensor]:
        return {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in x.items()}

    def _to_cpu(x: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in x.items()}

    obs, info = env.reset(task_id)
    trajectory: List[Dict[str, Any]] = []
    snap = getattr(env, "_last_snapshot", None)
    if snap:
        trajectory.append(snapshot_to_state_dict(snap))
    obs = _to_device(obs, device)
    done_reason = "timeout"
    for _ in range(max_steps - 1):
        policy.eval()
        with torch.no_grad():
            outputs = policy(
                input_ids=obs["input_ids"],
                attention_mask=obs["attention_mask"],
                image=obs["image"],
                dom_features=obs["dom_features"],
            )
            action, _ = sample_action_ppo_v1(outputs, std_click=std_click, std_scroll=std_scroll)
        action_cpu = _to_cpu(action)
        next_obs, reward, done, info = env.step(action_cpu)
        snap = getattr(env, "_last_snapshot", None)
        if snap:
            trajectory.append(snapshot_to_state_dict(snap))
        done_reason = info.get("success_reason") or "timeout"
        if done:
            break
        obs = _to_device(next_obs, device)
    return trajectory, done_reason


def run_llm_evaluation(
    bc_checkpoint_path: Path,
    ppo_checkpoint_path: Optional[Path],
    bc_tasks: List[Dict[str, Any]],
    output_dir: Path,
    num_eval_tasks: int = 10,
    max_steps_per_episode: int = 50,
    llm_model: str = "gpt-4o-mini",
    success_threshold: float = 0.3,
    headless: bool = True,
    use_bc_tasks: bool = False,
) -> None:
    """
    Run BC and PPO policies on eval tasks, judge final state with LLM, count successes.
    If use_bc_tasks is True, use the first num_eval_tasks from bc_tasks (same style as BC training).
    Otherwise generate eval tasks via LLM from bc_tasks.
    """
    import os
    from bc_ppo.env import BrowserEnv
    from action_predictor import PolicyConfig, TextConditionedGUIPolicy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if use_bc_tasks and bc_tasks:
        eval_tasks = []
        for i, t in enumerate(bc_tasks[:num_eval_tasks]):
            eval_tasks.append({
                "task_id": f"eval_{i}",
                "instruction": t.get("instruction", ""),
                "start_url": t.get("start_url", "https://example.com"),
                "allowed_domains": t.get("allowed_domains", ["example.com"]),
                "max_steps": max_steps_per_episode,
            })
        print(f"[Eval] Using {len(eval_tasks)} BC tasks as eval tasks (same style as training)")
    else:
        eval_tasks = llm_generate_eval_tasks(bc_tasks, num_tasks=num_eval_tasks, model=llm_model)
        if not eval_tasks:
            print("[Eval] No eval tasks generated by LLM (check OPENAI_API_KEY). Skipping evaluation.")
            return
        print(f"[Eval] Generated {len(eval_tasks)} eval tasks via LLM")
    eval_yaml = output_dir / "eval_tasks.yaml"
    write_bc_tasks_yaml(eval_tasks, eval_yaml)
    print(f"[Eval] Wrote {eval_yaml} (success_threshold={success_threshold}, headless={headless})")
    if eval_tasks:
        print(f"[Eval] First task instruction (sanity check): {repr(eval_tasks[0].get('instruction', '')[:80])}...")

    env = BrowserEnv(tasks_path=eval_yaml, headless=headless)
    task_ids = [str(t["task_id"]) for t in eval_tasks]

    def _load_policy(ckpt_path: Path) -> Tuple[Any, Any]:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config")
        if cfg is None:
            config = PolicyConfig(use_dom=True)
        elif isinstance(cfg, dict):
            config = PolicyConfig(**cfg)
        else:
            config = cfg
        policy = TextConditionedGUIPolicy(config).to(device)
        policy.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        return policy, config

    def _evaluate(policy: Any, name: str) -> Tuple[int, List[bool]]:
        successes: List[bool] = []
        for i, tid in enumerate(task_ids):
            instruction = next((t.get("instruction", "") for t in eval_tasks if str(t.get("task_id")) == tid), "")
            if i == 0:
                print(f"  [{name}] Running first task: instruction={repr(instruction[:60])}...")
            try:
                traj, reason = run_policy_episode(
                    env, policy, tid, max_steps_per_episode, device, instruction
                )
                if not traj:
                    score = 0.0
                else:
                    score = llm_judge_progress(instruction, traj[-1], model=llm_model)
                ok = score >= success_threshold
                successes.append(ok)
                print(f"  [{name}] task {tid}: score={score:.2f} success={ok} (reason={reason})")
            except Exception as e:
                print(f"  [{name}] task {tid}: error {e}")
                successes.append(False)
        return sum(successes), successes

    print("[Eval] Evaluating BC policy...")
    bc_policy, _ = _load_policy(bc_checkpoint_path)
    bc_success_count, bc_successes = _evaluate(bc_policy, "BC")
    print(f"[Eval] BC: {bc_success_count}/{len(task_ids)} tasks successful (threshold={success_threshold})")

    if ppo_checkpoint_path and ppo_checkpoint_path.exists():
        print("[Eval] Evaluating PPO policy...")
        ppo_policy, _ = _load_policy(ppo_checkpoint_path)
        ppo_success_count, ppo_successes = _evaluate(ppo_policy, "PPO")
        print(f"[Eval] PPO: {ppo_success_count}/{len(task_ids)} tasks successful (threshold={success_threshold})")
    else:
        ppo_success_count = None

    env.close()
    print("[Eval] Summary:")
    print(f"  BC  model: {bc_success_count}/{len(task_ids)} successes")
    if ppo_success_count is not None:
        print(f"  PPO model: {ppo_success_count}/{len(task_ids)} successes")


# ---------------------------------------------------------------------------
# 1. Data discovery and aggregation
# ---------------------------------------------------------------------------

def aggregate_transitions_from_event_paths(
    event_paths: List[Path],
) -> List[Tuple[Optional[str], Dict[str, Any]]]:
    """
    Load each events.jsonl, parse to (task, transitions), and return a flat list
    of (task, transition) so each transition carries its task for batching.
    """
    out: List[Tuple[Optional[str], Dict[str, Any]]] = []
    for path in event_paths:
        if not path.exists():
            continue
        events = load_events(path)
        task, transitions = parse_trajectory(events)
        for tr in transitions:
            out.append((task, tr))
    return out


def build_batch_multi_task(
    transitions_with_task: List[Tuple[Optional[str], Dict[str, Any]]],
    config: PolicyConfig,
    device: torch.device,
    use_placeholder_image: bool = True,
) -> Optional[Dict[str, torch.Tensor]]:
    """
    Build a single batch from a list of (task, transition) with per-row task
    for input_ids (instruction encoding).
    """
    if not transitions_with_task:
        return None
    B = len(transitions_with_task)
    T = config.text_max_len
    H = W = config.image_size
    vocab_size = config.vocab_size
    max_type_tokens = config.max_type_tokens

    # Per-row instruction token ids from task string (same scheme as build_batch)
    input_ids_list = []
    for task, _ in transitions_with_task:
        instruction = (task or "Complete the task.")[:64]
        token_ids = [min(ord(c) % vocab_size, vocab_size - 1) for c in instruction[:T]]
        token_ids = token_ids + [0] * (T - len(token_ids))
        input_ids_list.append(token_ids)
    input_ids = torch.tensor(input_ids_list, dtype=torch.long, device=device)
    attention_mask = torch.ones(B, T, device=device)

    image = torch.randn(B, 3, H, W, device=device) if use_placeholder_image else torch.zeros(B, 3, H, W, device=device)

    dom_list = []
    for _, tr in transitions_with_task:
        dom_list.append(state_to_dom_features(tr["state_before"], config.dom_input_dim))
    dom_features = torch.cat(dom_list, dim=0).to(device)

    action_types = []
    click_xy_list = []
    scroll_list = []
    type_ids_list = []
    type_mask_list = []
    for _, tr in transitions_with_task:
        act = tr["action"]
        atype, click_xy, scroll_xy, type_ids, type_mask = action_to_targets(act)
        action_types.append(atype)
        click_xy_list.append(click_xy if click_xy is not None else torch.zeros(1, 2))
        scroll_list.append(scroll_xy if scroll_xy is not None else torch.zeros(1, 2))
        type_ids_list.append(type_ids if type_ids is not None else torch.zeros(1, max_type_tokens, dtype=torch.long))
        type_mask_list.append(type_mask if type_mask is not None else torch.zeros(1, max_type_tokens))

    action_type = torch.tensor(action_types, dtype=torch.long, device=device)
    click_xy_target = torch.cat(click_xy_list, dim=0).to(device)
    scroll_target = torch.cat(scroll_list, dim=0).to(device)
    type_token_targets = torch.cat(type_ids_list, dim=0).to(device)
    type_token_mask = torch.cat(type_mask_list, dim=0).to(device)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "image": image,
        "dom_features": dom_features,
        "action_type": action_type,
        "click_xy_target": click_xy_target,
        "scroll_target": scroll_target,
        "type_token_targets": type_token_targets,
        "type_token_mask": type_token_mask,
    }


# ---------------------------------------------------------------------------
# 2. Behavior cloning phase
# ---------------------------------------------------------------------------

def run_bc_training(
    transitions_with_task: List[Tuple[Optional[str], Dict[str, Any]]],
    output_path: Path,
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 1e-4,
    seed: int = 42,
) -> Path:
    if not transitions_with_task:
        raise ValueError("No transitions to train on")
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PolicyConfig(use_dom=True)
    model = TextConditionedGUIPolicy(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    indices = list(range(len(transitions_with_task)))
    step = 0
    for epoch in range(epochs):
        random.shuffle(indices)
        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            batch_data = [transitions_with_task[j] for j in batch_idx]
            batch = build_batch_multi_task(batch_data, config, device, use_placeholder_image=True)
            if batch is None:
                continue
            loss_dict = train_step(model, batch, optimizer, config, device)
            step += 1
            if step % 10 == 0:
                print(f"[BC] Epoch {epoch} step {step} loss={loss_dict.get('total', 0):.4f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config}, output_path)
    print(f"[BC] Saved checkpoint to {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# 3. PPO phase: online (BC-derived tasks, variety) or offline
# ---------------------------------------------------------------------------

def run_ppo_online(
    bc_checkpoint: Path,
    output_dir: Path,
    tasks_path: Optional[Path] = None,
    task_id: str = "all",
    n_episodes: int = 4,
    num_updates: int = 5,
    ppo_epochs: int = 4,
    lr: float = 3e-5,
    headless: bool = False,
    seed: int = 42,
) -> None:
    """
    Run PPO with BrowserEnv. If tasks_path is set, use that YAML (BC-derived tasks)
    and task_id="all" so each episode samples a random task from that list.
    """
    from bc_ppo.train_ppo import run_ppo_training
    args = argparse.Namespace(
        bc_checkpoint=bc_checkpoint,
        out_dir=output_dir,
        tasks_path=tasks_path,
        task_id=task_id,
        n_episodes=n_episodes,
        num_updates=num_updates,
        lr=lr,
        gamma=0.99,
        lam=0.95,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        ppo_epochs=ppo_epochs,
        minibatch_size=32,
        std_click=0.2,
        std_scroll=1.0,
        headless=headless,
        seed=seed,
    )
    run_ppo_training(args)


def run_ppo_offline(
    event_paths: List[Path],
    bc_checkpoint: Path,
    output_path: Path,
    w_success: float = 1.0,
    w_step_cost: float = -0.01,
    w_forward: float = 0.5,
    ppo_epochs: int = 2,
    lr: float = 3e-5,
    seed: int = 42,
    use_llm_judge: bool = False,
    llm_judge_model: str = "gpt-4o-mini",
    llm_judge_max_steps: Optional[int] = None,
) -> None:
    """
    Offline PPO over trajectory data: load each events.jsonl, compute rewards,
    run policy forward for logits/values, then PPO updates.
    If use_llm_judge is True, rewards use LLM judge on compressed DOM (trajectory state)
    to score progress toward the task; otherwise use stub rewards (step cost + zero forward).
    """
    from ppo.dom_eval.ppo_dom_trajectory import (
        load_trajectory,
        compute_trajectory_rewards,
        compute_returns,
        RewardWeights,
    )
    from action_predictor import action_log_prob_ppo_v1, entropy_action_type_ppo_v1

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = RewardWeights(w_success=w_success, w_step_cost=w_step_cost, w_forward=w_forward)

    ckpt = torch.load(bc_checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config")
    if cfg is None:
        config = PolicyConfig(use_dom=True)
    elif isinstance(cfg, dict):
        config = PolicyConfig(**cfg)
    else:
        config = cfg
    policy = TextConditionedGUIPolicy(config).to(device)
    policy.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)

    all_obs: List[Dict[str, torch.Tensor]] = []
    all_actions: List[Dict[str, torch.Tensor]] = []
    all_returns: List[torch.Tensor] = []
    all_old_logprob: List[torch.Tensor] = []

    vocab_size = config.vocab_size
    text_max_len = config.text_max_len

    def _tokenize_task(task: Optional[str]) -> torch.Tensor:
        instruction = (task or "Complete the task.")[:64]
        token_ids = [min(ord(c) % vocab_size, vocab_size - 1) for c in instruction[:text_max_len]]
        token_ids = token_ids + [0] * (text_max_len - len(token_ids))
        return torch.tensor([token_ids], dtype=torch.long)

    def _judge_fn(t: Optional[str], state: Dict[str, Any]) -> float:
        return llm_judge_progress(t, state, model=llm_judge_model)

    for events_path in event_paths:
        if not events_path.exists():
            continue
        task, states, actions = load_trajectory(events_path)
        if not actions:
            continue
        if use_llm_judge:
            rewards = compute_trajectory_rewards_with_llm_judge(
                task, states, actions, _judge_fn,
                w_step_cost=weights.w_step_cost,
                w_forward=weights.w_forward,
                max_steps_to_judge=llm_judge_max_steps,
            )
        else:
            rewards = compute_trajectory_rewards(states, actions, task, weights)
        returns = compute_returns(rewards)
        returns_t = torch.tensor(returns, dtype=torch.float32)

        for t in range(len(actions)):
            st = states[min(t, len(states) - 1)]
            at = actions[t]
            dom_feat = state_to_dom_features(st, config.dom_input_dim)
            input_ids = _tokenize_task(task).to(device)
            attention_mask = (input_ids != 0).long().to(device)
            image = torch.zeros(1, 3, config.image_size, config.image_size, device=device)
            obs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "image": image,
                "dom_features": dom_feat.to(device),
            }
            with torch.no_grad():
                out = policy(**obs)
                atype_int = 3
                if at.get("type") == "mouse_click":
                    atype_int = 0
                elif at.get("type") in ("text_input", "key_down"):
                    atype_int = 1
                elif at.get("type") == "mouse_scroll":
                    atype_int = 2
                action_type = torch.tensor([[atype_int]], dtype=torch.long, device=device)
                click_xy = torch.tensor([[0.0, 0.0]], device=device)
                scroll = torch.tensor([[0.0, 0.0]], device=device)
                if atype_int == 0 and "x" in at and "y" in at:
                    click_xy = torch.tensor([[at["x"] / 1440.0, at["y"] / 900.0]], device=device)
                elif atype_int == 2:
                    scroll = torch.tensor([[float(at.get("dx", 0)), float(at.get("dy", 0))]], device=device)
                lp = action_log_prob_ppo_v1(out, action_type, click_xy, scroll, std_click=0.2, std_scroll=1.0)
            all_obs.append(obs)
            all_actions.append({
                "action_type": action_type,
                "click_xy": click_xy,
                "scroll": scroll,
            })
            all_returns.append(returns_t[t].unsqueeze(0))
            all_old_logprob.append(lp.detach())

    if not all_obs:
        print("[PPO offline] No trajectory steps collected. Skipping offline PPO.")
        return

    B = len(all_obs)
    input_ids = torch.cat([o["input_ids"] for o in all_obs], dim=0)
    attention_mask = torch.cat([o["attention_mask"] for o in all_obs], dim=0)
    image = torch.cat([o["image"] for o in all_obs], dim=0)
    dom_features = torch.cat([o["dom_features"] for o in all_obs], dim=0)
    action_type = torch.cat([a["action_type"] for a in all_actions], dim=0)
    click_xy = torch.cat([a["click_xy"] for a in all_actions], dim=0)
    scroll = torch.cat([a["scroll"] for a in all_actions], dim=0)
    returns_tensor = torch.cat(all_returns, dim=0).to(device)
    old_logprob = torch.cat(all_old_logprob, dim=0).to(device)

    policy.train()
    for epoch in range(ppo_epochs):
        perm = torch.randperm(B, device=device)
        for start in range(0, B, 32):
            idx = perm[start : start + 32]
            if len(idx) == 0:
                continue
            mb_input_ids = input_ids[idx]
            mb_attention_mask = attention_mask[idx]
            mb_image = image[idx]
            mb_dom = dom_features[idx]
            mb_at = action_type[idx]
            mb_click = click_xy[idx]
            mb_scroll = scroll[idx]
            mb_returns = returns_tensor[idx]
            mb_old_lp = old_logprob[idx]

            out = policy(
                input_ids=mb_input_ids,
                attention_mask=mb_attention_mask,
                image=mb_image,
                dom_features=mb_dom,
            )
            new_lp = action_log_prob_ppo_v1(out, mb_at, mb_click, mb_scroll, std_click=0.2, std_scroll=1.0)
            values = out["value"].squeeze(-1)
            ratio = torch.exp(new_lp - mb_old_lp)
            adv = mb_returns - values.detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * (values - mb_returns).pow(2).mean()
            ent = entropy_action_type_ppo_v1(out["action_type_logits"]).mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * ent
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": policy.state_dict(),
        "config": config,
    }, output_path)
    print(f"[PPO offline] Saved checkpoint to {output_path}")


# ---------------------------------------------------------------------------
# 4. DPO phase: collect preferences + placeholder train_dpo
# ---------------------------------------------------------------------------

def collect_preferences(
    event_paths: List[Path],
    output_path: Path,
    max_pairs: int = 20,
) -> Path:
    try:
        from dpo_with_llm_as_a_preference.llm_ranker import load_trajectory_from_events, rank_with_llm
    except ImportError:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            pass
        return output_path
    if len(event_paths) < 2:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            pass
        return output_path
    records = []
    pairs = min(max_pairs, len(event_paths) * (len(event_paths) - 1) // 2)
    for _ in range(pairs):
        i, j = random.sample(range(len(event_paths)), 2)
        path_a, path_b = event_paths[i], event_paths[j]
        task_a, trans_a = load_trajectory_from_events(path_a)
        task_b, trans_b = load_trajectory_from_events(path_b)
        traj_a = [t.get("action", t) for t in trans_a]
        traj_b = [t.get("action", t) for t in trans_b]
        task = task_a or task_b
        pref = rank_with_llm(traj_a, traj_b, task=task)
        records.append({"trajectory_a": str(path_a), "trajectory_b": str(path_b), "task": task, "preference": pref})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[DPO] Wrote {len(records)} preference pairs to {output_path}")
    return output_path


def train_dpo(preferences_path: Path, bc_or_ppo_checkpoint: Path, output_path: Path) -> None:
    if preferences_path.exists():
        n = sum(1 for _ in preferences_path.open())
        print(f"[DPO] Loaded {n} preference pairs from {preferences_path}")
    print("[DPO] DPO training not implemented.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write('{"dpo": "not_implemented"}\n')


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end RL GUI (final): BC -> PPO on BC-mirrored tasks")
    p.add_argument("--data_root", type=Path, default=Path("behavior_cloning/current_work/final_code"), help="Directory under which to find all events.jsonl")
    p.add_argument("--output_dir", type=Path, default=Path("end_to_end_final_out"), help="BC/PPO checkpoints and bc_tasks.yaml")
    p.add_argument("--bc_epochs", type=int, default=5, help="BC training epochs (more = stronger prior)")
    p.add_argument("--bc_batch_size", type=int, default=8)
    p.add_argument("--bc_lr", type=float, default=1e-4)
    p.add_argument("--bc_output", type=Path, default=None)
    p.add_argument("--ppo_mode", choices=("online", "offline", "skip"), default="online", help="online = PPO on BC-derived tasks (variety); offline = trajectory PPO; skip = BC only")
    p.add_argument("--ppo_epochs", type=int, default=4)
    p.add_argument("--n_episodes", type=int, default=4)
    p.add_argument("--num_updates", type=int, default=5)
    p.add_argument("--ppo_lr", type=float, default=3e-5)
    p.add_argument("--w_success", type=float, default=1.0)
    p.add_argument("--w_step_cost", type=float, default=-0.01)
    p.add_argument("--w_forward", type=float, default=0.5, help="Weight for forward/progress reward")
    p.add_argument("--use_llm_judge", action="store_true", help="Use LLM to judge progress from compressed DOM (offline PPO)")
    p.add_argument("--llm_judge_model", type=str, default="gpt-4o-mini", help="Model for LLM judge (e.g. gpt-4o-mini)")
    p.add_argument("--llm_judge_max_steps", type=int, default=None, help="Max steps per trajectory to call LLM (saves API cost)")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--run_dpo", action="store_true")
    p.add_argument("--run_eval", action="store_true", help="After PPO: run BC and PPO on eval tasks, LLM judges and count successes")
    p.add_argument("--num_eval_tasks", type=int, default=10, help="Number of eval tasks")
    p.add_argument("--eval_max_steps", type=int, default=50, help="Max steps per eval episode")
    p.add_argument("--eval_success_threshold", type=float, default=0.3, help="LLM progress score >= this counts as success (e.g. 0.3 = some progress)")
    p.add_argument("--eval_use_bc_tasks", action="store_true", help="Use first N BC tasks as eval tasks (same style as training) instead of LLM-generated")
    p.add_argument("--show_eval_browser", action="store_true", help="Show browser window during eval (headless=False) so you can watch the agent")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bc_output = args.bc_output or (args.output_dir / "bc_checkpoint.pt")

    # 1. Discover events
    event_paths = find_events_files(args.data_root)
    if not event_paths:
        print(f"No events.jsonl files found under {args.data_root}. Point --data_root to trajectory dirs with events.jsonl.")
        sys.exit(1)
    print(f"[Data] Found {len(event_paths)} events.jsonl files")

    # 2. Build BC-derived tasks for PPO (from first line of each events.jsonl)
    bc_tasks = extract_bc_tasks_from_events(event_paths)
    bc_tasks_path = args.output_dir / "bc_tasks.yaml"
    if bc_tasks:
        write_bc_tasks_yaml(bc_tasks, bc_tasks_path)
        print(f"[Tasks] Wrote {len(bc_tasks)} BC-derived tasks to {bc_tasks_path}")
    else:
        bc_tasks_path = None

    # 3. Aggregate and BC
    transitions_with_task = aggregate_transitions_from_event_paths(event_paths)
    if not transitions_with_task:
        print("No transitions parsed from events. Exiting.")
        sys.exit(1)
    print(f"[BC] Aggregated {len(transitions_with_task)} transitions")
    run_bc_training(
        transitions_with_task,
        bc_output,
        epochs=args.bc_epochs,
        batch_size=args.bc_batch_size,
        lr=args.bc_lr,
        seed=args.seed,
    )

    # 4. PPO: online on BC tasks (variety) or offline
    if args.ppo_mode == "online":
        if bc_tasks_path and bc_tasks_path.exists():
            run_ppo_online(
                bc_checkpoint=bc_output,
                output_dir=args.output_dir,
                tasks_path=bc_tasks_path,
                task_id="all",
                n_episodes=args.n_episodes,
                num_updates=args.num_updates,
                ppo_epochs=args.ppo_epochs,
                lr=args.ppo_lr,
                headless=args.headless,
                seed=args.seed,
            )
        else:
            print("[PPO] No bc_tasks.yaml; skipping online PPO. Use --ppo_mode offline or add trajectories with session_start.")
    elif args.ppo_mode == "offline":
        if args.use_llm_judge:
            print("[PPO offline] Using LLM judge on compressed DOM for progress reward")
        run_ppo_offline(
            event_paths=event_paths,
            bc_checkpoint=bc_output,
            output_path=args.output_dir / "ppo_checkpoint.pt",
            w_success=args.w_success,
            w_step_cost=args.w_step_cost,
            w_forward=args.w_forward,
            ppo_epochs=args.ppo_epochs,
            lr=args.ppo_lr,
            seed=args.seed,
            use_llm_judge=args.use_llm_judge,
            llm_judge_model=args.llm_judge_model,
            llm_judge_max_steps=args.llm_judge_max_steps,
        )

    if args.run_dpo:
        prefs_path = args.output_dir / "preferences.jsonl"
        collect_preferences(event_paths, prefs_path, max_pairs=20)
        train_dpo(prefs_path, bc_output, args.output_dir / "dpo_placeholder.json")

    if args.run_eval and bc_tasks:
        ppo_path = None
        if args.ppo_mode == "offline":
            ppo_path = args.output_dir / "ppo_checkpoint.pt"
        else:
            ppo_path = args.output_dir / "ppo_best.pt"
        if not ppo_path.exists():
            ppo_path = None
        run_llm_evaluation(
            bc_checkpoint_path=bc_output,
            ppo_checkpoint_path=ppo_path,
            bc_tasks=bc_tasks,
            output_dir=args.output_dir,
            num_eval_tasks=args.num_eval_tasks,
            max_steps_per_episode=args.eval_max_steps,
            llm_model=args.llm_judge_model,
            success_threshold=args.eval_success_threshold,
            headless=not args.show_eval_browser,
            use_bc_tasks=args.eval_use_bc_tasks,
        )
    elif args.run_eval and not bc_tasks:
        print("[Eval] No BC tasks available for eval task generation. Skipping evaluation.")

    print("Done.")


if __name__ == "__main__":
    main()
