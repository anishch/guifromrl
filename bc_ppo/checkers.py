"""
Success checkers and progress rules for tasks.
Rule-based: URL, title, body text, optional DOM/search box.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

# Snapshot is dict with meta (url, title, viewport, ...), elements, optional body_text


def _get_body_text(snapshot: Dict[str, Any]) -> str:
    """Collect visible text from snapshot (elements labels or body_text key)."""
    if snapshot.get("body_text"):
        return snapshot["body_text"].strip().lower()
    parts = []
    for el in snapshot.get("elements") or []:
        label = (el.get("label") or "").strip()
        if label:
            parts.append(label)
    return " ".join(parts).strip().lower()


def _get_search_box_value(snapshot: Dict[str, Any]) -> str:
    """Value of first search input or query input in snapshot."""
    for el in snapshot.get("elements") or []:
        tag = (el.get("tag") or "").lower()
        role = (el.get("role") or (el.get("attrs") or {}).get("role") or "").lower()
        if tag == "input" and ("search" in role or (el.get("attrs") or {}).get("type") == "search"):
            return ((el.get("attrs") or {}).get("value") or "").strip().lower()
    return ""


# -----------------------------------------------------------------------------
# Task 18: Amazon / Prime Video — "Saving Private Ryan"
# allowed_domains = ["amazon.com", "primevideo.com"]
# success = page contains "Saving Private Ryan" OR search box contains that query
# -----------------------------------------------------------------------------


def success_task_18(snapshot: Dict[str, Any], task: Dict[str, Any]) -> bool:
    target = "saving private ryan"
    body = _get_body_text(snapshot)
    search_val = _get_search_box_value(snapshot)
    return target in body or target in search_val


def progress_rule_1_task_18(snapshot: Dict[str, Any], task: Dict[str, Any]) -> bool:
    """First time actual progress: on search results or product/detail page, not just homepage."""
    meta = snapshot.get("meta") or {}
    url = (meta.get("url") or "").lower()
    if "amazon.com" not in url and "primevideo.com" not in url:
        return False
    # Search results, product page, or Prime Video watch/detail
    return "/s?" in url or "/s/" in url or "/gp/" in url or "/dp/" in url or "detail" in url or "/watch" in url


def progress_rule_2_task_18(snapshot: Dict[str, Any], task: Dict[str, Any]) -> bool:
    """First time target text/query appears."""
    target = "saving private ryan"
    body = _get_body_text(snapshot)
    search_val = _get_search_box_value(snapshot)
    return target in body or target in search_val


# -----------------------------------------------------------------------------
# Task 19: YouTube — "Hasan Minhaj" "White House Correspondents"
# allowed_domains = ["youtube.com"]
# success = page contains "Hasan Minhaj" AND "White House Correspondents"
# -----------------------------------------------------------------------------


def success_task_19(snapshot: Dict[str, Any], task: Dict[str, Any]) -> bool:
    body = _get_body_text(snapshot)
    return "hasan minhaj" in body and "white house correspondents" in body


def progress_rule_1_task_19(snapshot: Dict[str, Any], task: Dict[str, Any]) -> bool:
    """First time actual progress: on watch page or results page, not just youtube.com home."""
    meta = snapshot.get("meta") or {}
    url = (meta.get("url") or "").lower()
    if "youtube.com" not in url:
        return False
    return "/watch" in url or "/results" in url


def progress_rule_2_task_19(snapshot: Dict[str, Any], task: Dict[str, Any]) -> bool:
    """First time target text appears."""
    body = _get_body_text(snapshot)
    return "hasan minhaj" in body and "white house correspondents" in body


# -----------------------------------------------------------------------------
# Registry: task_id -> (success_fn, progress_1_fn, progress_2_fn)
# -----------------------------------------------------------------------------

CHECKER_REGISTRY: Dict[str, tuple] = {
    "18": (success_task_18, progress_rule_1_task_18, progress_rule_2_task_18),
    "19": (success_task_19, progress_rule_1_task_19, progress_rule_2_task_19),
}


def get_success_checker(task_id: str) -> Optional[Callable[[Dict, Dict], bool]]:
    t = CHECKER_REGISTRY.get(str(task_id))
    return t[0] if t else None


def get_progress_rules(task_id: str) -> List[Callable[[Dict, Dict], bool]]:
    t = CHECKER_REGISTRY.get(str(task_id))
    if not t:
        return []
    return [t[1], t[2]]


def check_success(snapshot: Dict[str, Any], task: Dict[str, Any]) -> bool:
    tid = task.get("task_id") or task.get("id")
    fn = get_success_checker(str(tid)) if tid is not None else None
    if not fn:
        return False
    return fn(snapshot, task)


def check_progress_rules(snapshot: Dict[str, Any], task: Dict[str, Any]) -> tuple:
    """Returns (progress_1_true, progress_2_true)."""
    rules = get_progress_rules(str(task.get("task_id") or task.get("id") or ""))
    if len(rules) < 2:
        return (False, False)
    return (rules[0](snapshot, task), rules[1](snapshot, task))
