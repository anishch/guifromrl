"""
Load task manifest (YAML) and resolve checkers by task_id.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

# Optional YAML
try:
    import yaml
except ImportError:
    yaml = None



def load_tasks(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    if path is None:
        path = Path(__file__).resolve().parent / "tasks.yaml"
    if not path.exists():
        return []
    if yaml is None:
        raise RuntimeError("PyYAML required for tasks.yaml: pip install pyyaml")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "tasks" in data:
        return data["tasks"]
    return []


def get_task(tasks: List[Dict[str, Any]], task_id: str, variant_id: int = 0) -> Optional[Dict[str, Any]]:
    for t in tasks:
        if str(t.get("task_id")) == str(task_id):
            # variant_id could index into variants list if we add it later
            return t
    return None
