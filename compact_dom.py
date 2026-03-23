"""
Compact DOM: reduce a full snapshot (meta + elements) to a fixed-size vector
for the policy. Pipeline: filter to interactive → sort by relevance → cap N → encode.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

# -----------------------------------------------------------------------------
# Interactive subset (same idea as analyze_amazon's extract_interactive)
# -----------------------------------------------------------------------------
INTERACTIVE_ROLES = frozenset({
    "button", "link", "textbox", "combobox", "checkbox", "radio",
    "menuitem", "tab", "switch", "searchbox", "spinbutton",
    "slider", "option", "menuitemcheckbox", "menuitemradio", "treeitem",
})

# Fallback when role is missing: tag names that are usually interactive
INTERACTIVE_TAGS = frozenset({"a", "button", "input", "select", "textarea", "[role=button]"})

# Role → small int for encoding (0 = unknown/other)
ROLE_TO_ID: Dict[str, int] = {
    "button": 1,
    "link": 2,
    "textbox": 3,
    "searchbox": 4,
    "checkbox": 5,
    "radio": 6,
    "combobox": 7,
    "slider": 8,
    "option": 9,
    "tab": 10,
    "switch": 11,
    "menuitem": 12,
    "menuitemcheckbox": 13,
    "menuitemradio": 14,
    "treeitem": 15,
    "spinbutton": 16,
}
MAX_ROLE_ID = max(ROLE_TO_ID.values()) if ROLE_TO_ID else 0


def _get_role(el: Dict[str, Any]) -> str:
    """Get role from element: explicit role, or infer from tag."""
    role = (el.get("role") or (el.get("attrs") or {}).get("role") or "").lower().strip()
    if role:
        return role
    tag = (el.get("tag") or "").lower().strip()
    if tag == "a":
        return "link"
    if tag == "button":
        return "button"
    if tag == "input":
        return "textbox"  # could refine with type
    if tag in ("select", "textarea"):
        return "textbox"
    return ""


def filter_to_interactive(elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Keep only elements that are interactive (by role or tag).
    """
    out = []
    for el in elements:
        role = _get_role(el)
        tag = (el.get("tag") or "").lower()
        if role in INTERACTIVE_ROLES or tag in INTERACTIVE_TAGS:
            out.append(el)
    return out


def sort_elements_by_relevance(
    elements: List[Dict[str, Any]],
    viewport_w: int,
    viewport_h: int,
) -> List[Dict[str, Any]]:
    """
    Sort so most relevant come first: by area (larger = more likely target), then by y, then x.
    """
    def key(el: Dict[str, Any]) -> tuple:
        bbox = el.get("bbox") or {}
        w = max(0, bbox.get("width", 0))
        h = max(0, bbox.get("height", 0))
        area = w * h
        y = bbox.get("y", 0)
        x = bbox.get("x", 0)
        return (-area, y, x)

    return sorted(elements, key=key)


def encode_elements_to_vector(
    elements: List[Dict[str, Any]],
    meta: Dict[str, Any],
    max_elements: int,
    dom_input_dim: int,
) -> np.ndarray:
    """
    Encode meta + up to max_elements into a dom_input_dim-sized float32 vector.
    Per element: 5 values (x_norm, y_norm, w_norm, h_norm, role_id_norm).
    """
    w = max(1, meta.get("viewport", {}).get("w", 1440))
    h = max(1, meta.get("viewport", {}).get("h", 900))
    scroll_x = meta.get("scroll", {}).get("x", 0)
    scroll_y = meta.get("scroll", {}).get("y", 0)

    feats = [
        float(w) / 2000.0,
        float(h) / 2000.0,
        float(scroll_x) / 1000.0,
        float(scroll_y) / 1000.0,
    ]

    for i, el in enumerate(elements):
        if i >= max_elements:
            break
        bbox = el.get("bbox") or {}
        x = bbox.get("x", 0)
        y = bbox.get("y", 0)
        width = bbox.get("width", 0)
        height = bbox.get("height", 0)
        role = _get_role(el)
        role_id = ROLE_TO_ID.get(role, 0)
        role_norm = float(role_id) / max(1, MAX_ROLE_ID)
        feats.extend([
            x / w,
            y / h,
            width / w,
            height / h,
            role_norm,
        ])

    # Pad to exactly (4 + max_elements * 5), then to dom_input_dim
    needed = 4 + max_elements * 5
    while len(feats) < needed:
        feats.append(0.0)
    feats = feats[:needed]

    arr = np.array(feats, dtype=np.float32)
    if len(arr) > dom_input_dim:
        arr = arr[:dom_input_dim]
    elif len(arr) < dom_input_dim:
        arr = np.pad(arr, (0, dom_input_dim - len(arr)), mode="constant", constant_values=0.0)
    return arr


def compact_dom_from_snapshot(
    snapshot: Dict[str, Any],
    dom_input_dim: int = 128,
    max_elements: int = 24,
    interactive_only: bool = True,
) -> np.ndarray:
    """
    One-shot: take a browser snapshot and return a compact DOM vector.

    - snapshot: dict with "meta" and "elements" (list of element dicts with bbox, tag, role/attrs).
    - dom_input_dim: output vector size (e.g. 128 for PolicyConfig.dom_input_dim).
    - max_elements: max number of elements to encode.
    - interactive_only: if True, filter to interactive elements before sort/cap.
    """
    meta = snapshot.get("meta") or {}
    elements = list(snapshot.get("elements") or [])

    if interactive_only:
        elements = filter_to_interactive(elements)

    viewport = meta.get("viewport") or {}
    vw = viewport.get("w", 1440)
    vh = viewport.get("h", 900)
    elements = sort_elements_by_relevance(elements, vw, vh)

    return encode_elements_to_vector(elements, meta, max_elements, dom_input_dim)


def compact_dom_elements_list(
    snapshot: Dict[str, Any],
    max_elements: int = 24,
    interactive_only: bool = True,
) -> List[Dict[str, Any]]:
    """
    Return the compact element list (filtered, sorted, capped) without encoding.
    Useful when you need the list form (e.g. for reward or logging).
    """
    meta = snapshot.get("meta") or {}
    elements = list(snapshot.get("elements") or [])

    if interactive_only:
        elements = filter_to_interactive(elements)

    viewport = meta.get("viewport") or {}
    vw = viewport.get("w", 1440)
    vh = viewport.get("h", 900)
    elements = sort_elements_by_relevance(elements, vw, vh)
    return elements[:max_elements]
