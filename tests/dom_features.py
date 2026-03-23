"""
Build a fixed-size DOM feature vector from snapshot meta + elements.
Delegates to compact_dom for the real pipeline (filter → sort → cap → encode).
Kept for backward compatibility; prefer compact_dom.compact_dom_from_snapshot().
"""
import sys
from pathlib import Path

import numpy as np

# Import from repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from compact_dom import encode_elements_to_vector, filter_to_interactive, sort_elements_by_relevance

# Backward-compat constants
MAX_ELEMENTS = 24
META_DIM = 4
ELEMENT_FEAT_DIM = 5


def elements_to_dom_features(
    elements: list,
    meta: dict,
    dom_input_dim: int = 128,
) -> np.ndarray:
    """
    Build a dom_input_dim-sized vector from meta and elements.
    Uses compact_dom pipeline: no filter/sort (raw list), cap to MAX_ELEMENTS, encode.
    """
    snapshot = {"meta": meta, "elements": elements}
    # Use compact_dom encoding but without filtering/sorting (caller may pass pre-filtered)
    w = max(1, meta.get("viewport", {}).get("w", 1440))
    h = max(1, meta.get("viewport", {}).get("h", 900))
    elements_sorted = sort_elements_by_relevance(list(elements), w, h)
    return encode_elements_to_vector(
        elements_sorted,
        meta,
        max_elements=MAX_ELEMENTS,
        dom_input_dim=dom_input_dim,
    )
