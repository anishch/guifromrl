# Tests (Layer 1 & 2)

Run from repo root:

```bash
pip install torch pytest numpy tiktoken
python -m pytest tests/ -v
```

- **Layer 1** (`test_layer1_*.py`): Parsing, postprocess (events→bins), policy I/O and loss, token counter. No browser. Token counter tests are skipped when tiktoken cannot load the encoding (e.g. offline or proxy).
- **Layer 2** (`test_layer2_*.py`): Load fixture `events_small.jsonl` → extract state/action → build `dom_features` from elements → one batch → policy forward + imitation loss. Uses `tests/dom_features.py` to build the DOM feature vector.
- **Fixtures:** `tests/fixtures/events_small.jsonl` — minimal event stream + one browser snapshot with `meta` and `elements`.
- **Compact DOM:** `compact_dom.py` at repo root turns a snapshot into a fixed-size vector: filter to interactive elements → sort by relevance → cap N → encode (viewport, scroll, per-element bbox + role_id). Used in Layer 2 tests; use `compact_dom_from_snapshot(snapshot, dom_input_dim=128)` in dataloader/recorders.

`behavior_cloning/data_old/postprocess_events.py` exposes `events_to_bins(events, hz=20.0)` for use in tests (and elsewhere) without file I/O.
