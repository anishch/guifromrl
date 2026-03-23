#!/usr/bin/env python3
"""
Convert raw events.jsonl into fixed-rate action vectors (e.g., 20 Hz).

Input:
  - events.jsonl

Output:
  - actions_20hz.jsonl

Each output line is a time bin with a compact "action/state" representation:
  {
    "t": <bin_start_time_seconds>,
    "mouse_x": <int or null>,
    "mouse_y": <int or null>,
    "scroll_dx": <float>,
    "scroll_dy": <float>,
    "clicks": [{"button": "...", "pressed": true/false, "x":..., "y":...}, ...],
    "keys_down": ["a", "Key.space", ...],
    "markers": [{"name": "F8"} ...]
  }
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional

INP = Path("events.jsonl")
OUT = Path("actions_20hz.jsonl")

HZ = 20.0
DT = 1.0 / HZ

def read_events(path: Path) -> List[Dict[str, Any]]:
    events = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    # ensure sorted
    events.sort(key=lambda e: e.get("t", 0.0))
    return events


def events_to_bins(
    events: List[Dict[str, Any]],
    hz: float = 20.0,
) -> List[Dict[str, Any]]:
    """
    Convert a list of events into fixed-rate action bins (no file I/O).
    Returns a list of bin dicts with keys: t, mouse_x, mouse_y, scroll_dx, scroll_dy,
    clicks, keys_down, markers.
    """
    if not events:
        return []

    dt = 1.0 / hz
    t_min = 0.0
    t_max = max(e.get("t", 0.0) for e in events)

    mouse_x: Optional[int] = None
    mouse_y: Optional[int] = None
    keys_down: set = set()
    i = 0
    n = len(events)
    bins: List[Dict[str, Any]] = []
    t = t_min

    while t <= t_max + 1e-9:
        bin_end = t + dt
        scroll_dx = 0.0
        scroll_dy = 0.0
        clicks = []
        markers = []

        while i < n:
            e = events[i]
            et = float(e.get("t", 0.0))
            if et >= bin_end:
                break

            typ = e.get("type")

            if typ == "mouse_move":
                mouse_x = e.get("x", mouse_x)
                mouse_y = e.get("y", mouse_y)

            elif typ == "mouse_scroll":
                scroll_dx += float(e.get("dx", 0.0))
                scroll_dy += float(e.get("dy", 0.0))

            elif typ == "mouse_click":
                clicks.append({
                    "button": e.get("button"),
                    "pressed": bool(e.get("pressed")),
                    "x": e.get("x"),
                    "y": e.get("y"),
                    "t": et,
                })

            elif typ == "key_down":
                k = e.get("key")
                if k is not None:
                    keys_down.add(k)

            elif typ == "key_up":
                k = e.get("key")
                if k is not None and k in keys_down:
                    keys_down.remove(k)

            elif typ == "marker":
                markers.append({"name": e.get("name", "marker"), "t": et})

            i += 1

        row = {
            "t": t,
            "mouse_x": mouse_x,
            "mouse_y": mouse_y,
            "scroll_dx": scroll_dx,
            "scroll_dy": scroll_dy,
            "clicks": clicks,
            "keys_down": sorted(keys_down),
            "markers": markers,
        }
        bins.append(row)
        t = bin_end

    return bins


def main():
    events = read_events(INP)
    if not events:
        raise SystemExit(f"No events found in {INP}")

    bins = events_to_bins(events, hz=HZ)

    with OUT.open("w", encoding="utf-8") as out:
        for row in bins:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {OUT} at {HZ:.1f} Hz")

if __name__ == "__main__":
    main()