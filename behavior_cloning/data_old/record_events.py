#!/usr/bin/env python3
"""
Record timestamped keyboard + mouse events (including scroll) to JSONL.

Output:
  - events.jsonl (one JSON object per line)

Notes:
  - Uses time.perf_counter() for monotonic timestamps.
  - Throttles mouse move events to avoid insane volume.
  - On macOS you must grant Accessibility + Input Monitoring permissions.
"""

import json
import time
from pathlib import Path
from pynput import mouse, keyboard

OUT = Path("events.jsonl")

# --- timing ---
t0_perf = time.perf_counter()
t0_wall = time.time()

def now_rel() -> float:
    """Seconds since session start (monotonic)."""
    return time.perf_counter() - t0_perf

def write(evt: dict) -> None:
    evt["t"] = now_rel()          # monotonic, best for aligning with video
    evt["t_wall"] = time.time()   # optional: epoch seconds
    with OUT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(evt, ensure_ascii=False) + "\n")

# session header
write({
    "type": "session_start",
    "t0_perf": t0_perf,
    "t0_wall": t0_wall,
    "note": "Press F8 to write a marker event. Press ESC to stop recording."
})

# --- mouse move throttling ---
_last_move_t = 0.0
MOVE_DT = 0.02  # 20ms => 50 Hz

def on_move(x, y):
    global _last_move_t
    t = now_rel()
    if t - _last_move_t >= MOVE_DT:
        _last_move_t = t
        write({"type": "mouse_move", "x": int(x), "y": int(y)})

def on_click(x, y, button, pressed):
    write({
        "type": "mouse_click",
        "x": int(x), "y": int(y),
        "button": str(button),   # "Button.left", "Button.right", ...
        "pressed": bool(pressed)
    })

def on_scroll(x, y, dx, dy):
    write({
        "type": "mouse_scroll",
        "x": int(x), "y": int(y),
        "dx": float(dx), "dy": float(dy)
    })

def on_press(key):
    # Marker hotkey: F8 (easy sync with video)
    if key == keyboard.Key.f8:
        write({"type": "marker", "name": "F8"})
        return

    try:
        k = key.char
        kind = "char"
    except AttributeError:
        k = str(key)  # e.g. "Key.space"
        kind = "special"
    write({"type": "key_down", "key": k, "key_kind": kind})

def on_release(key):
    if key == keyboard.Key.esc:
        write({"type": "session_end"})
        # stop both listeners by returning False from each on_release
        return False

    try:
        k = key.char
        kind = "char"
    except AttributeError:
        k = str(key)
        kind = "special"
    write({"type": "key_up", "key": k, "key_kind": kind})

# start listeners
k_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
m_listener = mouse.Listener(on_move=on_move, on_click=on_click, on_scroll=on_scroll)

k_listener.start()
m_listener.start()

# join keyboard; stopping keyboard via ESC will end the program
k_listener.join()

# ensure mouse stops too
m_listener.stop()
m_listener.join(timeout=1.0)