#!/usr/bin/env python3
"""
Record browser interaction trajectories in a format that is easy to convert into
(state, action, next_state) pairs.

Output:
  - events.jsonl

Each browser state is logged as:
  {"type": "state", "state_id": ..., ...}

Each user action is logged as:
  {
    "type": "transition",
    "transition_id": ...,
    "state_before_id": ...,
    "action": {...},
    "state_after_id": ...
  }

Usage:
  python record_sas.py --url https://example.com

Notes:
  - Global input is captured with pynput.
  - Browser state is captured only for the Playwright-controlled page.
  - All Playwright interaction happens on the browser thread.
  - Press ESC to stop recording.
"""

import argparse
import json
import queue
import threading
import time
import itertools
from pathlib import Path
from typing import Optional

from pynput import mouse, keyboard
from playwright.sync_api import sync_playwright

OUT = Path("events.jsonl")
SCREENSHOTS_DIR = OUT.parent / "screenshots"
_scroll_screenshot_counter = itertools.count()

# -----------------------------------------------------------------------------
# timing / ids
# -----------------------------------------------------------------------------
t0_perf = time.perf_counter()
t0_wall = time.time()

def now_rel() -> float:
    return time.perf_counter() - t0_perf

_write_lock = threading.Lock()

def write(evt: dict) -> None:
    evt["t"] = now_rel()
    evt["t_wall"] = time.time()
    with _write_lock:
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(evt, ensure_ascii=False) + "\n")

_state_counter = itertools.count()
_transition_counter = itertools.count()

def next_state_id() -> int:
    return next(_state_counter)

def next_transition_id() -> int:
    return next(_transition_counter)

# -----------------------------------------------------------------------------
# page serialization
# -----------------------------------------------------------------------------
SERIALIZE_STATE_JS = r"""
() => {
  function attrs(el) {
    const out = {};
    for (const name of [
      "id", "name", "type", "value", "href", "title", "placeholder",
      "role", "aria-label", "aria-labelledby", "aria-describedby",
      "aria-expanded", "aria-checked", "aria-selected", "aria-disabled"
    ]) {
      const v = el.getAttribute && el.getAttribute(name);
      if (v !== null && v !== undefined) out[name] = v;
    }
    return out;
  }

  function isVisible(el) {
    const r = el.getBoundingClientRect();
    const s = window.getComputedStyle(el);
    return (
      r.width > 0 &&
      r.height > 0 &&
      s.visibility !== "hidden" &&
      s.display !== "none"
    );
  }

  function textOf(el) {
    return (el.innerText || el.textContent || "").trim().replace(/\s+/g, " ").slice(0, 200);
  }

  const elements = Array.from(document.querySelectorAll("*"))
    .filter(isVisible)
    .map((el, idx) => {
      const r = el.getBoundingClientRect();
      return {
        idx,
        tag: el.tagName ? el.tagName.toLowerCase() : null,
        text: textOf(el),
        focused: document.activeElement === el,
        bbox: {
          x: Math.round(r.left),
          y: Math.round(r.top),
          width: Math.round(r.width),
          height: Math.round(r.height)
        },
        attrs: attrs(el)
      };
    });

  return {
    url: location.href,
    title: document.title,
    viewport: { w: window.innerWidth, h: window.innerHeight },
    scroll: { x: window.scrollX, y: window.scrollY },
    active_tag: document.activeElement ? document.activeElement.tagName.toLowerCase() : null,
    elements
  };
}
"""

# -----------------------------------------------------------------------------
# browser recorder
# -----------------------------------------------------------------------------
class BrowserRecorder:
    def __init__(self, url: str, headless: bool = False, screenshots_dir: Optional[Path] = None):
        self.url = url
        self.headless = headless
        self._screenshots_dir = screenshots_dir or SCREENSHOTS_DIR

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._ready = threading.Event()

        self._pw = None
        self._browser = None
        self._context = None
        self._page = None
        self._cdp = None

        self._requests: queue.Queue[dict] = queue.Queue()
        self._last_state_id: Optional[int] = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=15)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def request_transition(self, action: dict):
        """
        Enqueue an action. The browser thread will:
          1. read current last_state_id as s
          2. capture fresh state as s'
          3. emit transition(s, a, s')
        """
        if self._ready.is_set():
            self._requests.put({"kind": "transition", "action": action})

    def request_marker(self, name: str):
        if self._ready.is_set():
            self._requests.put({"kind": "marker", "name": name})

    def _save_screenshot_after_scroll(self, state_id: int) -> Optional[str]:
        try:
            self._screenshots_dir.mkdir(parents=True, exist_ok=True)
            n = next(_scroll_screenshot_counter)
            path = self._screenshots_dir / f"scroll_{state_id}_{n}.png"
            self._page.screenshot(path=str(path))
            write({
                "type": "screenshot",
                "reason": "after_scroll",
                "state_id": state_id,
                "path": str(path),
            })
            return str(path)
        except Exception as e:
            write({
                "type": "screenshot_error",
                "reason": "after_scroll",
                "state_id": state_id,
                "error": repr(e),
            })
            return None

    def _capture_state(self, reason: str) -> int:
        state_id = next_state_id()

        try:
            state = self._page.evaluate(SERIALIZE_STATE_JS)
        except Exception as e:
            state = {"error": repr(e)}

        # Optional extras: useful but can be large
        try:
            aria_yaml = self._page.locator("body").aria_snapshot()
        except Exception as e:
            aria_yaml = f"<<aria_snapshot_failed: {e!r}>>"

        try:
            ax_tree = self._cdp.send("Accessibility.getFullAXTree")
        except Exception as e:
            ax_tree = {"error": repr(e)}

        write({
            "type": "state",
            "state_id": state_id,
            "reason": reason,
            "state": state,
            "aria_snapshot": aria_yaml,
            "ax_tree": ax_tree,
        })
        self._last_state_id = state_id
        return state_id

    def _emit_transition(self, action: dict):
        state_before_id = self._last_state_id
        if state_before_id is None:
            state_before_id = self._capture_state(reason="implicit_before_action")

        state_after_id = self._capture_state(reason=f"after_action:{action['type']}")

        write({
            "type": "transition",
            "transition_id": next_transition_id(),
            "state_before_id": state_before_id,
            "action": action,
            "state_after_id": state_after_id,
        })

        if action.get("type") == "mouse_scroll":
            self._save_screenshot_after_scroll(state_after_id)

    def _drain_requests(self):
        while True:
            try:
                req = self._requests.get_nowait()
            except queue.Empty:
                break

            kind = req["kind"]

            if kind == "transition":
                self._emit_transition(req["action"])
            elif kind == "marker":
                write({
                    "type": "marker",
                    "name": req["name"],
                })
                self._capture_state(reason=f"marker:{req['name']}")

    def _run(self):
        try:
            with sync_playwright() as p:
                self._pw = p
                self._browser = p.chromium.launch(headless=self.headless)
                self._context = self._browser.new_context(viewport={"width": 1440, "height": 900})
                self._page = self._context.new_page()

                self._page.on("framenavigated", lambda frame: write({
                    "type": "browser_nav",
                    "url": frame.url,
                }))
                self._page.on("load", lambda: write({"type": "browser_load"}))
                self._page.on("domcontentloaded", lambda: write({"type": "browser_domcontentloaded"}))

                self._page.goto(self.url, wait_until="load")
                self._cdp = self._context.new_cdp_session(self._page)

                write({
                    "type": "browser_started",
                    "url": self.url,
                    "note": "Browser state is available only for this Playwright-controlled page."
                })

                # Initial state s0
                self._capture_state(reason="initial")
                self._ready.set()

                while not self._stop.is_set():
                    self._drain_requests()
                    time.sleep(0.01)

                # Final drain before shutdown
                self._drain_requests()

        except Exception as e:
            write({
                "type": "browser_fatal_error",
                "error": repr(e),
            })
            self._ready.set()
        finally:
            try:
                if self._context:
                    self._context.close()
            except Exception:
                pass
            try:
                if self._browser:
                    self._browser.close()
            except Exception:
                pass

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--url", required=True, help="URL to open in Playwright Chromium")
parser.add_argument("--headless", action="store_true", help="Run Chromium headless")
args = parser.parse_args()

# -----------------------------------------------------------------------------
# session header
# -----------------------------------------------------------------------------
write({
    "type": "session_start",
    "t0_perf": t0_perf,
    "t0_wall": t0_wall,
    "note": "Press F8 to mark. Press ESC to stop recording."
})

browser_recorder = BrowserRecorder(
    url=args.url,
    headless=args.headless,
)
browser_recorder.start()

# -----------------------------------------------------------------------------
# input listeners
# -----------------------------------------------------------------------------
def on_click(x, y, button, pressed):
    # Usually only "pressed=True" is the meaningful action.
    if not pressed:
        return

    browser_recorder.request_transition({
        "type": "mouse_click",
        "x": int(x),
        "y": int(y),
        "button": str(button),
    })

def on_scroll(x, y, dx, dy):
    browser_recorder.request_transition({
        "type": "mouse_scroll",
        "x": int(x),
        "y": int(y),
        "dx": float(dx),
        "dy": float(dy),
    })

def on_press(key):
    if key == keyboard.Key.f8:
        browser_recorder.request_marker("F8")
        return

    try:
        k = key.char
        kind = "char"
    except AttributeError:
        k = str(key)
        kind = "special"

    browser_recorder.request_transition({
        "type": "key_down",
        "key": k,
        "key_kind": kind,
    })

def on_release(key):
    if key == keyboard.Key.esc:
        write({"type": "session_end"})
        browser_recorder.stop()
        return False

# -----------------------------------------------------------------------------
# start listeners
# -----------------------------------------------------------------------------
k_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
m_listener = mouse.Listener(on_click=on_click, on_scroll=on_scroll)

k_listener.start()
m_listener.start()

k_listener.join()

m_listener.stop()
m_listener.join(timeout=1.0)
browser_recorder.stop()