#!/usr/bin/env python3
"""
Record timestamped keyboard + mouse events to JSONL, while also capturing
browser state (HTML / DOM, ARIA snapshot, AX tree, and a compact element table)
from a Playwright-controlled Chromium page.

Output:
  - events.jsonl

Usage:
  python record_events.py --url https://example.com

Notes:
  - Global input is captured with pynput.
  - Browser structure is captured only for the Playwright-controlled page.
  - Full AX tree requires Chromium/CDP.
  - On macOS you must grant Accessibility + Input Monitoring permissions.
"""

import argparse
import itertools
import json
import threading
import time
import queue
from pathlib import Path
from typing import Optional

from pynput import mouse, keyboard
from playwright.sync_api import sync_playwright

OUT = Path("events.jsonl")
SCREENSHOTS_DIR = OUT.parent / "screenshots"
_scroll_screenshot_counter = itertools.count()

# ----------------------------
# timing
# ----------------------------
t0_perf = time.perf_counter()
t0_wall = time.time()

def now_rel() -> float:
    return time.perf_counter() - t0_perf

_write_lock = threading.Lock()

def write(evt: dict) -> None:
    evt["t"] = now_rel()
    evt["t_wall"] = time.time()
    line = json.dumps(evt, ensure_ascii=False)
    with _write_lock:
        with OUT.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

# ----------------------------
# browser recorder
# ----------------------------
SERIALIZE_ELEMENTS_JS = r"""
() => {
  function roleOf(el) {
    return (
      el.getAttribute("role") ||
      (el.tagName ? el.tagName.toLowerCase() : null)
    );
  }

  function labelOf(el) {
    return (
      el.getAttribute("aria-label") ||
      el.getAttribute("name") ||
      el.innerText ||
      el.textContent ||
      ""
    ).trim().slice(0, 300);
  }

  function attrs(el) {
    const out = {};
    for (const name of ["id", "name", "type", "value", "href", "title",
                        "placeholder", "aria-label", "aria-labelledby",
                        "aria-describedby", "aria-expanded", "aria-checked",
                        "aria-selected", "aria-disabled"]) {
      const v = el.getAttribute && el.getAttribute(name);
      if (v !== null && v !== undefined) out[name] = v;
    }
    return out;
  }

  const all = Array.from(document.querySelectorAll("*"));
  const visible = all.filter(el => {
    const r = el.getBoundingClientRect();
    const s = window.getComputedStyle(el);
    return r.width > 0 &&
           r.height > 0 &&
           s.visibility !== "hidden" &&
           s.display !== "none";
  });

  return visible.map((el, idx) => {
    const r = el.getBoundingClientRect();
    return {
      idx,
      tag: el.tagName ? el.tagName.toLowerCase() : null,
      role: roleOf(el),
      label: labelOf(el),
      bbox: {
        x: r.left,
        y: r.top,
        width: r.width,
        height: r.height
      },
      focused: document.activeElement === el,
      attrs: attrs(el)
    };
  });
}
"""

class BrowserRecorder:
    def __init__(self, url: str, snapshot_interval: float = 1.0, headless: bool = False):
        self.url = url
        self.snapshot_interval = snapshot_interval
        self.headless = headless

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        self._pw = None
        self._browser = None
        self._context = None
        self._page = None
        self._cdp = None

        self._ready = threading.Event()

        # Thread-safe request queue: other threads push reasons here.
        self._snapshot_requests: queue.Queue[str] = queue.Queue()

    @property
    def page(self):
        return self._page

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=15)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def snapshot_now(self, reason: str):
        """
        Request an immediate browser snapshot.

        IMPORTANT:
        This only enqueues a request. The actual Playwright access happens
        on the browser thread inside _run(), which avoids cross-thread use
        of Playwright sync objects.
        """
        if not self._ready.is_set():
            return
        self._snapshot_requests.put(reason)

    def _collect_snapshot(self, reason: str) -> dict:
        html = self._page.content()

        try:
            aria_yaml = self._page.locator("body").aria_snapshot()
        except Exception as e:
            aria_yaml = f"<<aria_snapshot_failed: {e!r}>>"

        try:
            ax_tree = self._cdp.send("Accessibility.getFullAXTree")
        except Exception as e:
            ax_tree = {"error": repr(e)}

        try:
            elements = self._page.evaluate(SERIALIZE_ELEMENTS_JS)
        except Exception as e:
            elements = {"error": repr(e)}

        try:
            meta = self._page.evaluate(
                """() => ({
                    url: location.href,
                    title: document.title,
                    viewport: { w: window.innerWidth, h: window.innerHeight },
                    scroll: { x: window.scrollX, y: window.scrollY },
                    active_tag: document.activeElement ? document.activeElement.tagName : null
                })"""
            )
        except Exception as e:
            meta = {"error": repr(e)}

        out = {
            "type": "browser_snapshot",
            "reason": reason,
            "meta": meta,
            "html": html,
            "aria_snapshot": aria_yaml,
            "ax_tree": ax_tree,
            "elements": elements,
        }
        if reason == "mouse_scroll":
            try:
                SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                n = next(_scroll_screenshot_counter)
                path = SCREENSHOTS_DIR / f"scroll_{n}.png"
                self._page.screenshot(path=str(path))
                out["screenshot_path"] = str(path)
            except Exception as e:
                out["screenshot_error"] = repr(e)
        return out

    def _safe_write_snapshot(self, reason: str):
        try:
            write(self._collect_snapshot(reason=reason))
        except Exception as e:
            write({
                "type": "browser_snapshot_error",
                "reason": reason,
                "error": repr(e),
            })

    def _drain_snapshot_requests(self):
        """
        Drain all queued snapshot requests on the browser thread.
        """
        while True:
            try:
                reason = self._snapshot_requests.get_nowait()
            except queue.Empty:
                break
            self._safe_write_snapshot(reason)

    def _run(self):
        try:
            with sync_playwright() as p:
                self._pw = p
                self._browser = p.chromium.launch(headless=self.headless)
                self._context = self._browser.new_context(viewport={"width": 1440, "height": 900})
                self._page = self._context.new_page()

                # Register handlers before navigation if you want to catch more early events.
                self._page.on("framenavigated", lambda frame: write({
                    "type": "browser_nav",
                    "url": frame.url
                }))
                self._page.on("load", lambda: write({"type": "browser_load"}))
                self._page.on("domcontentloaded", lambda: write({"type": "browser_domcontentloaded"}))

                self._page.goto(self.url, wait_until="load")

                # Chromium CDP session.
                self._cdp = self._context.new_cdp_session(self._page)

                self._ready.set()

                write({
                    "type": "browser_started",
                    "url": self.url,
                    "note": "Browser state is available only for this Playwright-controlled page."
                })
                self._safe_write_snapshot(reason="initial")

                last_periodic = time.perf_counter()

                while not self._stop.is_set():
                    # Handle any requested snapshots from input threads.
                    self._drain_snapshot_requests()

                    # Periodic snapshot.
                    now = time.perf_counter()
                    if now - last_periodic >= self.snapshot_interval:
                        last_periodic = now
                        self._safe_write_snapshot(reason="periodic")

                    time.sleep(0.01)

                # Drain any last-minute requests before exit.
                self._drain_snapshot_requests()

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

# ----------------------------
# CLI args
# ----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--url", required=True, help="URL to open in Playwright Chromium")
parser.add_argument("--snapshot-interval", type=float, default=1.0,
                    help="Periodic browser snapshot interval in seconds")
parser.add_argument("--headless", action="store_true",
                    help="Run Chromium headless")
args = parser.parse_args()

# ----------------------------
# session header
# ----------------------------
write({
    "type": "session_start",
    "t0_perf": t0_perf,
    "t0_wall": t0_wall,
    "note": (
        "Press F8 to write a marker and force a browser snapshot. "
        "Press ESC to stop recording."
    )
})

browser_recorder = BrowserRecorder(
    url=args.url,
    snapshot_interval=args.snapshot_interval,
    headless=args.headless,
)
browser_recorder.start()

# ----------------------------
# mouse move throttling
# ----------------------------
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
        "x": int(x),
        "y": int(y),
        "button": str(button),
        "pressed": bool(pressed)
    })
    browser_recorder.snapshot_now(reason=f"mouse_click:{button}:{'down' if pressed else 'up'}")

def on_scroll(x, y, dx, dy):
    write({
        "type": "mouse_scroll",
        "x": int(x),
        "y": int(y),
        "dx": float(dx),
        "dy": float(dy)
    })
    browser_recorder.snapshot_now(reason="mouse_scroll")

def on_press(key):
    if key == keyboard.Key.f8:
        write({"type": "marker", "name": "F8"})
        browser_recorder.snapshot_now(reason="marker:F8")
        return

    try:
        k = key.char
        kind = "char"
    except AttributeError:
        k = str(key)
        kind = "special"

    write({"type": "key_down", "key": k, "key_kind": kind})
    browser_recorder.snapshot_now(reason=f"key_down:{k}")

def on_release(key):
    if key == keyboard.Key.esc:
        write({"type": "session_end"})
        browser_recorder.snapshot_now(reason="session_end")
        browser_recorder.stop()
        return False

    try:
        k = key.char
        kind = "char"
    except AttributeError:
        k = str(key)
        kind = "special"

    write({"type": "key_up", "key": k, "key_kind": kind})

# ----------------------------
# start listeners
# ----------------------------
k_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
m_listener = mouse.Listener(on_move=on_move, on_click=on_click, on_scroll=on_scroll)

k_listener.start()
m_listener.start()

# join keyboard; stopping keyboard via ESC will end the program
k_listener.join()

# ensure mouse stops too
m_listener.stop()
m_listener.join(timeout=1.0)
browser_recorder.stop()