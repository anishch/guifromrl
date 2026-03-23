#!/usr/bin/env python3
"""
Task-conditioned compact browser trajectory recorder.

Same as cleaned_up_cloner (compact state, typing buffer, enriched actions) but
accepts a text string describing the task at hand, written at session start.

Screenshots: both browser viewport and full GUI/Mac screen are captured after
scroll actions. Full-screen capture uses macOS "screencapture" (grant Screen
Recording permission in System Settings if prompted).

Output:
  - events.jsonl (session_start includes "task": "<task string>")
  - screenshots/ (browser) and screenshots/screen/ (full GUI)

Usage:
  python task_conditioned_cloner.py --url https://example.com --task "Click the Learn more link"
  python task_conditioned_cloner.py --url https://example.com --task "Search for shoes" --headless
"""

import argparse
import hashlib
import itertools
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from pynput import keyboard, mouse
from playwright.sync_api import sync_playwright

OUT = Path("events.jsonl")
SCREENSHOTS_DIR = OUT.parent / "screenshots"
SCREENSHOTS_SCREEN_DIR = SCREENSHOTS_DIR / "screen"  # full GUI/Mac screen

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
_scroll_screenshot_counter = itertools.count()


def next_state_id() -> int:
    return next(_state_counter)


def next_transition_id() -> int:
    return next(_transition_counter)


# -----------------------------------------------------------------------------
# compact page serialization (same as cleaned_up_cloner)
# -----------------------------------------------------------------------------
SERIALIZE_STATE_JS = r"""
() => {
  function safeText(s, maxLen=80) {
    return (s || "").trim().replace(/\s+/g, " ").slice(0, maxLen);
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

  function getRole(el) {
    return el.getAttribute("role") || null;
  }

  function getLabel(el) {
    return (
      el.getAttribute("aria-label") ||
      el.getAttribute("placeholder") ||
      el.getAttribute("title") ||
      el.getAttribute("name") ||
      ""
    );
  }

  function isInteractive(el) {
    const tag = el.tagName ? el.tagName.toLowerCase() : "";
    const role = getRole(el);
    return (
      ["a", "button", "input", "select", "textarea", "summary"].includes(tag) ||
      el.isContentEditable ||
      el.onclick != null ||
      el.tabIndex >= 0 ||
      ["button", "link", "textbox", "checkbox", "radio", "switch", "tab", "menuitem", "option", "combobox"].includes(role)
    );
  }

  function isImportantStructural(el) {
    const tag = el.tagName ? el.tagName.toLowerCase() : "";
    const role = getRole(el);
    return (
      ["h1", "h2", "h3", "dialog"].includes(tag) ||
      ["dialog", "heading", "alert", "main", "navigation"].includes(role)
    );
  }

  function shortSelector(el) {
    if (!el || !el.tagName) return null;
    const tag = el.tagName.toLowerCase();
    const id = el.id ? `#${el.id}` : "";
    const name = el.getAttribute("name");
    const role = el.getAttribute("role");
    if (id) return `${tag}${id}`;
    if (name) return `${tag}[name="${name}"]`;
    if (role) return `${tag}[role="${role}"]`;
    return tag;
  }

  function elementSummary(el) {
    const r = el.getBoundingClientRect();
    const tag = el.tagName ? el.tagName.toLowerCase() : null;
    const type = el.getAttribute ? el.getAttribute("type") : null;
    const text = safeText(el.innerText || el.textContent || "", 80);
    const value =
      tag === "input" || tag === "textarea" || tag === "select"
        ? safeText(el.value || "", 60)
        : null;

    return {
      tag,
      role: getRole(el),
      type,
      text,
      label: safeText(getLabel(el), 60),
      value,
      focused: document.activeElement === el,
      checked: (typeof el.checked === "boolean") ? el.checked : null,
      disabled: (typeof el.disabled === "boolean") ? el.disabled : null,
      href: tag === "a" ? (el.getAttribute("href") || null) : null,
      selector: shortSelector(el),
      bbox: {
        x: Math.round(r.left),
        y: Math.round(r.top),
        width: Math.round(r.width),
        height: Math.round(r.height)
      }
    };
  }

  let nodes = Array.from(document.querySelectorAll("*"))
    .filter(isVisible)
    .filter(el => isInteractive(el) || isImportantStructural(el))
    .map(elementSummary);

  nodes.sort((a, b) => {
    const score = x =>
      (x.focused ? 100 : 0) +
      ((x.tag === "button" || x.tag === "a" || x.role) ? 20 : 0) +
      ((x.text && x.text.length > 0) ? 10 : 0);
    return score(b) - score(a);
  });

  nodes = nodes.slice(0, 60);

  const active = document.activeElement && isVisible(document.activeElement)
    ? elementSummary(document.activeElement)
    : null;

  return {
    url: location.href,
    title: safeText(document.title, 120),
    viewport: { w: window.innerWidth, h: window.innerHeight },
    scroll: { x: Math.round(window.scrollX), y: Math.round(window.scrollY) },
    active_element: active,
    elements: nodes
  };
}
"""

SERIALIZE_LOCAL_STATE_JS = r"""
({x, y}) => {
  function safeText(s, maxLen=80) {
    return (s || "").trim().replace(/\s+/g, " ").slice(0, maxLen);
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

  function isInteractive(el) {
    const tag = el.tagName ? el.tagName.toLowerCase() : "";
    const role = el.getAttribute("role");
    return (
      ["a", "button", "input", "select", "textarea", "summary"].includes(tag) ||
      el.isContentEditable ||
      el.tabIndex >= 0 ||
      ["button", "link", "textbox", "checkbox", "radio", "switch", "tab", "menuitem", "option", "combobox"].includes(role)
    );
  }

  function summary(el) {
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return {
      tag: el.tagName ? el.tagName.toLowerCase() : null,
      role: el.getAttribute ? (el.getAttribute("role") || null) : null,
      type: el.getAttribute ? (el.getAttribute("type") || null) : null,
      text: safeText(el.innerText || el.textContent || "", 80),
      aria_label: el.getAttribute ? (el.getAttribute("aria-label") || null) : null,
      placeholder: el.getAttribute ? (el.getAttribute("placeholder") || null) : null,
      name: el.getAttribute ? (el.getAttribute("name") || null) : null,
      focused: document.activeElement === el,
      bbox: {
        x: Math.round(r.left),
        y: Math.round(r.top),
        width: Math.round(r.width),
        height: Math.round(r.height)
      }
    };
  }

  const target = document.elementFromPoint(x, y);
  const all = Array.from(document.querySelectorAll("*"))
    .filter(isVisible)
    .filter(isInteractive);

  const nearby = all
    .map(el => {
      const r = el.getBoundingClientRect();
      const cx = r.left + r.width / 2;
      const cy = r.top + r.height / 2;
      const d = Math.hypot(cx - x, cy - y);
      return { el, d };
    })
    .sort((a, b) => a.d - b.d)
    .slice(0, 12)
    .map(({ el, d }) => ({ distance: Math.round(d), ...summary(el) }));

  const active = document.activeElement && isVisible(document.activeElement)
    ? summary(document.activeElement)
    : null;

  return {
    url: location.href,
    title: safeText(document.title, 120),
    scroll: { x: Math.round(window.scrollX), y: Math.round(window.scrollY) },
    pointer: { x, y },
    target: summary(target),
    active_element: active,
    nearby
  };
}
"""

CLICK_TARGET_JS = r"""
({x, y}) => {
  function safeText(s, maxLen=80) {
    return (s || "").trim().replace(/\s+/g, " ").slice(0, maxLen);
  }
  const el = document.elementFromPoint(x, y);
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return {
    tag: el.tagName ? el.tagName.toLowerCase() : null,
    text: safeText(el.innerText || el.textContent || "", 80),
    role: el.getAttribute ? (el.getAttribute("role") || null) : null,
    type: el.getAttribute ? (el.getAttribute("type") || null) : null,
    id: el.id || null,
    name: el.getAttribute ? (el.getAttribute("name") || null) : null,
    aria_label: el.getAttribute ? (el.getAttribute("aria-label") || null) : null,
    bbox: {
      x: Math.round(r.left),
      y: Math.round(r.top),
      width: Math.round(r.width),
      height: Math.round(r.height)
    }
  };
}
"""


def compact_hash(obj: dict) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


# -----------------------------------------------------------------------------
# full GUI / Mac screen capture
# -----------------------------------------------------------------------------
def save_full_screen_screenshot(path: Path) -> bool:
    """Capture the whole Mac/GUI screen to path. Returns True on success."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if sys.platform == "darwin":
            # -x: no capture sound, path: output file
            result = subprocess.run(
                ["screencapture", "-x", str(path)],
                capture_output=True,
                timeout=10,
            )
            if result.returncode != 0:
                write({
                    "type": "screenshot_error",
                    "reason": "full_screen",
                    "path": str(path),
                    "error": result.stderr.decode("utf-8", errors="replace") or f"exit code {result.returncode}",
                })
                return False
        else:
            # Optional: use mss on other platforms if installed
            try:
                import mss
                with mss.mss() as sct:
                    sct.shot(mon=0, output=str(path))
            except ImportError:
                write({
                    "type": "screenshot_error",
                    "reason": "full_screen",
                    "path": str(path),
                    "error": "full-screen capture requires macOS (screencapture) or 'pip install mss' on other platforms",
                })
                return False
        return True
    except subprocess.TimeoutExpired:
        write({
            "type": "screenshot_error",
            "reason": "full_screen",
            "path": str(path),
            "error": "screencapture timed out",
        })
        return False
    except Exception as e:
        write({
            "type": "screenshot_error",
            "reason": "full_screen",
            "path": str(path),
            "error": repr(e),
        })
        return False


# -----------------------------------------------------------------------------
# browser recorder
# -----------------------------------------------------------------------------
class BrowserRecorder:
    def __init__(self, url: str, headless: bool = False, screenshots_dir: Optional[Path] = None):
        self.url = url
        self.headless = headless
        self._screenshots_dir = screenshots_dir or (OUT.parent / "screenshots")
        self._screenshots_screen_dir = self._screenshots_dir / "screen"

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._ready = threading.Event()

        self._pw = None
        self._browser = None
        self._context = None
        self._page = None

        self._requests: queue.Queue[dict] = queue.Queue()
        self._last_state_id: Optional[int] = None
        self._last_state_hash: Optional[str] = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=15)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def request_transition(self, action: dict):
        if self._ready.is_set():
            self._requests.put({"kind": "transition", "action": action})

    def request_marker(self, name: str):
        if self._ready.is_set():
            self._requests.put({"kind": "marker", "name": name})

    def _save_screenshot_after_scroll(self, state_id: int) -> Optional[str]:
        """Take browser and full GUI/Mac screen screenshots after a scroll action; return browser path or None."""
        n = next(_scroll_screenshot_counter)
        browser_path: Optional[str] = None
        # 1) Browser (viewport) screenshot
        try:
            self._screenshots_dir.mkdir(parents=True, exist_ok=True)
            path = self._screenshots_dir / f"scroll_{state_id}_{n}.png"
            self._page.screenshot(path=str(path))
            write({
                "type": "screenshot",
                "reason": "after_scroll",
                "scope": "browser",
                "state_id": state_id,
                "path": str(path),
            })
            browser_path = str(path)
        except Exception as e:
            write({
                "type": "screenshot_error",
                "reason": "after_scroll",
                "scope": "browser",
                "state_id": state_id,
                "error": repr(e),
            })
        # 2) Full GUI/Mac screen screenshot (paired with same state_id and n)
        screen_path = self._screenshots_screen_dir / f"scroll_{state_id}_{n}.png"
        if save_full_screen_screenshot(screen_path):
            write({
                "type": "screenshot",
                "reason": "after_scroll",
                "scope": "full_screen",
                "state_id": state_id,
                "path": str(screen_path),
            })
        return browser_path

    def _capture_state(
        self,
        reason: str,
        action: Optional[dict] = None,
        extended: bool = False,
    ) -> int:
        state_id = next_state_id()

        try:
            if action and action.get("type") == "mouse_click":
                state = self._page.evaluate(
                    SERIALIZE_LOCAL_STATE_JS,
                    {"x": action["x"], "y": action["y"]},
                )
            else:
                state = self._page.evaluate(SERIALIZE_STATE_JS)
        except Exception as e:
            state = {"error": repr(e)}

        evt = {
            "type": "state",
            "state_id": state_id,
            "reason": reason,
            "state": state,
        }

        state_hash = compact_hash(state)
        evt["state_hash"] = state_hash
        evt["same_as_previous"] = (state_hash == self._last_state_hash)

        if extended:
            try:
                aria_yaml = self._page.locator("body").aria_snapshot()
            except Exception as e:
                aria_yaml = f"<<aria_snapshot_failed: {e!r}>>"
            evt["aria_snapshot"] = aria_yaml

        write(evt)
        self._last_state_id = state_id
        self._last_state_hash = state_hash
        return state_id

    def _maybe_enrich_action(self, action: dict) -> dict:
        enriched = dict(action)
        try:
            if action["type"] == "mouse_click":
                enriched["target"] = self._page.evaluate(
                    CLICK_TARGET_JS,
                    {"x": action["x"], "y": action["y"]},
                )
        except Exception:
            pass
        return enriched

    def _emit_transition(self, action: dict):
        action = self._maybe_enrich_action(action)

        state_before_id = self._last_state_id
        if state_before_id is None:
            state_before_id = self._capture_state(reason="implicit_before_action")

        state_after_id = self._capture_state(
            reason=f"after_action:{action['type']}",
            action=action,
        )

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
                write({"type": "marker", "name": req["name"]})
                self._capture_state(reason=f"marker:{req['name']}", extended=True)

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

                write({
                    "type": "browser_started",
                    "url": self.url,
                    "note": "Compact browser state is available only for this Playwright-controlled page."
                })

                self._capture_state(reason="initial")
                self._ready.set()

                while not self._stop.is_set():
                    self._drain_requests()
                    time.sleep(0.01)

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
parser = argparse.ArgumentParser(description="Task-conditioned trajectory recorder")
parser.add_argument("--url", required=True, help="URL to open in Playwright Chromium")
parser.add_argument("--task", required=True, help="Text description of the task at hand")
parser.add_argument("--headless", action="store_true", help="Run Chromium headless")
args = parser.parse_args()

# -----------------------------------------------------------------------------
# session header (includes task)
# -----------------------------------------------------------------------------
write({
    "type": "session_start",
    "t0_perf": t0_perf,
    "t0_wall": t0_wall,
    "task": args.task,
    "note": "Press F8 to mark and store extended accessibility info. Press ESC to stop recording."
})

browser_recorder = BrowserRecorder(
    url=args.url,
    headless=args.headless,
)
browser_recorder.start()

# -----------------------------------------------------------------------------
# typing buffer (same as cleaned_up_cloner)
# -----------------------------------------------------------------------------
typing_lock = threading.Lock()
typed_chars: list = []
last_typed_at: float = 0.0
typing_flush_after_s = 0.8


def flush_typed_chars():
    global typed_chars, last_typed_at
    with typing_lock:
        if not typed_chars:
            return
        text = "".join(typed_chars)
        typed_chars.clear()
        last_typed_at = 0.0

    browser_recorder.request_transition({
        "type": "text_input",
        "text": text,
    })


def append_typed_char(ch: str):
    global last_typed_at
    with typing_lock:
        typed_chars.append(ch)
        last_typed_at = time.time()


def typing_flush_loop(stop_event: threading.Event):
    while not stop_event.is_set():
        should_flush = False
        with typing_lock:
            if typed_chars and last_typed_at > 0 and (time.time() - last_typed_at) >= typing_flush_after_s:
                should_flush = True
        if should_flush:
            flush_typed_chars()
        time.sleep(0.05)


typing_stop = threading.Event()
typing_thread = threading.Thread(target=typing_flush_loop, args=(typing_stop,), daemon=True)
typing_thread.start()

# -----------------------------------------------------------------------------
# input listeners
# -----------------------------------------------------------------------------
def on_click(x, y, button, pressed):
    if not pressed:
        return
    flush_typed_chars()
    browser_recorder.request_transition({
        "type": "mouse_click",
        "x": int(x),
        "y": int(y),
        "button": str(button),
    })


def on_scroll(x, y, dx, dy):
    flush_typed_chars()
    browser_recorder.request_transition({
        "type": "mouse_scroll",
        "x": int(x),
        "y": int(y),
        "dx": float(dx),
        "dy": float(dy),
    })


def on_press(key):
    if key == keyboard.Key.f8:
        flush_typed_chars()
        browser_recorder.request_marker("F8")
        return

    if key == keyboard.Key.enter:
        flush_typed_chars()
        browser_recorder.request_transition({
            "type": "key_down",
            "key": "enter",
            "key_kind": "special",
        })
        return

    if key == keyboard.Key.backspace:
        flush_typed_chars()
        browser_recorder.request_transition({
            "type": "key_down",
            "key": "backspace",
            "key_kind": "special",
        })
        return

    if key == keyboard.Key.tab:
        flush_typed_chars()
        browser_recorder.request_transition({
            "type": "key_down",
            "key": "tab",
            "key_kind": "special",
        })
        return

    try:
        ch = key.char
    except AttributeError:
        ch = None

    if ch is not None:
        append_typed_char(ch)
    else:
        flush_typed_chars()
        browser_recorder.request_transition({
            "type": "key_down",
            "key": str(key),
            "key_kind": "special",
        })


def on_release(key):
    if key == keyboard.Key.esc:
        flush_typed_chars()
        write({"type": "session_end"})
        typing_stop.set()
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

typing_stop.set()
typing_thread.join(timeout=1.0)

m_listener.stop()
m_listener.join(timeout=1.0)

browser_recorder.stop()
