#!/usr/bin/env python3
"""
safe_perturber.py

Create randomized but safe starting states on macOS for GUI trajectory recording.

What it does:
- Opens a random subset of whitelisted apps
- Opens a random subset of whitelisted websites in the default browser
- Arranges visible windows into randomized layouts / overlaps
- Optionally creates a Finder window at a random location
- Supports reproducibility with a random seed
- Supports dry-run mode

What it does NOT do:
- Type into documents
- Delete / move files
- Close unsaved work
- Interact with arbitrary apps outside the allowlist

Recommended first run:
    python safe_perturber.py --dry-run

Then:
    python safe_perturber.py --seed 42

Requirements:
- macOS
- Python 3.9+
- Grant Terminal / iTerm accessibility permissions if prompted
"""

import argparse
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import List, Tuple


# ---------------------------
# safe allowlists
# ---------------------------

SAFE_APPS = [
    "Safari",
    "Google Chrome",
    "Finder",
    "TextEdit",
    "Notes",
    "Calendar",
    "Preview",
    "Terminal",
]

SAFE_URLS = [
    "https://example.com",
    "https://news.ycombinator.com",
    "https://www.wikipedia.org",
    "https://www.stanford.edu",
    "https://github.com",
]

# apps whose front window bounds are usually scriptable enough for this approach
WINDOW_SCRIPTABLE_APPS = [
    "Safari",
    "Google Chrome",
    "Finder",
    "TextEdit",
    "Notes",
    "Calendar",
    "Preview",
    "Terminal",
]


# ---------------------------
# data structures
# ---------------------------

@dataclass
class Rect:
    x1: int
    y1: int
    x2: int
    y2: int

    def clamp(self, max_w: int, max_h: int) -> "Rect":
        x1 = max(0, min(self.x1, max_w - 50))
        y1 = max(25, min(self.y1, max_h - 50))
        x2 = max(x1 + 200, min(self.x2, max_w))
        y2 = max(y1 + 150, min(self.y2, max_h))
        return Rect(x1, y1, x2, y2)

    def as_applescript_list(self) -> str:
        return f"{{{self.x1}, {self.y1}, {self.x2}, {self.y2}}}"


# ---------------------------
# shell / applescript helpers
# ---------------------------

def run_cmd(cmd: List[str], dry_run: bool = False) -> None:
    print("$", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=False)


def run_osascript(script: str, dry_run: bool = False) -> subprocess.CompletedProcess | None:
    if dry_run:
        print("\n--- AppleScript ---")
        print(script.strip())
        print("-------------------\n")
        return None
    return subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False)


def open_app(app_name: str, dry_run: bool = False) -> None:
    run_cmd(["open", "-a", app_name], dry_run=dry_run)


def open_url(url: str, browser: str | None = None, dry_run: bool = False) -> None:
    if browser:
        run_cmd(["open", "-a", browser, url], dry_run=dry_run)
    else:
        run_cmd(["open", url], dry_run=dry_run)


def activate_app(app_name: str, dry_run: bool = False) -> None:
    script = f'''
    tell application "{app_name}" to activate
    '''
    run_osascript(script, dry_run=dry_run)


def make_new_finder_window(dry_run: bool = False) -> None:
    script = r'''
    tell application "Finder"
        activate
        make new Finder window
    end tell
    '''
    run_osascript(script, dry_run=dry_run)


def make_new_browser_tab(browser: str, url: str, dry_run: bool = False) -> None:
    if browser == "Safari":
        script = f'''
        tell application "Safari"
            activate
            if (count of windows) = 0 then make new document
            tell front window
                set current tab to (make new tab with properties {{URL:"{url}"}})
            end tell
        end tell
        '''
    elif browser == "Google Chrome":
        script = f'''
        tell application "Google Chrome"
            activate
            if (count of windows) = 0 then make new window
            tell front window
                make new tab with properties {{URL:"{url}"}}
            end tell
        end tell
        '''
    else:
        open_url(url, browser=browser, dry_run=dry_run)
        return

    run_osascript(script, dry_run=dry_run)


def get_screen_size(dry_run: bool = False) -> Tuple[int, int]:
    script = r'''
    tell application "Finder"
        set screenBounds to bounds of window of desktop
    end tell
    return (item 3 of screenBounds as string) & "," & (item 4 of screenBounds as string)
    '''
    if dry_run:
        # sensible default for dry-run
        return (1440, 900)

    result = run_osascript(script, dry_run=False)
    if result is None or result.returncode != 0 or not result.stdout.strip():
        return (1440, 900)

    try:
        w, h = result.stdout.strip().split(",")
        return int(w), int(h)
    except Exception:
        return (1440, 900)


def set_front_window_bounds(app_name: str, rect: Rect, dry_run: bool = False) -> None:
    rect_str = rect.as_applescript_list()
    script = f'''
    tell application "{app_name}"
        activate
        try
            if (count of windows) > 0 then
                set bounds of front window to {rect_str}
            end if
        end try
    end tell
    '''
    run_osascript(script, dry_run=dry_run)


def get_window_count(app_name: str, dry_run: bool = False) -> int:
    script = f'''
    tell application "{app_name}"
        try
            return count of windows
        on error
            return 0
        end try
    end tell
    '''
    if dry_run:
        return 1
    result = run_osascript(script, dry_run=False)
    if result is None or result.returncode != 0:
        return 0
    try:
        return int(result.stdout.strip())
    except Exception:
        return 0


def set_window_bounds_by_index(app_name: str, idx: int, rect: Rect, dry_run: bool = False) -> None:
    rect_str = rect.as_applescript_list()
    script = f'''
    tell application "{app_name}"
        activate
        try
            if (count of windows) >= {idx} then
                set bounds of window {idx} to {rect_str}
            end if
        end try
    end tell
    '''
    run_osascript(script, dry_run=dry_run)


# ---------------------------
# layout generation
# ---------------------------

def jittered_rect(base: Rect, max_w: int, max_h: int, jitter: int = 80) -> Rect:
    dx1 = random.randint(-jitter, jitter)
    dy1 = random.randint(-jitter, jitter)
    dx2 = random.randint(-jitter, jitter)
    dy2 = random.randint(-jitter, jitter)
    return Rect(base.x1 + dx1, base.y1 + dy1, base.x2 + dx2, base.y2 + dy2).clamp(max_w, max_h)


def generate_layouts(screen_w: int, screen_h: int, n: int) -> List[Rect]:
    """
    Produce randomized overlapping layouts.
    """
    margin = 30
    mid_x = screen_w // 2
    mid_y = screen_h // 2

    templates = [
        # left / right split
        [
            Rect(margin, 60, mid_x - 10, screen_h - 60),
            Rect(mid_x + 10, 80, screen_w - margin, screen_h - 80),
        ],
        # quadrant-ish
        [
            Rect(margin, 60, mid_x - 20, mid_y - 10),
            Rect(mid_x, 60, screen_w - margin, mid_y - 30),
            Rect(margin + 60, mid_y - 20, mid_x + 80, screen_h - 70),
            Rect(mid_x - 40, mid_y + 20, screen_w - 40, screen_h - 50),
        ],
        # cascading overlap
        [
            Rect(80, 70, 900, 650),
            Rect(180, 120, 1000, 700),
            Rect(280, 170, 1100, 750),
            Rect(380, 220, 1200, 800),
        ],
        # centered with side panel
        [
            Rect(220, 90, screen_w - 160, screen_h - 120),
            Rect(20, 120, 360, screen_h - 150),
            Rect(screen_w - 420, 140, screen_w - 30, screen_h - 180),
        ],
    ]

    chosen = random.choice(templates)
    rects = [jittered_rect(r, screen_w, screen_h, jitter=60) for r in chosen]

    while len(rects) < n:
        w = random.randint(450, min(950, screen_w - 80))
        h = random.randint(320, min(720, screen_h - 120))
        x = random.randint(20, max(20, screen_w - w - 20))
        y = random.randint(50, max(50, screen_h - h - 30))
        rects.append(Rect(x, y, x + w, y + h).clamp(screen_w, screen_h))

    random.shuffle(rects)
    return rects[:n]


# ---------------------------
# perturbation logic
# ---------------------------

def launch_random_apps(num_apps: int, dry_run: bool = False) -> List[str]:
    apps = random.sample(SAFE_APPS, k=min(num_apps, len(SAFE_APPS)))
    print(f"Launching apps: {apps}")
    for app in apps:
        open_app(app, dry_run=dry_run)
        time.sleep(0.5)
    return apps


def launch_random_websites(num_urls: int, preferred_browser: str | None, dry_run: bool = False) -> None:
    urls = random.sample(SAFE_URLS, k=min(num_urls, len(SAFE_URLS)))
    if not urls:
        return

    browser = preferred_browser or random.choice(["Safari", "Google Chrome"])
    print(f"Opening URLs in {browser}: {urls}")

    # First URL via open
    open_url(urls[0], browser=browser, dry_run=dry_run)
    time.sleep(0.8)

    # Additional URLs as tabs when possible
    for url in urls[1:]:
        make_new_browser_tab(browser, url, dry_run=dry_run)
        time.sleep(0.4)


def maybe_extra_windows(opened_apps: List[str], dry_run: bool = False) -> None:
    """
    Safely create a bit more clutter.
    """
    for app in opened_apps:
        if app == "Finder" and random.random() < 0.6:
            make_new_finder_window(dry_run=dry_run)
            time.sleep(0.3)
        elif app in ("Safari", "Google Chrome") and random.random() < 0.5:
            extra_url = random.choice(SAFE_URLS)
            make_new_browser_tab(app, extra_url, dry_run=dry_run)
            time.sleep(0.3)


def arrange_windows(opened_apps: List[str], dry_run: bool = False) -> None:
    screen_w, screen_h = get_screen_size(dry_run=dry_run)
    print(f"Detected screen size: {screen_w}x{screen_h}")

    # collect windows
    app_windows: List[Tuple[str, int]] = []
    for app in opened_apps:
        if app not in WINDOW_SCRIPTABLE_APPS:
            continue
        count = get_window_count(app, dry_run=dry_run)
        for i in range(1, count + 1):
            app_windows.append((app, i))

    if not app_windows:
        print("No scriptable windows found to arrange.")
        return

    rects = generate_layouts(screen_w, screen_h, len(app_windows))

    # Randomize z-order a little by activating apps in shuffled order first
    shuffled_apps = opened_apps[:]
    random.shuffle(shuffled_apps)
    for app in shuffled_apps:
        activate_app(app, dry_run=dry_run)
        time.sleep(0.15)

    # Now place windows
    random.shuffle(app_windows)
    for (app, idx), rect in zip(app_windows, rects):
        print(f"Setting {app} window {idx} -> {rect}")
        set_window_bounds_by_index(app, idx, rect, dry_run=dry_run)
        time.sleep(0.15)

    # Final foreground app
    if opened_apps:
        final_app = random.choice(opened_apps)
        print(f"Bringing final app to front: {final_app}")
        activate_app(final_app, dry_run=dry_run)


def run_perturber(
    num_apps: int,
    num_urls: int,
    preferred_browser: str | None,
    seed: int | None,
    dry_run: bool,
) -> None:
    if seed is not None:
        random.seed(seed)
        print(f"Using seed: {seed}")

    opened_apps = launch_random_apps(num_apps=num_apps, dry_run=dry_run)
    time.sleep(1.0)

    if num_urls > 0:
        launch_random_websites(
            num_urls=num_urls,
            preferred_browser=preferred_browser,
            dry_run=dry_run,
        )
        time.sleep(1.0)

    maybe_extra_windows(opened_apps, dry_run=dry_run)
    time.sleep(0.5)

    arrange_windows(opened_apps, dry_run=dry_run)

    print("\nDone. You should now have a randomized starting point for recording.")


# ---------------------------
# CLI
# ---------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--num-apps", type=int, default=4, help="How many random apps to open")
    p.add_argument("--num-urls", type=int, default=3, help="How many random URLs to open")
    p.add_argument(
        "--browser",
        type=str,
        default=None,
        choices=["Safari", "Google Chrome"],
        help="Preferred browser for website openings",
    )
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    p.add_argument("--dry-run", action="store_true", help="Print actions without executing them")
    return p.parse_args()


def main() -> None:
    if sys.platform != "darwin":
        print("This script is for macOS only.")
        sys.exit(1)

    args = parse_args()
    run_perturber(
        num_apps=args.num_apps,
        num_urls=args.num_urls,
        preferred_browser=args.browser,
        seed=args.seed,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()