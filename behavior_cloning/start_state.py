#!/usr/bin/env python3
"""
safe_perturber_minimal.py

A low-chaos macOS perturber for generating controlled GUI starting states.

Behavior:
- Applies exactly ONE perturbation mode by default
- Opens at most 1 app or 1 website unless you increase intensity
- Never creates lots of tabs/windows unless explicitly requested
- Supports dry-run and reproducible seeds

Examples:
    python safe_perturber_minimal.py --dry-run
    python safe_perturber_minimal.py --seed 3
    python safe_perturber_minimal.py --mode open_app
    python safe_perturber_minimal.py --mode open_url
    python safe_perturber_minimal.py --mode move_front_window
"""

import argparse
import random
import subprocess
import sys
import time
from dataclasses import dataclass

SAFE_APPS = [
    "Finder",
    "TextEdit",
    "Notes",
    "Calendar",
    "Preview",
    "Safari",
    "Google Chrome",
]

SAFE_URLS = [

    # general / reference
    "https://www.wikipedia.org",
    "https://en.wikipedia.org/wiki/Special:Random",
    "https://www.britannica.com",
    "https://www.archive.org",
    "https://apod.nasa.gov/apod/astropix.html",

    # tech
    "https://news.ycombinator.com",
    "https://news.ycombinator.com/newest",
    "https://github.com",
    "https://github.com/explore",
    "https://stackoverflow.com",
    "https://dev.to",
    "https://lobste.rs",
    "https://arxiv.org",
    "https://arxiv.org/list/cs.AI/recent",
    "https://arxiv.org/list/cs.LG/recent",
    "https://huggingface.co",
    "https://pytorch.org",
    "https://www.python.org",
    "https://developer.mozilla.org",

    # tech news
    "https://techcrunch.com",
    "https://www.theverge.com/tech",
    "https://www.wired.com",
    "https://research.google/blog/",
    "https://openai.com/news",

    # major news
    "https://www.reuters.com",
    "https://www.reuters.com/world/",
    "https://www.reuters.com/technology/",
    "https://apnews.com",
    "https://apnews.com/hub/technology",
    "https://www.bbc.com/news",
    "https://www.bbc.com/news/technology",
    "https://www.npr.org",
    "https://www.npr.org/sections/news/",
    "https://www.cnn.com",
    "https://www.nytimes.com",
    "https://www.nytimes.com/section/technology",
    "https://www.nytimes.com/section/science",
    "https://www.theguardian.com/world",
    "https://www.theguardian.com/us",
    "https://www.axios.com",
    "https://www.vox.com",
    "https://www.economist.com",

    # science / medicine
    "https://www.nature.com",
    "https://www.science.org",
    "https://www.scientificamerican.com",
    "https://www.cell.com",
    "https://pubmed.ncbi.nlm.nih.gov",
    "https://www.nih.gov",
    "https://www.cdc.gov",
    "https://www.who.int",
    "https://www.statnews.com",

    # universities / learning
    "https://www.stanford.edu",
    "https://mit.edu",
    "https://www.berkeley.edu",
    "https://plato.stanford.edu",
    "https://scholar.google.com",
    "https://ocw.mit.edu",
    "https://www.khanacademy.org",
    "https://www.coursera.org",
    "https://www.edx.org",

    # docs / dev
    "https://docs.python.org/3/",
    "https://docs.github.com",
    "https://support.apple.com",

    # finance / business
    "https://www.bloomberg.com",
    "https://www.marketwatch.com",
    "https://finance.yahoo.com",
    "https://www.ft.com",
    "https://www.cnbc.com",
    "https://www.investopedia.com",

    # shopping
    "https://www.amazon.com",
    "https://www.ebay.com",
    "https://www.etsy.com",
    "https://www.target.com",
    "https://www.bestbuy.com",
    "https://www.nytimes.com/wirecutter",

    # travel / maps
    "https://www.google.com/maps",
    "https://www.openstreetmap.org",
    "https://www.tripadvisor.com",
    "https://www.airbnb.com",
    "https://www.booking.com",
    "https://www.nps.gov",

    # media / culture
    "https://www.imdb.com",
    "https://www.rottentomatoes.com",
    "https://pitchfork.com",
    "https://www.newyorker.com",
    "https://www.theatlantic.com",

    # forums / communities
    "https://www.reddit.com",
    "https://www.reddit.com/r/technology/",
    "https://www.reddit.com/r/science/",
    "https://www.reddit.com/r/programming/",
    "https://www.reddit.com/r/MachineLearning/",
    "https://www.reddit.com/r/todayilearned/",

    # youtube
    "https://www.youtube.com",
    "https://www.youtube.com/feed/trending",
    "https://www.youtube.com/results?search_query=machine+learning",
    "https://www.youtube.com/results?search_query=stanford+lecture",
    "https://www.youtube.com/results?search_query=python+tutorial",
    "https://www.youtube.com/results?search_query=technology+news",

    # instagram
    "https://www.instagram.com",
    "https://www.instagram.com/explore/",
    "https://www.instagram.com/explore/tags/technology/",
    "https://www.instagram.com/explore/tags/programming/",

    # linkedin
    "https://www.linkedin.com",
    "https://www.linkedin.com/feed/",
    "https://www.linkedin.com/jobs/",
    "https://www.linkedin.com/learning/",
    "https://www.linkedin.com/company/openai/",
    "https://www.linkedin.com/company/google/",

    # google searches (great for GUI tasks)
    "https://www.google.com/search?q=machine+learning",
    "https://www.google.com/search?q=stanford+ai",
    "https://www.google.com/search?q=python+programming",
    "https://www.google.com/search?q=latest+technology+news",
    "https://www.google.com/search?q=how+does+reinforcement+learning+work",
    "https://www.google.com/search?q=restaurants+near+me",
    "https://www.google.com/search?q=best+laptops+2026",
    "https://www.google.com/search?q=climate+change+news",
    "https://www.google.com/search?q=what+is+neural+network",
    "https://www.google.com/search?q=things+to+do+in+san+francisco",
]

BROWSERS = ["Safari", "Google Chrome"]


@dataclass
class Rect:
    x1: int
    y1: int
    x2: int
    y2: int

    def as_applescript_list(self) -> str:
        return f"{{{self.x1}, {self.y1}, {self.x2}, {self.y2}}}"


def run_cmd(cmd, dry_run=False):
    print("$", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=False)


def run_osascript(script, dry_run=False):
    if dry_run:
        print("\n--- AppleScript ---")
        print(script.strip())
        print("-------------------\n")
        return None
    return subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False)


def open_app(app_name, dry_run=False):
    run_cmd(["open", "-a", app_name], dry_run=dry_run)


def open_url(url, browser=None, dry_run=False):
    if browser:
        run_cmd(["open", "-a", browser, url], dry_run=dry_run)
    else:
        run_cmd(["open", url], dry_run=dry_run)


def activate_app(app_name, dry_run=False):
    run_osascript(f'tell application "{app_name}" to activate', dry_run=dry_run)


def get_screen_size(dry_run=False):
    script = r'''
    tell application "Finder"
        set b to bounds of window of desktop
    end tell
    return (item 3 of b as string) & "," & (item 4 of b as string)
    '''
    if dry_run:
        return 1440, 900
    result = run_osascript(script, dry_run=False)
    try:
        w, h = result.stdout.strip().split(",")
        return int(w), int(h)
    except Exception:
        return 1440, 900


def get_frontmost_app(dry_run=False):
    script = r'''
    tell application "System Events"
        name of first application process whose frontmost is true
    end tell
    '''
    if dry_run:
        return "Finder"
    result = run_osascript(script, dry_run=False)
    if result and result.stdout.strip():
        return result.stdout.strip()
    return None


def set_front_window_bounds(app_name, rect, dry_run=False):
    script = f'''
    tell application "{app_name}"
        activate
        try
            if (count of windows) > 0 then
                set bounds of front window to {rect.as_applescript_list()}
            end if
        end try
    end tell
    '''
    run_osascript(script, dry_run=dry_run)


def make_small_offset_rect(screen_w, screen_h):
    width = min(900, int(screen_w * 0.55))
    height = min(650, int(screen_h * 0.65))

    x1 = random.randint(40, max(40, screen_w - width - 40))
    y1 = random.randint(70, max(70, screen_h - height - 60))
    return Rect(x1, y1, x1 + width, y1 + height)


def make_side_panel_rect(screen_w, screen_h, side="left"):
    width = min(420, int(screen_w * 0.3))
    height = min(720, int(screen_h * 0.8))
    y1 = 80
    y2 = y1 + height
    if side == "left":
        x1 = 20
    else:
        x1 = screen_w - width - 20
    return Rect(x1, y1, x1 + width, y2)


def perturb_open_app(dry_run=False):
    app = random.choice(SAFE_APPS)
    print(f"Perturbation: open one app -> {app}")
    open_app(app, dry_run=dry_run)


def perturb_open_url(dry_run=False):
    url = random.choice(SAFE_URLS)
    browser = random.choice(BROWSERS)
    print(f"Perturbation: open one URL -> {url} in {browser}")
    open_url(url, browser=browser, dry_run=dry_run)


def perturb_move_front_window(dry_run=False):
    app = get_frontmost_app(dry_run=dry_run)
    if not app:
        print("Could not determine frontmost app.")
        return
    w, h = get_screen_size(dry_run=dry_run)
    rect = make_small_offset_rect(w, h)
    print(f"Perturbation: move front window of {app} -> {rect}")
    set_front_window_bounds(app, rect, dry_run=dry_run)


def perturb_add_single_distraction(dry_run=False):
    """
    Open exactly one side distraction window.
    """
    app = random.choice(["Finder", "Notes", "Calendar", "TextEdit"])
    side = random.choice(["left", "right"])
    w, h = get_screen_size(dry_run=dry_run)
    rect = make_side_panel_rect(w, h, side=side)

    print(f"Perturbation: open one distraction app -> {app} on {side}")
    open_app(app, dry_run=dry_run)
    time.sleep(0.8)
    set_front_window_bounds(app, rect, dry_run=dry_run)


def perturb_single_overlap(dry_run=False):
    """
    Open one browser window and place it so it partially overlaps the current workspace.
    """
    browser = random.choice(BROWSERS)
    url = random.choice(SAFE_URLS)
    w, h = get_screen_size(dry_run=dry_run)

    width = min(820, int(w * 0.5))
    height = min(600, int(h * 0.55))
    x1 = random.randint(max(20, w // 3), max(20, w - width - 20))
    y1 = random.randint(80, max(80, h // 3))
    rect = Rect(x1, y1, x1 + width, y1 + height)

    print(f"Perturbation: one overlapping browser window -> {browser}, {url}")
    open_url(url, browser=browser, dry_run=dry_run)
    time.sleep(1.0)
    set_front_window_bounds(browser, rect, dry_run=dry_run)


def main():
    if sys.platform != "darwin":
        print("This script is for macOS only.")
        sys.exit(1)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "open_app",
            "open_url",
            "move_front_window",
            "single_distraction",
            "single_overlap",
            "random_one",
        ],
        default="random_one",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        print(f"Using seed: {args.seed}")

    mode = args.mode
    if mode == "random_one":
        mode = random.choice([
            "open_app",
            "open_url",
            "move_front_window",
            "single_distraction",
            "single_overlap",
        ])

    print(f"Chosen mode: {mode}")

    if mode == "open_app":
        perturb_open_app(dry_run=args.dry_run)
    elif mode == "open_url":
        perturb_open_url(dry_run=args.dry_run)
    elif mode == "move_front_window":
        perturb_move_front_window(dry_run=args.dry_run)
    elif mode == "single_distraction":
        perturb_add_single_distraction(dry_run=args.dry_run)
    elif mode == "single_overlap":
        perturb_single_overlap(dry_run=args.dry_run)

    print("Done.")


if __name__ == "__main__":
    main()