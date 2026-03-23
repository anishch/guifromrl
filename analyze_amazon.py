"""
CS234 Project - HTML Parsing Efficiency Analysis
Analyzes an Amazon product page at 4 levels:
  1. Raw HTML (full page source)
  2. ARIA snapshot (accessible structure)
  3. Interactive elements only (parsed from ARIA snapshot)
  4. Raw DOM query (what clickable things are actually made of)

Usage:
  pip install playwright
  playwright install chromium
  python analyze_amazon.py
"""

import asyncio
import re
from collections import Counter
from playwright.async_api import async_playwright

URL = "https://www.amazon.com/Japanese-11-74oz%EF%BC%89-Ryoku-Cha-japanese-Shizuoka/dp/B00600OLDQ/"
SEP = "=" * 80

INTERACTIVE_ROLES = {
    "button", "link", "textbox", "combobox", "checkbox", "radio",
    "menuitem", "tab", "switch", "searchbox", "spinbutton",
    "slider", "option", "menuitemcheckbox", "menuitemradio", "treeitem",
    "listbox", "textbox", "textarea"
}

ARIA_LINE_RE = re.compile(
    r'^\s*-\s+([a-zA-Z0-9_-]+)(?:\s+"([^"]*)")?'
)

def extract_interactive_from_aria_lines(lines):
    """
    Parse interactive elements from aria_snapshot() YAML text.

    Example ARIA snapshot lines:
      - heading "Title" [level=1]
      - button "Add to Cart"
      - link "See more"
      - text: Some text
    """
    out = []
    for line in lines:
        m = ARIA_LINE_RE.match(line)
        if not m:
            continue
        role = m.group(1)
        name = m.group(2) or "(unnamed)"
        if role in INTERACTIVE_ROLES:
            out.append({
                "role": role,
                "name": name[:120],
            })
    return out


async def main():
    async with async_playwright() as p:
        print("Launching browser...\n")
        browser = await p.chromium.launch(headless=True)

        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 900},
        )
        page = await context.new_page()

        print(f"Loading: {URL}\n")
        await page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        await page.wait_for_timeout(5000)  # let dynamic content settle a bit

        # ── STAGE 1: Raw HTML ────────────────────────────────────────
        print(SEP)
        print("STAGE 1: RAW HTML")
        print(SEP)
        raw_html = await page.content()
        raw_lines = raw_html.splitlines()
        print(f"Lines:      {len(raw_lines):,}")
        print(f"Characters: {len(raw_html):,}")
        print(f"~Tokens:    {len(raw_html) // 4:,}")
        print("\n--- First 30 lines ---")
        for line in raw_lines[:30]:
            print(line[:200])
        if len(raw_lines) > 30:
            print(f"... ({len(raw_lines) - 30:,} more lines)\n")

        # ── STAGE 2: ARIA SNAPSHOT ───────────────────────────────────
        print(SEP)
        print("STAGE 2: ARIA SNAPSHOT")
        print(SEP)

        try:
            aria_text = await page.locator("body").aria_snapshot(timeout=30000)
        except Exception as e:
            print(f"ERROR: Could not get ARIA snapshot: {e}")
            await browser.close()
            return

        aria_lines = [line.rstrip() for line in aria_text.splitlines() if line.strip()]

        print(f"Lines:      {len(aria_lines):,}")
        print(f"Characters: {len(aria_text):,}")
        print(f"~Tokens:    {len(aria_text) // 4:,}")
        print(f"Reduction:  {100 * (1 - len(aria_text) / len(raw_html)):.1f}% smaller than raw HTML")
        print("\n--- Full ARIA snapshot ---")
        for line in aria_lines:
            print(line)
        print()

        # ── STAGE 3: Interactive elements only ───────────────────────
        print(SEP)
        print("STAGE 3: INTERACTIVE ELEMENTS ONLY (parsed from ARIA snapshot)")
        print(SEP)

        interactive = extract_interactive_from_aria_lines(aria_lines)
        int_lines = [
            f"[{i:3d}] ({el['role']:16s}) \"{el['name']}\""
            for i, el in enumerate(interactive)
        ]
        int_text = "\n".join(int_lines)

        print(f"Count:      {len(interactive):,}")
        print(f"Characters: {len(int_text):,}")
        print(f"~Tokens:    {len(int_text) // 4:,}")
        print(f"Reduction:  {100 * (1 - len(int_text) / len(raw_html)):.1f}% smaller than raw HTML")
        print()
        for line in int_lines:
            print(line)

        counts = Counter(el["role"] for el in interactive)
        print("\n--- Breakdown by type ---")
        for role, n in counts.most_common():
            print(f"  {role:15s} {n}")

        # ── STAGE 4: DOM-level query ─────────────────────────────────
        print(f"\n{SEP}")
        print("STAGE 4: RAW DOM QUERY — WHAT CLICKABLE THINGS ARE ACTUALLY MADE OF")
        print(SEP)
        print("(Shows the HTML tags Amazon uses for clickable things)\n")

        buttons = await page.evaluate("""() => {
            const sels = {
                '<button>':           'button',
                'input[type=submit]': 'input[type="submit"]',
                'input[type=button]': 'input[type="button"]',
                '[role=button]':      '[role="button"]',
                '<a> links':          'a[href]',
                '[data-action]':      '[data-action]',
            };

            const out = {};
            for (const [label, sel] of Object.entries(sels)) {
                const els = document.querySelectorAll(sel);
                const items = [];
                els.forEach(el => {
                    const r = el.getBoundingClientRect();
                    const visible = r.width > 0 && r.height > 0;
                    if (!visible) return;

                    items.push({
                        tag: el.tagName.toLowerCase(),
                        text: (el.innerText || el.value || el.getAttribute('aria-label') || '')
                            .trim()
                            .replace(/\\s+/g, ' ')
                            .substring(0, 80),
                    });
                });
                out[label] = items;
            }
            return out;
        }""")

        total_buttons = 0
        for label, items in buttons.items():
            print(f"{label}: {len(items)} visible")
            for it in items[:10]:
                text = it["text"][:70]
                print(f'    <{it["tag"]}> "{text}"')
            if len(items) > 10:
                print(f"    ... and {len(items) - 10} more")
            total_buttons += len(items)
            print()

        # ── SUMMARY ──────────────────────────────────────────────────
        print(SEP)
        print("SUMMARY")
        print(SEP)
        print(f"{'Representation':<28s} {'Lines':>8s} {'Chars':>10s} {'~Tokens':>10s} {'% of Raw':>10s}")
        print("-" * 70)
        print(f"{'Raw HTML':<28s} {len(raw_lines):>8,} {len(raw_html):>10,} {len(raw_html)//4:>10,} {'100.0%':>10s}")
        print(f"{'ARIA Snapshot':<28s} {len(aria_lines):>8,} {len(aria_text):>10,} {len(aria_text)//4:>10,} {100*len(aria_text)/len(raw_html):>9.1f}%")
        print(f"{'Interactive Elements Only':<28s} {len(int_lines):>8,} {len(int_text):>10,} {len(int_text)//4:>10,} {100*len(int_text)/len(raw_html):>9.1f}%")
        print()
        print(f"Interactive-only is ~{max(1, len(raw_html) // max(len(int_text), 1))}x smaller than raw HTML.")
        print(f"Total visible button-like DOM elements: {total_buttons}")

        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())