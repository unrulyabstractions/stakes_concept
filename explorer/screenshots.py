"""Open every view of the explorer from the local folder and save a 1440x900 screenshot.

    uv run --with playwright python explorer/screenshots.py
(run `uv run --with playwright playwright install chromium` once first)
"""

import os
import pathlib
import sys

from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "screenshots"
# set STAKES_FULL_PAGE=<folder> to also save full-length pages there, for checking below the fold
FULL = pathlib.Path(os.environ["STAKES_FULL_PAGE"]) if os.environ.get("STAKES_FULL_PAGE") else None
VIEWS = [
    ("01_overview", "overview"),
    ("02_geometry", "geometry?model=Gemma"),
    ("02b_geometry_compare", "geometry?mode=compare"),
    ("02c_geometry_aligned", "geometry?mode=aligned&model=Olmo"),
    ("03_prompts", "prompts?q=surgery"),
    ("04_controlled_ladders", "controlled?set=ladders"),
    ("04b_controlled_role_swap", "controlled?set=role_swap"),
    ("04c_controlled_situated", "controlled?set=situated"),
    ("05_external", "external"),
    ("06_training", "training"),
    ("07_steering", "steering?model=Qwen3.8"),
    ("07b_steering_muse", "steering?model=Muse"),
    ("08_behavior", "behavior"),
    ("09_robustness", "robustness"),
    ("09b_robustness_grid", "robustness?tab=grid"),
    ("09c_robustness_layers", "robustness?tab=layers"),
    ("09d_robustness_prefix", "robustness?tab=prefix"),
]


def main() -> int:
    OUT.mkdir(exist_ok=True)
    url = (HERE / "index.html").as_uri()
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("pageerror", lambda e: errors.append(f"{page.url}: {e}"))
        page.on("console", lambda m: errors.append(f"{page.url}: {m.text}") if m.type == "error" else None)
        for name, route in VIEWS:
            page.goto(f"{url}#{route}")
            page.wait_for_selector("main#view .view", timeout=60000)
            page.wait_for_function("!document.querySelector('main#view .loading')", timeout=60000)
            page.wait_for_timeout(2500)
            path = OUT / f"{name}.png"
            page.screenshot(path=str(path))
            print(path)
            if FULL:
                page.screenshot(path=str(FULL / f"{name}.png"), full_page=True)
        browser.close()
    for e in errors:
        print("ERROR", e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
