"""Column-width layout of the hand-drawn pipeline figure (methodology/readout_pipeline.svg).

The wide SVG (readout_pipeline_wide.svg beside this script, 760 x 440 units) holds four stages:
cards 1-2 in a row, then a fork into the geometry branch (3 class axes -> 4 principal curve) and
the ordinal branch (3 ordinal probe -> 4 stakes score). At one column (3.25 in) its text would
print at 3 pt. This script moves the same drawings into two rows, cards 1-2 on top and the four
branch cards below, without redrawing them:
  * the two cards of the top row share the full width and keep their place;
  * the branch block moves under them, centred, and a new fork enters it from the left;
  * every font class grows by 6%, so the smallest text prints at about 6 pt.

Run:  python for_paper/design/readout_pipeline_col.py for_paper/design/readout_pipeline_wide.svg <out.svg>
Then: rsvg-convert -f pdf -o <out.pdf> <out.svg>
"""

from __future__ import annotations

import re
import sys

FONT_SCALE = 1.06
CARD_H = 330  # top-row cards end at y = 338
CARD_W = 200
CARD_X = (4, 214)  # left edges of cards 1 and 2
WIDTH = 418
BLOCK_DX, BLOCK_DY = -396, 354  # branch block: x 456 -> 60, y 8 -> 362
RAIL_X = 50


def widen_labels(lines: list[str]) -> list[str]:
    """Pills and agreement boxes grow with their text, so the larger type stays inside them."""
    out = list(lines)
    for i, s in enumerate(out):
        if "6 axes → curve position" in s:
            out[i] = s.replace("6 axes → curve position", "6 axes → position")  # the card title names the curve
    for i, s in enumerate(out):
        m = re.match(r'(\s*<rect x=")([0-9.]+)(" y="[0-9.]+" width=")([0-9.]+)(" height="16" rx="8".*)', s)
        if m:
            x, w = float(m.group(2)), float(m.group(4))
            nxt = out[i + 1]
            if "6 axes → position" in nxt:
                w = 103.0 / FONT_SCALE  # shorter text
            nw = round(w * FONT_SCALE + 5, 1)
            out[i] = f"{m.group(1)}{x:g}{m.group(3)}{nw:g}{m.group(5)}"
            out[i + 1] = re.sub(r'<text x="[0-9.]+"', f'<text x="{x + nw / 2:g}"', nxt, count=1)
            continue
        m = re.match(r'(\s*<rect x=")([0-9.]+)(" y="[0-9.]+" width=")([0-9.]+)(" height="28" rx="6".*)', s)
        if m:
            x, w = float(m.group(2)), float(m.group(4))
            nw = round(w * FONT_SCALE + 6, 1)
            out[i] = f"{m.group(1)}{x - (nw - w) / 2:g}{m.group(3)}{nw:g}{m.group(5)}"
    return out


def main(src: str, dst: str) -> None:
    lines = open(src).read().split("\n")
    lines = widen_labels(lines)

    def find(pred, start=0):
        for i in range(start, len(lines)):
            if pred(lines[i]):
                return i
        raise ValueError("pattern not found")

    card = [
        find(lambda s, x=x: s.strip().startswith(f'<rect x="{x}" y="8" width="{CARD_W}" height="{CARD_H}"')) for x in CARD_X
    ]
    arrow = find(lambda s: s.strip().startswith('<line x1="204.5" y1="220"'))  # card 1 -> card 2
    block = find(lambda s: s.strip().startswith('<rect x="456" y="8" width="144" height="188"'))
    end = find(lambda s: s.strip() == "</svg>")
    assert card[0] < card[1] < arrow < block < end
    head = lines[: card[0]]
    out = []
    # font sizes in the style block
    for s in head:
        m = re.search(r"font-size: ([0-9.]+)px", s)
        if m:
            s = s.replace(m.group(0), f"font-size: {float(m.group(1)) * FONT_SCALE:.2f}px")
        out.append(s)
    out[0] = f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="792" viewBox="0 0 {WIDTH} 792">'
    out = [s.replace('<rect x="0" y="0" width="760" height="440"', f'<rect x="0" y="0" width="{WIDTH}" height="792"') for s in out]
    clip = [i for i, s in enumerate(out) if 'clipPath id="clip-probe"' in s]
    assert len(clip) == 1
    # the clip rect sits in user space of the clipped group, so it moves with the block (below)

    out += lines[card[0] : arrow + 1]  # the wide fork after the arrow is redrawn below
    # the fork: from the bottom of card 2 into both branches from the left
    c2x = CARD_X[1] + CARD_W / 2
    ent_geo = 102 + BLOCK_DY
    ent_ord = 338 + BLOCK_DY
    xin = 453.5 + BLOCK_DX
    out.append(
        f'  <path d="M {c2x:g} {8 + CARD_H + 1} V 350 H {RAIL_X} V {ent_geo} H {xin}" fill="none" stroke="#72726C" '
        'stroke-width="1.6" marker-end="url(#stage-arr)"/>'
    )
    out.append(
        f'  <path d="M {RAIL_X} {ent_geo} V {ent_ord} H {xin}" fill="none" stroke="#72726C" stroke-width="1.6" '
        'marker-end="url(#stage-arr)"/>'
    )
    out.append(f'  <circle cx="{RAIL_X}" cy="{ent_geo}" r="2.6" fill="#72726C"/>')
    out.append(f'  <g transform="translate({BLOCK_DX},{BLOCK_DY})">')
    out += lines[block:end]
    out.append("  </g>")
    out.append("</svg>")
    open(dst, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
