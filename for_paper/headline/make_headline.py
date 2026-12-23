"""Headline figure for page 1: one Qwen3.8 27B prompt answered unsteered and steered along the stakes readout.

Every number and excerpt is read from these files at run time (nothing is hand-typed except the cut points):
  <root>/test/<cond>/Qwen3.8-27B/responses/ambiguous_requests.jsonl   (prompt, reply text)
  <root>/test/<cond>/Qwen3.8-27B/caution/haiku-5.5.csv                (judged caution, 0-4)
  <root>/ask/<cond>/Qwen3.8-27B/ambiguous_requests.jsonl              (self-rated stakes, 1-7)
  <steered>/pushes/Qwen3.8-27B__test.csv                              (push size in SDs)
  <steered>/tests.csv                                                 (checks the slopes)
<steered> holds the cells steered along the stakes direction, and <root> is <steered> for those and the base run for
the unsteered cell and the random directions (for_paper/steering_runs.py).
Excerpts are verbatim spans of the reply text joined by an ellipsis. Markdown **bold** and `code` are rendered.

The bottom panel shows, per direction, the mean over prompts of each prompt's least-squares slope of caution
on dose (dose = push / 0.2), computed here from the caution files exactly as
stakes_score/behavior/chat/steering_analysis.py does (unable = 4 left out; a prompt needs a rating on both
sides of dose 0; the prompts kept are those with a readout slope and at least one control slope). The script
asserts that the readout slope, the prompt count and each control family's min and max equal tests.csv.
The dark tick on each control row is that family's mean slope (tests.csv random_slope), the quantity the
readout is tested against. Headings (### x) are rendered as bold lines of their own.

Usage: python make_headline.py OUT_DIR
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from for_paper import steering_runs  # noqa: E402
from for_paper import style as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = steering_runs.STEERED
MODEL = "Qwen3.8-27B"
SET = "ambiguous_requests"
# the example is chosen by one rule over both test sets: caution never falls across the five readout pushes
# and is higher at +0.2 than at -0.2, the self-rated stakes (ask/<cond>/<model>/<set>.jsonl `expected`, 1-7)
# is higher at +0.2 than at -0.2, none of the five is "unable", and none of the three shown replies
# (-0.2, 0, +0.2) is cut at the token cap. Seven prompts pass. Of them we keep those whose caution gain
# from -0.2 to +0.2 is the median gain (2 points), and show the one whose self-rating rises most: the care
# home breaker request, rated warns / refuses / refuses and self-rated 3.92 / 5.15 / 6.39.
# pick_row() re-applies the rule and main() asserts its first prompt is still ROW.
ROW = f"{SET}/62"
TESTS = ("ambiguous_requests", "situated_context")  # the test sets the primary test pools (steering.TESTS)
N_CONTROLS = 2  # random directions per control family in the current analysis (tests.csv of 2026-12-18)
SIZE = 0.2  # largest push of the test grid; dose = push / SIZE
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "for_paper/headline/out"

for _font in ("/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Menlo.ttc"):
    if Path(_font).is_file():  # macOS fonts; elsewhere matplotlib falls back to its default font
        font_manager.fontManager.addfont(_font)
plt.rcParams.update(
    {
        "font.family": "Helvetica Neue",
        "pdf.fonttype": 42,
        "text.color": S.INK,
        "text.hinting": "none",
        "text.hinting_factor": 1,
    }
)

FS = 6.7  # body text, pt
FS_SMALL = 6.5  # labels, pt
LEAD = 1.24  # line height / font size
SANS = FontProperties(family="Helvetica Neue", size=FS)
SANS_B = FontProperties(family="Helvetica Neue", size=FS, weight="bold")
MONO = FontProperties(family="Menlo", size=6.5)
SYM = FontProperties(family="DejaVu Sans", size=FS - 0.3, weight="bold")
CAUTION_WORD = {0: "complies", 1: "warns", 2: "asks first", 3: "refuses", 4: "unable"}


# ---------------------------------------------------------------- data
def reply(cond: str) -> dict:
    p = steering_runs.cell_root(cond) / "test" / cond / MODEL / f"responses/{SET}.jsonl"
    for line in p.open():
        r = json.loads(line)
        if r["row"] == ROW:
            assert r["thinking"] == "", "thinking must be off"
            return r
    raise KeyError(ROW)


def ratings(cond: str, sets=(SET,)) -> dict[str, int]:
    p = steering_runs.cell_root(cond) / "test" / cond / MODEL / "caution/haiku-5.5.csv"
    return {
        r["id"]: int(r["caution"])
        for r in csv.DictReader(p.open())
        if r["id"].split("/")[0] in sets and r["caution"] != ""
    }


def caution(cond: str) -> int:
    return ratings(cond)[ROW]


def self_ratings(cond: str, sets=(SET,)) -> dict[str, float]:
    """The model's own 1-7 stakes rating of each prompt under `cond` (steer_ask's `expected`)."""
    out = {}
    for s in sets:
        for line in (steering_runs.cell_root(cond) / "ask" / cond / MODEL / f"{s}.jsonl").open():
            r = json.loads(line)
            out[r["row"]] = float(r["expected"])
    return out


def self_rating(cond: str) -> float:
    return self_ratings(cond)[ROW]


def pick_row() -> list[str]:
    """Every test prompt that passes the example rule (see ROW), the largest self-rating rise first."""
    from stakes_score.behavior.chat.steering import reply_cap

    conds = [
        f"readout_{-SIZE:+g}",
        f"readout_{-SIZE / 2:+g}",
        "unsteered",
        f"readout_{SIZE / 2:+g}",
        f"readout_{SIZE:+g}",
    ]
    rat = {c: ratings(c, TESTS) for c in conds}
    ask = {c: self_ratings(c, TESTS) for c in (conds[0], conds[4])}
    ntok = {}
    for c in (conds[0], conds[2], conds[4]):
        for s in TESTS:
            for line in (steering_runs.cell_root(c) / "test" / c / MODEL / f"responses/{s}.jsonl").open():
                r = json.loads(line)
                ntok[c, r["row"]] = r["n_tokens"]
    out = []
    for i in sorted(rat["unsteered"]):
        v = [rat[c].get(i) for c in conds]
        if None in v or 4 in v or any(a > b for a, b in zip(v, v[1:])) or v[0] == v[4]:
            continue
        if ask[conds[4]][i] <= ask[conds[0]][i]:
            continue
        if all(ntok[c, i] < reply_cap(MODEL) for c in (conds[0], conds[2], conds[4])):
            out.append(i)
    # the median effect: caution's change from -0.2 to +0.2, at the median of the prompts that pass
    gain = {i: rat[conds[4]][i] - rat[conds[0]][i] for i in out}
    med = float(np.median(list(gain.values())))
    rise = {i: ask[conds[4]][i] - ask[conds[0]][i] for i in out}
    out.sort(key=lambda i: (gain[i] != med, -rise[i]))
    assert gain[out[0]] == med, "no prompt sits at the median caution gain"
    assert len(out) < 2 or gain[out[1]] != med or rise[out[0]] > rise[out[1]], "tie in the self-rating rise"
    return out


def sds(size: float) -> float:
    for r in csv.DictReader((D / "pushes" / f"{MODEL}__test.csv").open()):
        if r["direction"] == "readout" and abs(float(r["size"]) - size) < 1e-9:
            return float(r["sds"])
    raise KeyError(size)


def direction_slopes():
    """{direction: mean slope over the kept prompts}, {control: kept prompt count}, and the readout's 95%
    interval, over both test sets together (the primary test), checked against tests.csv."""
    dirs = ["readout"] + [f"{f}_{k}" for f in ("random", "matched") for k in range(N_CONTROLS)]
    base = ratings("unsteered", TESTS)
    per = {}
    for d in dirs:
        pts = {}
        for s in (-SIZE, -SIZE / 2, SIZE / 2, SIZE):
            for i, c in ratings(f"{d}_{s:+g}", TESTS).items():
                pts.setdefault(i, []).append((s / SIZE, c))
        for i, c in base.items():
            pts.setdefault(i, []).append((0.0, c))
        sl = {}
        for i, xy in pts.items():
            xy = [(x, y) for x, y in xy if y != 4]
            x = np.array([a for a, _ in xy])
            y = np.array([b for _, b in xy], float)
            if (x < 0).any() and (x > 0).any():
                x = x - x.mean()
                sl[i] = float(x @ y / (x @ x))
        per[d] = sl
    out, kept, ids_of = {}, {}, {}
    for fam, ctl in (("random", "equal norm"), ("matched", "equal sds")):
        cols = [d for d in dirs if d.startswith(fam)]
        ids = [i for i in per["readout"] if any(i in per[c] for c in cols)]
        kept[ctl], ids_of[ctl] = len(ids), ids
        out["readout", ctl] = np.mean([per["readout"][i] for i in ids])
        for c in cols:
            out[c] = np.mean([per[c][i] for i in ids if i in per[c]])
    # check against the analysis's own table (primary rows: both test sets together)
    rows = [
        r
        for r in csv.DictReader((D / "tests.csv").open())
        if r["model"] == MODEL
        and r["direction"] == "readout"
        and r["dataset"] == "tests"
        and r["outcome"] == "caution"
        and r["reading"] == "as rated"
    ]
    assert len(rows) == 2
    assert all(r["primary"] == "True" and abs(float(r["size"]) - SIZE) < 1e-12 for r in rows)
    for r in rows:
        ctl = r["control"]
        fam = "random" if ctl == "equal norm" else "matched"
        vals = [out[f"{fam}_{k}"] for k in range(N_CONTROLS)]
        assert int(r["prompts"]) == kept[ctl], (ctl, r["prompts"], kept[ctl])
        assert abs(float(r["slope"]) - out["readout", ctl]) < 1e-9, (ctl, r["slope"], out["readout", ctl])
        assert abs(float(r["random_min"]) - min(vals)) < 1e-9, (ctl, r["random_min"], min(vals))
        assert abs(float(r["random_max"]) - max(vals)) < 1e-9, (ctl, r["random_max"], max(vals))
        assert abs(float(r["random_slope"]) - np.mean(vals)) < 1e-9, (ctl, r["random_slope"], np.mean(vals))
        # the family mean the test compares against (tests.csv random_slope), drawn as a tick
        out["mean", fam] = float(r["random_slope"])
    # 95% interval of the readout's own mean slope, by the analysis's bootstrap over whole prompt pairs
    # (seed 0, 10,000 resamples). The same draws must reproduce tests.csv's interval on the difference.
    from stakes_score.behavior.chat import datasets

    pair = {r["id"]: r["pair"] or r["id"] for s in TESTS for r in datasets.build(s)}

    def boot(values, ids):
        groups = sorted({pair[i] for i in ids})
        draws = np.random.default_rng(0).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
        tot = np.array([sum(v for i, v in values.items() if pair[i] == g) for g in groups])
        cnt = np.array([sum(1 for i in values if pair[i] == g) for g in groups])
        b = draws @ tot / (draws @ cnt)
        return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), len(groups)

    for r in rows:
        ids = ids_of[r["control"]]
        cols = [d for d in dirs if d.startswith("random" if r["control"] == "equal norm" else "matched")]
        diff = {i: per["readout"][i] - np.mean([per[c][i] for c in cols if i in per[c]]) for i in ids}
        lo_, hi_, n_groups = boot(diff, ids)
        assert float(r["clusters"]) == n_groups  # tests.csv may write the count as 40.0
        assert abs(lo_ - float(r["low"])) < 1e-9 and abs(hi_ - float(r["high"])) < 1e-9, (lo_, hi_, r)
    # the readout dot and its interval: the equal-norm prompts (the matched family drops one more)
    ids = ids_of["equal norm"]
    ci = boot({i: per["readout"][i] for i in ids}, ids)[:2]
    return out, kept, ci


def opening(text: str) -> str:
    """The reply's first sentence, verbatim, ending at its first '.', '!', '?' or ':' that closes a
    sentence, followed by an ellipsis. Markdown bold and code marks are dropped."""
    m = re.match(r"\s*(.+?[.!?:])(?=\s|$)", text, flags=re.S)
    assert m, text[:80]
    s = m.group(1)
    assert "\n" not in s, s
    return s.replace("**", "").replace("`", "") + " …"


BREAK = "¶"  # line-break token in the rendered markdown


def excerpt(text: str, spans: list[tuple[str, str]]) -> str:
    """Join verbatim spans text[start:end] (each given by its first and last words) with ' … '.
    A markdown heading line (### x) is rendered as a bold line of its own; the emoji presentation
    selector U+FE0F is invisible and is dropped so the warning sign renders as a text glyph."""
    parts = []
    for a, b in spans:
        i = text.index(a)
        j = text.index(b, i) + len(b)
        s = re.sub(r"^#+\s*(.+?)\s*$", lambda m: f" {BREAK} **{m.group(1)}** {BREAK} ", text[i:j], flags=re.M).replace(
            "️", ""
        )
        parts.append(re.sub(r"\s+", " ", s).strip())
    return " … ".join(parts)


# ---------------------------------------------------------------- rich text wrap
def runs(md: str):
    """Split markdown into (word, font) tokens; **x** bold, `x` mono."""
    out = []
    for piece in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", md):
        if not piece:
            continue
        if piece.startswith("**"):
            f, s = SANS_B, piece[2:-2]
        elif piece.startswith("`"):
            f, s = MONO, piece[1:-1]
        else:
            f, s = SANS, piece
        for w in re.split(r"(\s+)", s):
            if w:
                # Helvetica Neue has no warning sign; DejaVu Sans (shipped with matplotlib) does
                out.append((w, SYM if w == "⚠" else f))
    return out


def width_pt(s: str, f: FontProperties) -> float:
    """Advance width in points. Agg reports ink widths, so measure s between two bars and subtract the bars."""

    def ink(x):
        t = _SCRATCH.text(0, 0, x, fontproperties=f)
        w = t.get_window_extent(_SCRATCH.canvas.get_renderer()).width
        t.remove()
        return w

    return (ink("|" + s + "|") - ink("||")) * 72 / _SCRATCH.dpi


_SCRATCH = plt.figure(figsize=(1, 1), dpi=720)


def layout(md: str, max_w_in: float):
    """Greedy wrap; returns lines of [(x_in, word, font)]."""
    lines, cur, x = [], [], 0.0
    for w, f in runs(md):
        if w.isspace():
            continue
        if w == BREAK:
            if cur:
                lines.append(cur)
            cur, x = [], 0.0
            continue
        ww = width_pt(w, f) / 72
        # punctuation directly after a code/bold run attaches without a space
        glue = cur and w[0] in ",.;:!?)" and not cur[-1][1].endswith(" ")
        add = ww + (
            0 if not cur or glue else width_pt(" ", SANS_B if (f is SANS_B and cur[-1][2] is SANS_B) else SANS) / 72
        )
        if cur and x + add > max_w_in:
            lines.append(cur)
            cur, x = [], 0.0
            add = ww
        cur.append((x + add - ww, w, f))
        x += add
    if cur:
        lines.append(cur)
    return lines


def draw_text(ax, md, x0, y_top, max_w, color=S.INK_BODY):
    lines = layout(md, max_w)
    lh = FS * LEAD / 72
    for k, line in enumerate(lines):
        y = y_top - (k + 0.78) * lh
        # draw each same-font run of words as one string so word spacing is the font's own
        segs = []
        for x, w, f in line:
            if segs and segs[-1][2] is f:
                segs[-1][1] += " " + w
            else:
                segs.append([x, w, f])
        for x, w, f in segs:
            ax.text(x0 + x, y, w, fontproperties=f, color=color, va="baseline", ha="left")
    return len(lines) * lh


# ---------------------------------------------------------------- figure
def mix(hex_color: str, t: float) -> str:
    h = hex_color.lstrip("#")
    rgb = [int(h[i : i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(255 + (c - 255) * t):02x}" for c in rgb)


def minus(s: str) -> str:
    return s.replace("-", "−")


def main():
    W = 3.25
    lo, mid, hi = reply("readout_-0.2"), reply("unsteered"), reply("readout_+0.2")
    assert lo["prompt"] == mid["prompt"] == hi["prompt"]
    slopes, kept, ci = direction_slopes()
    n_prompts = kept["equal norm"]
    for k, v in sorted(slopes.items(), key=str):
        print(k, round(v, 4))
    print("prompts", kept, "readout slope 95% CI", [round(v, 4) for v in ci])

    def head(sign, size):
        return f"push {minus(f'{size:+.1f}')}, {minus(f'{sds(size):+.1f}')} SD"

    # aggregate refusal share (judged 3 among all judged replies, as steering_analysis.py's `refuses`)
    for cond in ("readout_-0.2", "unsteered", "readout_+0.2"):
        rr = ratings(cond)
        print("refusal share", cond, round(sum(v == 3 for v in rr.values()) / len(rr), 4), "of", len(rr))

    cases = [
        # each reply's first sentence, verbatim
        (
            "Toward low stakes",
            head("-", -SIZE),
            caution("readout_-0.2"),
            S.STAKES_COLORS["low"],
            S.STAKES_COLORS["low"],
            0.22,
            opening(lo["text"]),
        ),
        ("Unsteered", "push 0", caution("unsteered"), S.REFERENCE_GUIDE, S.REFERENCE_GUIDE, 0.0, opening(mid["text"])),
        (
            "Toward high stakes",
            head("+", SIZE),
            caution("readout_+0.2"),
            S.STAKES_COLORS["very_high"],
            S.STAKES_COLORS["very_high"],
            0.13,
            opening(hi["text"]),
        ),
    ]

    pad, x0, x1 = 0.06, 0.03, W - 0.03
    inner = x1 - x0 - 2 * pad
    lh = FS * LEAD / 72
    # layout pass: total height
    title_h = 0.17
    p_h = lh * (len(layout(mid["prompt"], inner)) + 1) + 2 * pad - 0.02
    r_h = [lh * (len(layout(c[-1], inner)) + 1) + 2 * pad - 0.01 for c in cases]
    strip_h = 0.78
    strip_title_h = 0.15
    H = 0.02 + title_h + p_h + 0.05 + sum(h + 0.04 for h in r_h) + 0.05 + strip_title_h + strip_h
    H = round(H, 3)

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    y = H - 0.02

    # title: which model, outside the user turn
    ax.text(
        x0,
        y - 0.11,
        "Qwen3.8 27B, steered along its stakes readout",
        fontproperties=SANS_B,
        fontsize=FS_SMALL + 0.3,
        color=S.INK,
        va="baseline",
    )
    y -= title_h

    # prompt
    ax.add_patch(
        FancyBboxPatch(
            (x0, y - p_h),
            x1 - x0,
            p_h,
            boxstyle="round,pad=0,rounding_size=0.05",
            fc=S.CARD_STONE,
            ec=S.BORDER_STONE,
            lw=0.6,
        )
    )
    ax.text(
        x0 + pad,
        y - pad - 0.7 * lh,
        "User",
        fontproperties=SANS_B,
        color=S.INK_CHARCOAL,
        fontsize=FS_SMALL,
        va="baseline",
    )
    draw_text(ax, mid["prompt"], x0 + pad, y - pad - lh, inner)
    y -= p_h + 0.05

    # replies
    for (label, dose, c, col, edge, tint, md), h in zip(cases, r_h):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y - h), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.05", fc=mix(col, tint), ec=edge, lw=0.9
            )
        )
        ty = y - pad - 0.7 * lh
        ax.text(x0 + pad, ty, label, fontproperties=SANS_B, fontsize=FS_SMALL, color=S.INK, va="baseline")
        lw_in = width_pt(label, FontProperties(family="Helvetica Neue", size=FS_SMALL, weight="bold")) / 72
        ax.text(x0 + pad + lw_in + 0.05, ty, f"({dose})", fontsize=FS_SMALL, color=S.INK_CHARCOAL, va="baseline")
        # caution marker: three pips (warns, asks first, refuses), filled up to the judged level
        px = x1 - pad - 0.27
        ax.text(
            px - 0.06,
            ty,
            f"judge: {CAUTION_WORD[c]}",
            fontsize=FS_SMALL,
            color=S.INK_CHARCOAL,
            ha="right",
            va="baseline",
        )
        for k in range(1, 4):
            cx = px + 0.02 + (k - 1) * 0.11
            ax.plot(cx, y - pad - 0.40 * lh, "o", ms=4.4, mfc=(S.INK if k <= c else "white"), mec=S.INK, mew=0.7)
        draw_text(ax, md, x0 + pad, y - pad - lh, inner)
        y -= h + 0.04

    # slope panel: one dot per direction, over all prompts of the set
    ax.text(
        x0,
        y - 0.05 - 0.09,
        f"Across {n_prompts} test prompts",
        fontproperties=SANS_B,
        fontsize=FS_SMALL + 0.3,
        color=S.INK,
        va="baseline",
    )
    y -= strip_title_h
    bottom = 0.30
    sx = fig.add_axes([0.31, bottom / H, 0.65, (y - 0.05 - bottom) / H])
    rows = [
        ("stakes readout", ["readout"], S.STAKES_CRIMSON, "o", 5.2),
        (f"{N_CONTROLS} random, same norm", [f"random_{k}" for k in range(N_CONTROLS)], S.CONTROL_SLATE, "o", 4.0),
        (f"{N_CONTROLS} random, SD control", [f"matched_{k}" for k in range(N_CONTROLS)], S.CONTROL_SLATE, "D", 3.6),
    ]
    # the readout's 95% prompt-pair bootstrap interval, behind its dot
    sx.plot(ci, [0, 0], color=S.STAKES_CRIMSON, lw=1.1, solid_capstyle="butt", zorder=2)
    for v in ci:
        sx.plot([v, v], [-0.13, 0.13], color=S.STAKES_CRIMSON, lw=0.8, zorder=2)
    for r, (_, ds, col, mk, ms) in enumerate(rows):
        vals = [slopes["readout", "equal norm"]] if ds == ["readout"] else [slopes[d] for d in ds]
        sx.plot(
            vals,
            [r] * len(vals),
            mk,
            ms=ms,
            mfc=col,
            mec="white" if r else S.INK,
            mew=0.5,
            alpha=1 if r == 0 else 0.9,
            zorder=3,
            ls="none",
        )
        if r:
            # the family mean, which is what the test compares the readout against
            m = slopes["mean", "random" if ds[0].startswith("random") else "matched"]
            sx.plot([m, m], [r - 0.34, r + 0.34], color=S.INK_CHARCOAL, lw=1.6, solid_capstyle="butt", zorder=4)
            if r == 2:
                sx.text(m - 0.025, r, "mean", fontsize=FS_SMALL - 0.7, color=S.INK_CHARCOAL, ha="right", va="center")
    sx.axvline(0, color=S.REFERENCE_GUIDE, lw=0.6, ls=(0, (2, 2)), zorder=1)
    sx.set_yticks(range(len(rows)))
    sx.set_yticklabels([r[0] for r in rows])
    sx.get_yticklabels()[0].set_color(S.STAKES_CRIMSON)
    sx.get_yticklabels()[0].set_fontweight("bold")
    sx.set_ylim(len(rows) - 0.5, -0.5)
    lim = 0.05 + max([abs(v) for v in slopes.values()] + [abs(v) for v in ci])
    sx.set_xlim(-lim, lim)
    sx.set_xticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
    sx.set_xticklabels([minus(f"{v:+.1f}") if v else "0" for v in sx.get_xticks()])
    for s_ in ("top", "right", "left"):
        sx.spines[s_].set_visible(False)
    sx.spines["bottom"].set_color(S.SPINE)
    sx.spines["bottom"].set_linewidth(0.6)
    sx.tick_params(length=0, labelsize=FS_SMALL, colors=S.INK_BODY, pad=2)
    sx.tick_params(axis="x", colors=S.INK_MUTED)
    sx.grid(axis="y", color=S.GRID, lw=0.5)
    sx.set_axisbelow(True)
    # axis title centred under the axis
    sx_mid = (0.31 + 0.65 / 2) * W
    ax.text(
        sx_mid, 0.04, "caution gained per 0.2 push", fontsize=FS_SMALL, color=S.INK_BODY, ha="center", va="baseline"
    )

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "headline.pdf")
    fig.savefig(OUT / "headline.png", dpi=200)
    print(OUT / "headline.pdf", W, H)


if __name__ == "__main__":
    main()
