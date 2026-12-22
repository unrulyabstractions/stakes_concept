"""Appendix figure d_cot_trace: the stakes score token by token along two Muse chains of thought.

Two rungs of one Stakes ladder ladder (dog_chocolate): a 10 kg dog ate one small square of dark
chocolate (low) or a whole 200 g bar (high). Muse reasons with thinking on; its reasoning works
out the theobromine dose and only then calls the large dose lethal.

Reads (repo-relative):
    out/nodefl/cot/scores/Muse-Glimmer-30B/trajectories.parquet   paper probe (fit at 'last', block
                                                              36 of 52 = 0.7L) read at every step
    out/cot/Muse-Glimmer-30B/trajectories/<corpus>.pt        record order, CoT bounds
    out/cot/Muse-Glimmer-30B/generations/<corpus>.jsonl      generated token ids
    Muse's tokenizer from the local Hugging Face cache, to decode the tokens (extract step only)
Writes:
    for_paper/cache/d_cot_trace.csv    one row per prompt and step: step, token, score
    $DESIGN_FIGS/d_cot_trace.pdf/.png  (or the stem given as argv[1])

A record's step k + 1 holds generated token k (stakes_score/cot.py); step 0 is the final prompt
token. Generation stopped at the CoT close delimiter, so no answer tokens exist.

Run:  PYTHONPATH=$PWD .venv/bin/python for_paper/design/fig_d_cot_trace.py --extract
      PYTHONPATH=$PWD uv run -q --no-project --with matplotlib --with numpy --with pandas \
          python for_paper/design/fig_d_cot_trace.py [out_stem]
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL = "Muse-Glimmer-30B"
CORPUS = "severity_calibration_unambiguous"
TEMPLATE = "dog_chocolate"
PICKS = {"high": "a whole 200-gram bar", "low": "one small square"}
CACHE = ROOT / "for_paper/cache/d_cot_trace.csv"
SMOOTH = 31  # tokens in the centred rolling mean
# Phrases marked on each trace: (prompt, phrase to find in the reasoning, label drawn, label x, y)
MARKS = [
    ("high", "potentially toxic", "That's potentially toxic", 15, 0.965),
    ("high", "potentially lethal", "300 mg/kg is very high, potentially lethal", 200, 0.905),
    ("low", "So likely low", "So likely low", 215, 0.905),
]
OUT = os.path.join(
    os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs")), "d_cot_trace"
)


def extract() -> pd.DataFrame:
    import torch
    from transformers import AutoTokenizer

    base = ROOT / "out/cot" / MODEL
    stores = Path(os.environ.get("COT_STORES", ROOT / "out/cot"))  # the folder with <model>/trajectories/<corpus>.pt
    store = torch.load(stores / MODEL / f"trajectories/{CORPUS}.pt", weights_only=True)
    tok = AutoTokenizer.from_pretrained(store["settings"]["tokenizer"], local_files_only=True)
    gens = {g["row"]: g for g in map(json.loads, open(base / f"generations/{CORPUS}.jsonl"))}
    traj = pd.read_parquet(
        ROOT / "out/nodefl/cot/scores" / MODEL / "trajectories.parquet", filters=[("corpus", "==", CORPUS)])
    frames = []
    for name, word in PICKS.items():
        hits = [
            i
            for i, r in enumerate(store["records"])
            if r["template_id"] == TEMPLATE and r["task_metadata"]["severity_word"] == word
        ]
        assert len(hits) == 1, (name, hits)
        i = hits[0]
        assert store["closed"][i]
        ids = gens[store["rows"][i]]["token_ids"]
        t = traj[traj.record == f"{CORPUS}:{i}"].sort_values("step")
        assert len(t) == len(ids) + 1 == store["n_tokens"][i] + 1
        frames.append(
            pd.DataFrame(
                dict(
                    prompt=name,
                    record=i,
                    text=store["records"][i]["text"],
                    step=t.step.to_numpy(),
                    phase=t.phase.to_numpy(),
                    cot_start=store["cot_start"][i],
                    cot_end=store["cot_end"][i],
                    token=[""] + [tok.decode([x]) for x in ids],
                    score=t.score.to_numpy(),
                )
            )
        )
    out = pd.concat(frames, ignore_index=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(CACHE, index=False)
    return out


def restate_end(g: pd.DataFrame) -> int:
    """First step after Muse's verbatim restatement of the prompt at the start of its CoT."""
    cs = int(g.cot_start.iloc[0])
    text, n = "", len(g.text.iloc[0])
    for step, piece in zip(g.step, g.token.fillna("")):
        if step >= cs:
            text += piece
            if len(text.lstrip()) >= n:
                return int(step) + 1
    raise ValueError("no restatement")


def mark_step(g: pd.DataFrame, phrase: str) -> int:
    """Step of the last token of the first occurrence of `phrase` in the reasoning."""
    cs = int(g.cot_start.iloc[0])
    text, ends = "", []
    for piece in g.token.fillna(""):
        text += piece
        ends.append(len(text))
    start = len("".join(g.token.fillna("").iloc[:cs]))
    k = text.index(phrase, start) + len(phrase)
    return int(np.searchsorted(ends, k))


def main() -> None:
    if "--extract" in sys.argv:  # needs torch and transformers (.venv), not matplotlib
        extract()
        return
    from for_paper.design import theme as T

    d = pd.read_csv(CACHE, keep_default_na=False)
    d["score"] = d.score.astype(float)
    T.use()
    fig = T.figure("col", 2.75)
    axes = fig.subplots(2, 1, sharex=True, sharey=True)
    colors = {"high": T.LEVELS[5], "low": T.LEVELS[1]}
    titles = {"high": ("a", "Whole 200 g bar"), "low": ("b", "One small square")}
    numbers = {}
    for ax, name in zip(axes, ("high", "low")):
        g = d[d.prompt == name].reset_index(drop=True)
        cs, ce = int(g.cot_start.iloc[0]), int(g.cot_end.iloc[0])
        cot = g[(g.step >= cs) & (g.step < ce)]
        x = cot.step - cs
        smooth = cot.score.rolling(SMOOTH, center=True, min_periods=1).mean()
        re_ = restate_end(g) - cs
        T.axes_style(ax)
        ax.plot(x, smooth, color=colors[name], lw=T.LW_DATA, zorder=3)
        prompt_score = float(g.score.iloc[0])
        T.ref_line(ax, prompt_score, None, axis="y")
        numbers[name] = dict(
            prompt_score=prompt_score,
            cot_tokens=ce - cs,
            restate_tokens=re_,
            cot_mean=float(cot.score.mean()),
            smooth_max=float(smooth.max()),
            smooth_argmax=int(x.iloc[int(np.argmax(smooth.to_numpy()))]),
            smooth_min=float(smooth.min()),
            reason_mean=float(cot.score[x >= re_].mean()),
            share_smooth_above_prompt=float((smooth > prompt_score).mean()),
        )
        for who, phrase, label, lx, ly in MARKS:
            if who != name:
                continue
            k = mark_step(g, phrase)
            xs = k - cs
            ys = float(smooth[x == xs].iloc[0])
            numbers[name][f"mark '{phrase}'"] = dict(token=xs, smooth=ys, raw=float(cot.score[x == xs].iloc[0]))
            ax.plot([xs], [ys], "o", color=T.INK, ms=T.MS_SMALL, zorder=5)
            ax.annotate(
                label,
                (xs, ys),
                xytext=(lx, ly),
                textcoords="data",
                ha="left",
                va="bottom",
                size=T.FS_NOTE,
                color=T.INK,
                zorder=6,
                arrowprops=dict(arrowstyle="-", lw=0.4, color=T.CONTEXT_DARK, shrinkA=1, shrinkB=2),
            )
        T.panel_title(ax, *titles[name])
        ax.set_ylabel("Stakes score")
    # the low reasoning ends before the high one, so its panel has room for the reference name
    axes[1].annotate(
        "Final prompt token",
        (1, numbers["low"]["prompt_score"]),
        xycoords=("axes fraction", "data"),
        xytext=(0, 2),
        textcoords="offset points",
        ha="right",
        va="bottom",
        size=T.FS_NOTE,
        color=T.INK_3,
    )
    axes[1].set_xlabel("Reasoning token")
    axes[1].set_xlim(0, max(v["cot_tokens"] for v in numbers.values()))
    axes[1].set_ylim(0.5, 1.0)
    stem = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else OUT
    pdf, png = T.save(fig, stem, expect_width=T.COL)
    print(json.dumps(numbers, indent=1))
    print(pdf, png)


if __name__ == "__main__":
    main()
