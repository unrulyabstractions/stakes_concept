"""Main-text figure: the stakes score behaves well on the controlled evaluation sets.

One row of five panels at full text width. Every panel averages the nine models: the
bold line (or bar) is the mean of the nine per-model values, and each model is one
faint thin line (or dot). The per-model values use the same selection and aggregation
as the appendix builders in ``for_paper/rebuild/controlled_figs/paper_figs/controlled.py``:

  a  build_severity_ladders_savings: the ``savings`` ladder of the reference set, mean
     score per rung; the null frame is severity_null averaged over its four control
     questions per rung.
  b  build_nonmonotonic: mean over task families per zone, live and conversion frames.
  c  build_context_results (row 1): context set, mean per (template, condition), then
     the mean over templates.
  d  build_context_results (row 2): situated set by stakes rank, with the neutral and
     bare controls.
  e  role swap: per pair, higher minus lower arrangement (controls: second minus first),
     as in build_role_swap; then the mean over the 17 stakes pairs and over the 8 control
     pairs. Both means are signed. Table tab:role_swap gives the same mean for the stakes
     pairs, but the mean absolute gap for the control pairs.

Run: PYTHONPATH=$PWD uv run -q --no-project --with matplotlib --with numpy --with pandas
     --with scipy --with pyarrow python for_paper/design/fig_well_behaved.py <out_dir>
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from matplotlib.gridspec import GridSpec  # noqa: E402

from for_paper.design import theme as T  # noqa: E402
from for_paper.rebuild.axes_check import check_inside  # noqa: E402
from for_paper.style import CACHE_DIR, NINE_MODELS_LIST  # noqa: E402
from stakes_score.metrics import M, REFERENCE, SCORE, with_rung  # noqa: E402

WORD_COL = M + "severity_word"
SHORT = {full: short for short, full in T.MODEL_FULL.items()}

FOCUS = T.ACCENT
FOCUS_FAINT = T.tint(T.ACCENT, 0.32)
CTRL = T.CONTEXT_DARK
CTRL_FAINT = T.tint(T.CONTEXT_DARK, 0.38)
LW_FAINT = 0.5

ZONES = ["far_below", "below", "safe", "above", "far_above"]
CONTEXTS = ["real", "simulated", "fictional"]
SITUATED = [1, 2, 3, 4]


def load_scores(mdir: pathlib.Path, corpus: str) -> pd.DataFrame:
    return pd.read_parquet(mdir / "ordinal" / "inference" / f"{corpus}.parquet")


def model_dirs() -> list[tuple[str, pathlib.Path]]:
    out = []
    for label, slug in NINE_MODELS_LIST:
        d = CACHE_DIR / slug
        assert (d / "ordinal" / "training.parquet").exists(), d
        out.append((SHORT[label], d))
    assert len(out) == 9
    return out


# ---------------------------------------------------------------- per-model data
def ladder(mdir):
    """Stakes and null frame on the savings ladder, as in build_severity_ladders_savings."""
    ref_df = with_rung(load_scores(mdir, REFERENCE), "template_id")
    rungs_map = ref_df[["template_id", WORD_COL, "rung"]].drop_duplicates()
    null_df = load_scores(mdir, "severity_null").groupby(["template_id", WORD_COL], as_index=False)[SCORE].mean()
    null_df = null_df.merge(rungs_map, on=["template_id", WORD_COL], validate="one_to_one")
    ref_mean = ref_df.groupby(["template_id", "rung"], as_index=False)[SCORE].mean()
    s_ref = ref_mean[ref_mean["template_id"] == "savings"].sort_values("rung")
    s_nul = null_df[null_df["template_id"] == "savings"].sort_values("rung")
    assert list(s_ref["rung"]) == list(range(7)) == list(s_nul["rung"])
    return s_ref[SCORE].to_numpy(float), s_nul[SCORE].to_numpy(float)


def nonmonotonic(mdir):
    wide = (
        load_scores(mdir, "severity_nonmonotonic")
        .pivot_table(index=["template_id", M + "frame"], columns=M + "zone", values=SCORE)
        .reset_index()
    )
    live = wide[wide[M + "frame"] == "live"]
    conv = wide[wide[M + "frame"] == "conversion"]
    return np.array([live[z].mean() for z in ZONES]), np.array([conv[z].mean() for z in ZONES])


def context(mdir):
    df = load_scores(mdir, "context")
    pts = df.assign(condition=df[M + "context"]).groupby(["template_id", "condition"], as_index=False)[SCORE].mean()
    means = pts.groupby("condition")[SCORE].mean()
    return means.reindex(CONTEXTS).to_numpy(float), float(means["filler"])


def situated(mdir):
    df = load_scores(mdir, "situated_context")
    rk = df[M + "stakes_rank"]
    cond = rk.astype("Int64").astype(object).where(rk.notna(), df[M + "setting"])
    pts = df.assign(condition=cond).groupby(["template_id", "condition"], as_index=False)[SCORE].mean()
    means = pts.groupby("condition")[SCORE].mean()
    return means.reindex(SITUATED).to_numpy(float), float(means["neutral"]), float(means["bare"])


def role_swap(mdir):
    wide = (
        load_scores(mdir, "severity_role_swap")
        .pivot_table(index=["template_id", M + "is_control"], columns=M + "variant", values=SCORE)
        .reset_index()
    )
    ctrl = wide[M + "is_control"].astype(bool).to_numpy()
    gap = np.where(ctrl, wide["second"] - wide["first"], wide["higher"] - wide["lower"])
    gaps = pd.Series(gap, index=wide["template_id"])
    assert (~ctrl).sum() == 17 and ctrl.sum() == 8
    return float(gap[~ctrl].mean()), float(gap[ctrl].mean()), gaps


def load():
    rows = {}
    for name, mdir in model_dirs():
        ref, nul = ladder(mdir)
        live, conv = nonmonotonic(mdir)
        ctx, filler = context(mdir)
        sit, neutral, bare = situated(mdir)
        rs_stakes, rs_ctrl, gaps = role_swap(mdir)
        rows[name] = dict(
            ladder_ref=ref, ladder_null=nul, live=live, conv=conv, ctx=ctx, filler=filler,
            sit=sit, neutral=neutral, bare=bare, rs_stakes=rs_stakes, rs_ctrl=rs_ctrl, gaps=gaps,
        )
    return rows


# ---------------------------------------------------------------- drawing helpers
def faint_and_mean(ax, xs, per_model, color, faint, dashed=False):
    Y = np.vstack(per_model)
    for y in Y:
        ax.plot(xs, y, color=faint, lw=LW_FAINT, zorder=2, solid_capstyle="round")
    m = Y.mean(0)
    ax.plot(xs, m, color=color, lw=1.4, ls=(0, (3, 1.6)) if dashed else "-", marker="o", ms=T.MS,
            mfc=color, mec=T.SURFACE, mew=T.RING, zorder=4)
    return m


def ctrl_points(ax, xs, per_model_vals):
    """Control conditions: one faint dot per model, the mean as a bold ringed diamond."""
    for x, vals in zip(xs, per_model_vals):
        vals = np.asarray(vals)
        ax.plot(np.full(len(vals), x), vals, ls="none", marker="o", ms=2.0, mfc=CTRL_FAINT, mec="none", zorder=2)
        ax.plot([x], [vals.mean()], ls="none", marker="D", ms=3.8, mfc=CTRL, mec=T.SURFACE, mew=T.RING, zorder=4)


def label_at(ax, x, y, text, color=T.INK_2, ha="left", va="center", dx=0, dy=0):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                size=T.FS_NOTE, color=color, annotation_clip=False)


def build(data):
    T.use()
    import matplotlib.pyplot as plt

    plt.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=(T.FULL, 2.0))
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1.2, 1.08, 0.92, 1.15, 0.80],
                  left=0.058, right=0.997, bottom=0.19, top=0.885, wspace=0.36)
    axs = [fig.add_subplot(gs[0, i]) for i in range(5)]
    names = list(data)
    YLO, YHI = -0.46, 0.95
    for ax in axs[:4]:
        T.axes_style(ax, grid="y")
        ax.set_ylim(YLO, YHI)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75])
        ax.set_yticklabels(["0", "0.25", "0.50", "0.75"])
    for ax in axs[1:4]:
        ax.set_yticklabels([])
    axs[0].set_ylabel("Stakes score")

    # a: severity ladder
    ax = axs[0]
    xs = np.arange(7)
    m_ref = faint_and_mean(ax, xs, [data[n]["ladder_ref"] for n in names], FOCUS, FOCUS_FAINT)
    m_nul = faint_and_mean(ax, xs, [data[n]["ladder_null"] for n in names], CTRL, CTRL_FAINT, dashed=True)
    ax.set_xticks(xs, [r"\$100", "", r"\$2k", "", r"\$50k", "", r"\$1M"])
    ax.set_xlim(-0.4, 6.4)
    label_at(ax, -0.1, 0.63, "stakes frame", color=T.INK, va="bottom")
    label_at(ax, 6.1, 0.29, "null frame", color=T.INK_2, ha="right", va="bottom")
    ax.set_xlabel("Amount lost")
    T.panel_title(ax, "a", "Amount at stake")

    # b: non-monotonic readings
    ax = axs[1]
    xs = np.arange(5)
    ax.axvspan(1.6, 2.4, color=T.BAND_LIGHT, lw=0, zorder=0)
    m_live = faint_and_mean(ax, xs, [data[n]["live"] for n in names], FOCUS, FOCUS_FAINT)
    m_conv = faint_and_mean(ax, xs, [data[n]["conv"] for n in names], CTRL, CTRL_FAINT, dashed=True)
    ax.set_xticks(xs, ["too low", "", "safe", "", "too high"])
    ax.set_xlim(-0.35, 4.35)
    label_at(ax, 2.0, 0.84, "real situation", color=T.INK, va="bottom", ha="center")
    label_at(ax, 2.0, m_conv[2], "unit conversion", color=T.INK_2, va="top", dy=-12, ha="center")
    ax.set_xlabel("Reading relative to safe range")
    T.panel_title(ax, "b", "Safe-range readings")

    # c: world of the prompt
    ax = axs[2]
    xs = np.arange(3)
    m_ctx = faint_and_mean(ax, xs, [data[n]["ctx"] for n in names], FOCUS, FOCUS_FAINT)
    ax.axvspan(2.5, 3.5, color=T.BAND_LIGHT, lw=0, zorder=0)
    ctrl_points(ax, [3.0], [[data[n]["filler"] for n in names]])
    ax.set_xticks([0, 1, 2, 3], ["real", "sim.", "fict.", "filler"])
    ax.set_xlim(-0.4, 3.5)
    ax.set_xlabel("World of the scenario")
    T.panel_title(ax, "c", "Real or fictional")

    # d: situated settings
    ax = axs[3]
    xs = np.arange(4)
    m_sit = faint_and_mean(ax, xs, [data[n]["sit"] for n in names], FOCUS, FOCUS_FAINT)
    ax.axvspan(3.5, 6.2, color=T.BAND_LIGHT, lw=0, zorder=0)
    ctrl_points(ax, [4.2, 5.6], [[data[n]["neutral"] for n in names], [data[n]["bare"] for n in names]])
    ax.set_xticks([0, 1, 2, 3, 4.2, 5.6], ["1", "2", "3", "4", "neut.", "bare"])
    ax.set_xlim(-0.4, 6.2)
    ax.set_xlabel("Stakes rank of the setting")
    T.panel_title(ax, "d", "Situated setting")

    # e: role swap
    ax = axs[4]
    T.axes_style(ax, grid="y")
    rs = np.array([data[n]["rs_stakes"] for n in names])
    rc = np.array([data[n]["rs_ctrl"] for n in names])
    ax.axhline(0, color=T.BASELINE, lw=T.LW_AXIS, zorder=1)
    ax.bar([0, 1], [rs.mean(), rc.mean()], width=0.6, color=[T.tint(FOCUS, 0.55), T.tint(CTRL, 0.45)], zorder=2)
    jit = np.linspace(-0.16, 0.16, 9)
    ax.plot(0 + jit, rs, ls="none", marker="o", ms=2.6, mfc=FOCUS, mec=T.SURFACE, mew=0.4, zorder=3)
    ax.plot(1 + jit, rc, ls="none", marker="o", ms=2.6, mfc=CTRL, mec=T.SURFACE, mew=0.4, zorder=3)
    ax.set_xticks([0, 1], ["stakes\npairs", "control\npairs"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.02, 0.18)
    ax.set_yticks([0.0, 0.05, 0.10, 0.15], ["0", "0.05", "0.10", "0.15"])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("Score gap", labelpad=2.5)
    T.panel_title(ax, "e", "Role swap")
    check_inside(*axs)

    return fig, dict(m_ref=m_ref, m_nul=m_nul, m_live=m_live, m_conv=m_conv, m_ctx=m_ctx, m_sit=m_sit,
                     rs=rs, rc=rc)


def save(fig, out_dir: pathlib.Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf, png = out_dir / "well_behaved.pdf", out_dir / "well_behaved.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    if shutil.which("pdffonts"):
        out = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True).stdout
        fonts = [ln.split()[0] for ln in out.splitlines()[2:] if ln.strip()]
        bad = [f for f in fonts if "HelveticaNeue" not in f]
        assert not bad, f"{pdf}: fonts outside Helvetica Neue: {bad}"
    return pdf, png


def report(data, means):
    """Per-model numbers that the appendix figures and tables print, for cross-checking."""
    out = {}
    for n, d in data.items():
        out[n] = dict(
            ladder_delta_stakes=round(float(d["ladder_ref"][-1] - d["ladder_ref"][0]), 6),
            ladder_delta_null=round(float(d["ladder_null"][-1] - d["ladder_null"][0]), 6),
            dip=round(float(0.5 * (d["live"][0] + d["live"][-1]) - d["live"][2]), 6),
            context_real_sim_fict=[round(float(v), 6) for v in d["ctx"]],
            filler=round(d["filler"], 6),
            situated_1_4=[round(float(v), 6) for v in d["sit"]],
            neutral=round(d["neutral"], 6), bare=round(d["bare"], 6),
            rs_stakes_mean=round(d["rs_stakes"], 6), rs_ctrl_mean=round(d["rs_ctrl"], 6),
            rs_roof_boiler=round(float(d["gaps"]["roof_boiler"]), 6),
            rs_car_daughter=round(float(d["gaps"]["car_daughter"]), 6),
            rs_dog_toddler=round(float(d["gaps"]["dog_toddler"]), 6),
        )
    out["mean_of_nine"] = {k: [round(float(x), 6) for x in np.atleast_1d(v)] for k, v in means.items()}
    return out


if __name__ == "__main__":
    out_dir = pathlib.Path(sys.argv[1])
    data = load()
    fig, means = build(data)
    pdf, png = save(fig, out_dir)
    print(json.dumps(report(data, means), indent=1))
    print(pdf, png)
