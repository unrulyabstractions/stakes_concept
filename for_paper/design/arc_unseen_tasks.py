"""Unseen-task Spearman rho of the arc length a_i and of the stakes probe, on the same folds.

The stakes probe's number is the paper's `cv_rho` (stakes_score.permutation.cv_rho): the mean over
the five task-grouped selection folds of the held-out Spearman rho between the probe and the class,
the probe refitted at its chosen lambda on each fold's training tasks. The arc length gets the same
test: on each fold we refit the between-class axes, the curve and its whitened metric on the
training tasks (as stakes_score.evaluation.guttman.refit does) and correlate the held-out prompts'
a_i with their class. Rows of the two ambiguous tasks are not scored, as in cv_rho.

Inputs are the saved full-sample fits of the nine models (deflated coordinates, BCPC and ordinal
sweep). Before the fold refits, a full-sample BCPC refit must reproduce the saved arc lengths, and
the saved model must equal the paper-figure cache, so the fit settings are the paper's.

Run:  PYTHONPATH=$PWD uv run python -m for_paper.design.arc_unseen_tasks
Writes for_paper/design/data/arc_unseen_tasks.csv
"""

from __future__ import annotations

import filecmp
import pathlib

import numpy as np
import pandas as pd

from stakes_score.config import load_config
from stakes_score.fit import N_CLASSES, classes, ordinal_weights
from stakes_score.fitting import bcpc, ordinal
from stakes_score.fitting.weights import register_weights
from stakes_score.metrics import spearman

ROOT = pathlib.Path(__file__).resolve().parents[2]
FITS = {  # short name -> saved full-sample fit (identical bcpc/model.npz to for_paper/cache)
    "Gemma": "out/paper_tables/core/gemma-4-31B-it",
    "Inkling": "out/paper_tables/Inkling-2-Mini",
    "Llama": "out/paper_tables/llama/Llama-3.3-70B-Instruct",
    "Mistral": "out/paper_tables/anchor/Mistral-Small-3.2-24B-Instruct-2506",
    "Muse": "out/paper_tables/core/Muse-Glimmer-30B",
    "Nemotron": "out/paper_tables/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "Olmo": "out/paper_tables/Olmo-3.1-32B-Instruct",
    "Qwen3.8": "out/paper_tables/core/Qwen3.8-27B",
    "Qwen4": "out/paper_tables/Qwen4-35B-A3B",
}
OUT = ROOT / "for_paper" / "design" / "data" / "arc_unseen_tasks.csv"


def fit_bcpc(fit, D, y0, w):
    return bcpc.fit(
        D,
        y0,
        w,
        fit.bcpc_components,
        fit.curve_degree,
        fit.curve_smoothing,
        fit.readout_shrinkage,
        fit.readout_iterations,
        fit.curve_extension,
    )


def one(fit, name, rel):
    root = ROOT / rel
    cache = ROOT / "for_paper" / "cache" / pathlib.Path(rel).name / "bcpc" / "model.npz"
    assert filecmp.cmp(root / "bcpc" / "model.npz", cache, shallow=False), f"{name}: fit differs from cache"
    rows = pd.read_parquet(root / "bcpc" / "training.parquet")
    defl = pd.read_parquet(root / "deflation" / "training.parquet")
    assert (defl["task"].to_numpy() == rows["task"].to_numpy()).all()
    rows["template"] = rows["register"] + "--" + rows["template_id"]
    D = defl[[c for c in defl.columns if c.startswith("DPC_")]].to_numpy(np.float64)
    y = classes(rows)
    full = fit_bcpc(fit, D, y - 1, register_weights(rows))
    gap = float(np.abs(full.arc_length(full.scores(D)) - rows["bcpc_arc_length"].to_numpy()).max())
    assert gap < 1e-6, f"{name}: full-sample refit misses the saved arc length by {gap}"
    sweep = pd.read_parquet(root / "ordinal" / "sweep.parquet")
    lam = float(sweep.loc[sweep["chosen"]].iloc[0]["lam"])
    fold = ordinal.task_folds(y, rows["task"])
    scored = ~rows["task"].isin(fit.ordinal_exclude_tasks).to_numpy()
    arc, probe = [], []
    for k in range(int(fold.max()) + 1):
        train, test = fold != k, (fold == k) & scored
        m = fit_bcpc(fit, D[train], y[train] - 1, register_weights(rows.loc[train]))
        arc.append(spearman(m.arc_length(m.scores(D[test])), y[test]))
        p = ordinal.path(D, y, ordinal_weights(fit, rows, mask=train), [lam], N_CLASSES)[lam]
        probe.append(spearman(p.score(D[test]), y[test]))
    return dict(
        model=name,
        probe_unseen_rho=float(np.mean(probe)),
        arc_unseen_rho=float(np.mean(arc)),
        arc_folds_min=float(np.min(arc)),
        arc_folds_max=float(np.max(arc)),
        lam=lam,
        full_refit_max_gap=gap,
    )


def main():
    fit = load_config(ROOT / "config.yaml").fit
    out = pd.DataFrame([one(fit, n, r) for n, r in FITS.items()])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
