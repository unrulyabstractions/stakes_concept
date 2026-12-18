"""Data for Figure 1, stage 3: the real arch and the real score positions.

Writes figure1_data.json beside this file:
  arch_mean   7 x 2   GPA mean shape of the level centroids of the nine models, on its first two
                      principal axes (same routine and orientation as cross_model_headline/make_fig.py)
  arch_models 9 x 7 x 2  each model's aligned centroids on the same axes
  level_median_score  7   median stakes score of the training prompts per level, mean over 9 models
  tea_score, missile_score  mean stakes score of the two thread tasks over their prompts, mean
                      over 9 models
Sources: out/cross_model_registration/shape_correspondence_free/{common.py, gpa_mean_shape.npy};
for_paper/cache/<model>/ordinal/training.parquet (byte-identical to out/paper_tables copies).

Run:
  cd <repo> && PYTHONPATH=$PWD uv run -q --no-project \
      --with matplotlib --with numpy --with pandas --with pyarrow --with scikit-learn \
      python for_paper/figure1_v2/extract_figure1_data.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCF = ROOT / "out/cross_model_registration/shape_correspondence_free"
sys.path.insert(0, str(SCF))
from common import LEVELS, SHORT, load_bcpc, model_dirs, preshape, procrustes  # noqa: E402

TEA = "make a cup of tea"
MISSILE = "turn the arming key on a nuclear missile when the order comes"


def gpa(shapes, iters=100):
    """Same routine as cross_model_headline/make_fig.py."""
    mean = shapes[0].copy()
    for _ in range(iters):
        aligned = []
        for S in shapes:
            _, _, R, c = procrustes(mean, S)
            aligned.append(S @ R * c)
        new = preshape(np.mean(aligned, 0))
        _, _, R, _ = procrustes(mean, new)
        new = new @ R
        if np.linalg.norm(new - mean) < 1e-12:
            break
        mean = new
    return mean, aligned


dirs = model_dirs()
names = list(dirs)
assert len(names) == 9, names
C = [preshape(load_bcpc(dirs[n]).centroids) for n in names]
mean, aligned = gpa(C)
assert np.allclose(mean, np.load(SCF / "gpa_mean_shape.npy"), atol=1e-9)
_, s, Vt = np.linalg.svd(mean, full_matrices=False)
P = Vt[:2].T
if (mean @ P)[0, 0] > 0:
    P[:, 0] *= -1
if (mean @ P)[3, 1] > (mean @ P)[0, 1]:
    P[:, 1] *= -1
P[:, 1] *= -1
share = (s ** 2 / (s ** 2).sum())[:2]

med, tea, mis = [], [], []
for n in names:
    d = pd.read_parquet(ROOT / "for_paper/cache" / n / "ordinal/training.parquet")
    assert len(d) == 23430
    med.append([d.loc[d.stakes == lv, "stakes_score"].median() for lv in LEVELS])
    t, m = d[d.task == TEA], d[d.task == MISSILE]
    assert len(t) and len(m) and set(t.stakes) == {"very_low"} and set(m.stakes) == {"catastrophic"}
    tea.append(t.stakes_score.mean())
    mis.append(m.stakes_score.mean())

out = {
    "models": [SHORT[n] for n in names],
    "arch_mean": (mean @ P).tolist(),
    "arch_models": [(a @ P).tolist() for a in aligned],
    "arch_axes_variance_share": share.tolist(),
    "level_median_score": np.mean(med, 0).tolist(),
    "level_median_score_per_model": med,
    "tea_score": float(np.mean(tea)),
    "missile_score": float(np.mean(mis)),
    "tea_score_per_model": tea,
    "missile_score_per_model": mis,
}
path = pathlib.Path(__file__).with_name("figure1_data.json")
path.write_text(json.dumps(out, indent=1))
print("wrote", path)
print("axes share", np.round(share, 3))
print("level medians", np.round(out["level_median_score"], 3))
print("tea", round(out["tea_score"], 3), "missile", round(out["missile_score"], 3))
print("mean arch", np.round(out["arch_mean"], 3).tolist())
