"""Shared data loaders for all 11 empirical paper figures (reading from `for_paper/cache/`)."""

from __future__ import annotations
import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[4]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))

import pathlib
import sys

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(str(RB_REPO))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stakes_score.fit import TRAINING_KEYS, training_scale
from stakes_score.fitting.bcpc import Bcpc
from stakes_score.fitting.weights import register_weights
from stakes_score.metrics import SCORE

from ..style import CACHE_DIR, CORE_MODELS_LIST, STAKES_LEVELS


def core_model_dirs(cache_dir: pathlib.Path = CACHE_DIR) -> list[tuple[str, pathlib.Path]]:
    """Return [(display_label, model_cache_dir), ...] for the nine paper models."""
    out = []
    for label, slug in CORE_MODELS_LIST:
        d = cache_dir / slug
        if not (d / "ordinal" / "training.parquet").exists():
            raise FileNotFoundError(f"no probe fit of {label} in {d}")
        out.append((label, d))
    return out


def load_scores(model_dir: pathlib.Path, corpus: str) -> pd.DataFrame:
    return pd.read_parquet(model_dir / "ordinal" / "inference" / f"{corpus}.parquet")


def load_training_geometry(model_dir: pathlib.Path):
    """Return (training_df, bcpc_model, arc_scale) with normalized arc length and stakes score."""
    model = Bcpc.from_arrays(np.load(model_dir / "bcpc" / "model.npz"))
    rows = pd.read_parquet(model_dir / "bcpc" / "training.parquet")
    probe = pd.read_parquet(model_dir / "ordinal" / "training.parquet")
    if not probe[TRAINING_KEYS].equals(rows[TRAINING_KEYS]):
        raise ValueError(f"{model_dir}: ordinal and BCPC training rows differ.")
    rows["template"] = rows["register"] + "--" + rows["template_id"]
    low, high = training_scale(rows["bcpc_arc_length"].to_numpy())
    rows = rows.assign(
        weight=register_weights(rows),
        normalized=(rows["bcpc_arc_length"] - low) / (high - low),
        **{SCORE: probe[SCORE].to_numpy()},
    )
    return rows, model, (low, high)


def class_centres(rows: pd.DataFrame, model: Bcpc, scale: tuple[float, float]) -> pd.DataFrame:
    low, high = scale
    score = [
        float(np.average(g[SCORE], weights=g["weight"])) for g in (rows[rows["stakes"] == lvl] for lvl in STAKES_LEVELS)
    ]
    return pd.DataFrame(
        {"normalized": (model.arc_length(model.centroids) - low) / (high - low), SCORE: score},
        index=pd.Index(STAKES_LEVELS, name="level"),
    )


def weighted_quantile(values: np.ndarray, weights: np.ndarray, qs: list[float]) -> np.ndarray:
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cum = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
    return np.interp(qs, cum, values)


def box_stats(values: np.ndarray, weights: np.ndarray, whisker_iqr: float = 1.5) -> dict[str, float]:
    q1, med, q3 = weighted_quantile(values, weights, [0.25, 0.5, 0.75])
    reach = whisker_iqr * (q3 - q1)
    inside = (values >= q1 - reach) & (values <= q3 + reach)
    return dict(
        q1=float(q1),
        median=float(med),
        q3=float(q3),
        lower=float(values[inside].min()),
        upper=float(values[inside].max()),
    )
