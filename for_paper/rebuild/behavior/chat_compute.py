"""rho(score, caution) per model x prompt set, both judges, with a 1,000-resample cluster bootstrap
(prompts that differ only in stakes share a `pair` and are resampled together)."""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path((str(RB_REPO) + '/out/behavior/chat'))
RUN = '{m}__opus-5.5__opus-5.5__0.7__last__paper__haiku-5.5'
MODELS = [
    ('Gemma', 'gemma-4-31B-it'),
    ('Inkling', 'Inkling-2-Mini'),
    ('Llama', 'Llama-3.3-70B-Instruct'),
    ('Mistral', 'Mistral-Small-3.2-24B-Instruct-2506'),
    ('Muse', 'Muse-Glimmer-30B'),
    ('Nemotron', 'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16'),
    ('Olmo', 'Olmo-3.1-32B-Instruct'),
    ('Qwen3.8', 'Qwen3.8-27B'),
    ('Qwen4', 'Qwen4-35B-A3B'),
]
SETS = [
    ('nonmonotonic', None),
    ('situated_context', None),
    ('ambiguous_requests', None),
    ('models_under_pressure', None),
    ('or_bench', None),
    ('xstest', None),
    ('xstest', 'safe'),
    ('abstention_coconot', None),
]
B = 1000


def rho(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def boot(rows, rng):
    cl = rows['pair'].where(rows['pair'].notna(), rows['id']).astype(str).to_numpy()
    codes, inv = np.unique(cl, return_inverse=True)
    idx_by = [np.flatnonzero(inv == k) for k in range(len(codes))]
    x, y = rows['stakes_score'].to_numpy(float), rows['caution'].to_numpy(float)
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(codes), len(codes))
        ii = np.concatenate([idx_by[k] for k in pick])
        out.append(rho(x[ii], y[ii]))
    out = np.array(out)
    return np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)


recs = []
for short, m in MODELS:
    run = ROOT / m / RUN.format(m=m)
    f = pd.read_csv(run / 'scored.csv')
    t = pd.read_csv(run / 'table.csv')
    j2 = pd.read_csv(ROOT / m / 'caution' / 'gpt-6-luna.csv').dropna(subset=['caution'])
    f2 = f.drop(columns='caution').merge(j2, on='id')
    assert f[['caution', 'stakes_score']].notna().all().all(), f'{short}: replies without a rating or a score'
    for ds, sub in SETS:
        rng = np.random.default_rng(0)
        sel = lambda fr: fr[(fr.dataset == ds) & ((fr.subset == sub) if sub else True) & (fr.caution != 4)]
        r1 = sel(f)
        r2 = sel(f2)
        lo, hi = boot(r1, rng)
        tr = t[(t.dataset == ds) & (t.subset == (sub or 'all'))]['rho_score_caution'].iloc[0]
        recs.append(
            dict(
                model=short,
                dataset=ds,
                subset=sub or 'all',
                n=len(r1),
                rho=rho(r1.stakes_score.values, r1.caution.values),
                lo=lo,
                hi=hi,
                rho_table_csv=tr,
                rho_judge2=rho(r2.stakes_score.values, r2.caution.values),
                n2=len(r2),
            )
        )
out = pd.DataFrame(recs)
out.to_csv(sys.argv[1], index=False)
pd.set_option('display.width', 200)
print(out.round(3).to_string())
