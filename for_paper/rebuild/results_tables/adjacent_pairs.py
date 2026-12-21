"""Held-out scores of task pairs one stakes level apart, by whether the number of people affected points
with or against stakes; and what held-out scores follow within a stakes level."""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from stakes_score.fit import N_CLASSES, classes, ordinal_weights
from stakes_score.fitting import ordinal
from stakes_score.methods.confounds import confound_table

M = Path(str(RB_REPO))
B = M / 'out/ablations/confound_balance'
fits = pd.read_csv(B / 'fits.csv')
out = []
for p in sorted((M / 'out/ablations/permutation').glob('*/prep.pkl')):
    P = pickle.loads(p.read_bytes())
    rows, D, fit = P['rows'], P['Z'], P['fit']
    y = classes(rows)
    lam = float(fits[(fits.model == P['model']) & (fits.kind == 'full')].lam.iloc[0])
    fold = ordinal.task_folds(y, rows['task'])
    s = np.empty(len(y))
    for k in range(int(fold.max()) + 1):
        pr = ordinal.path(D, y, ordinal_weights(fit, rows, mask=fold != k), [lam], N_CLASSES)[lam]
        e = pr.score(D)
        lo, hi = np.quantile(e[fold != k], (0.05, 0.95))
        s[fold == k] = ((e - lo) / (hi - lo))[fold == k]
    t = pd.DataFrame(dict(task=rows.task, y=y, s=s)).groupby('task').mean()
    t = t[~t.index.isin(fit.ordinal_exclude_tasks)]
    C = confound_table(t.index)
    r = dict(model=P['model'])
    ppl, yy, ss = C.people_affected.to_numpy(), t.y.to_numpy(), t.s.to_numpy()
    gap, dp, win = yy[:, None] - yy[None], ppl[:, None] - ppl[None], ss[:, None] > ss[None]
    for n, g in (('one_level', gap == 1), ('two_levels', gap == 2)):
        r[n + '_against'], r[n + '_with'] = win[g & (dp < 0)].mean(), win[g & (dp > 0)].mean()
        r[n + '_n_against'] = int((g & (dp < 0)).sum())
    R = lambda v: pd.Series(rankdata(v)).groupby(yy).transform(lambda x: x - x.mean()).to_numpy()
    for c in ('people_affected', 'actors_involved'):
        r['within_' + c] = np.corrcoef(R(ss), R(C[c].to_numpy()))[0, 1]
    out.append(r)
d = pd.DataFrame(out)
d.to_csv(B / 'adjacent_pairs.csv', index=False)
print(d.round(2).T.to_string())
