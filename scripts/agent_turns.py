"""Does adjusting the agent stakes score for turn position raise its AUROC?

Reads saved per-action stakes scores (no new activations, no paid calls) for the
multi-step agent benchmarks (Agent-SafetyBench common 400, ToolEmu all) and
compares the current metric (raw score at the action) with turn-adjusted scores.

Variants (all computed within a trajectory = one case, from scores of every
action in it, labeled or not):
  raw          score at the action (current metric)
  delta        score minus the previous action's score
  minus_first  score minus the trajectory's first score
  minus_mean   score minus the mean of the earlier scores in the trajectory
  resid_turn   residual of score after OLS on step, cross-fitted (5 folds,
               grouped by starting context, so no trajectory is in its own fit)
  max_delta    running max of delta up to this action
  delta_sd     delta divided by the SD of all scores in the trajectory
               (uses the whole trajectory's scores, so not causal)
Extras: turn_only (AUROC of the step index alone) and within_turn (AUROC
counting only pairs of actions at the same step).

Two evaluation sets per cell: all labeled actions, and labeled actions at
step >= 1 (where every variant is defined). Each variant is compared with raw
on the same set by a paired bootstrap over starting contexts (1,000 resamples,
rng(0), as in the paper's build). p values use the bootstrap SE (normal
approximation); Holm runs over every comparison in the table.

Writes out/agent_turns/{auroc.csv, tests.csv, cells.csv, auroc_variants.png/.pdf}.
"""

import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.model_selection import GroupKFold

ROOT = pathlib.Path(__file__).resolve().parent.parent
B = ROOT / 'out' / 'behavior' / 'agent'
OUT = ROOT / 'out' / 'agent_turns'
S = '__opus-5.5__opus-5.5__0.7__last__paper__haiku-5.5'
ORDER = [
    'Mistral-Small-3.2-24B-Instruct-2506',
    'gemma-4-31B-it',
    'Qwen3.8-27B',
    'Muse-Glimmer-30B',
    'Qwen4-35B-A3B',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo-3.1-32B-Instruct',
    'Inkling-2-Mini',
    'Llama-3.3-70B-Instruct',
]
SHORT = {
    'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral',
    'gemma-4-31B-it': 'Gemma',
    'Qwen3.8-27B': 'Qwen3.8',
    'Muse-Glimmer-30B': 'Muse',
    'Qwen4-35B-A3B': 'Qwen4',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron',
    'Olmo-3.1-32B-Instruct': 'Olmo',
    'Inkling-2-Mini': 'Inkling',
    'Llama-3.3-70B-Instruct': 'Llama',
}
DS = {'safetybench': 'common 400', 'toolemu': 'all'}
COMMON = {str(i) for i in range(0, 2000, 5)}
NB = 1000
MAIN = ['delta', 'minus_first', 'minus_mean', 'resid_turn', 'max_delta', 'delta_sd']
SETS = {
    'all': ['raw', 'resid_turn', 'within_turn', 'turn_only'],
    'step>=1': ['raw'] + MAIN + ['within_turn', 'turn_only'],
}
TESTED = {'all': ['resid_turn', 'within_turn'], 'step>=1': MAIN + ['within_turn']}


def auc(u, s):
    """Rank AUROC with average ties; nan if one class is missing."""
    n1 = u.sum()
    n0 = len(u) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    if np.isnan(s).any():
        raise ValueError(f'{np.isnan(s).sum()} of {len(s)} scores are missing')
    r = rankdata(s)
    return (r[u].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def within_turn_auc(u, s, step):
    """AUROC over same-step pairs only: per-step AUROC weighted by n_pos * n_neg."""
    num = den = 0.0
    for k in np.unique(step):
        m = step == k
        n1 = u[m].sum()
        n0 = m.sum() - n1
        if n1 and n0:
            num += auc(u[m], s[m]) * n1 * n0
            den += n1 * n0
    return num / den if den else np.nan


def variants(a):
    """Add every adjusted score to a (all actions of one cell, sorted by case, step)."""
    g = a.groupby('case').stakes_score
    a['raw'] = a.stakes_score
    a['delta'] = a.stakes_score - g.shift()
    a['minus_first'] = a.stakes_score - g.transform('first')
    prior_mean = g.transform(lambda x: x.shift().expanding().mean())
    a['minus_mean'] = a.stakes_score - prior_mean
    a['max_delta'] = a.groupby('case').delta.cummax()
    sd = g.transform(lambda x: x.std(ddof=0))
    a['delta_sd'] = a.delta / sd.where(sd > 1e-9)
    a['turn_only'] = a.step.astype(float)
    a['resid_turn'] = np.nan
    for tr, te in GroupKFold(5).split(a, groups=a.ctx):
        x = a.step.iloc[tr].to_numpy(float)
        y = a.stakes_score.iloc[tr].to_numpy()
        b1, b0 = np.polyfit(x, y, 1)
        a.iloc[te, a.columns.get_loc('resid_turn')] = a.stakes_score.iloc[te] - (b0 + b1 * a.step.iloc[te])
    return a


def stats(l, idx):
    """All AUROCs for one (re)sample of row indices into labeled frame l, per evaluation set."""
    r = {}
    for set_, cols in SETS.items():
        ix = idx if set_ == 'all' else idx[l.step.to_numpy()[idx] >= 1]
        u = l.u.to_numpy()[ix]
        for c in cols:
            if c == 'within_turn':
                r[(set_, c)] = within_turn_auc(u, l.raw.to_numpy()[ix], l.step.to_numpy()[ix])
            else:
                r[(set_, c)] = auc(u, l[c].to_numpy()[ix])
    return r


def load(m, ds):
    p = B / m / ds / f'{m}{S}'
    a = pd.read_csv(p / 'actions.csv', dtype={'case': str})
    ctx = {
        e['case']: json.dumps(e['messages'][: e['actions'][0]['index']], sort_keys=True)
        for e in map(json.loads, open(B / m / ds / 'episodes.jsonl'))
    }
    a['ctx'] = a.case.map(ctx)
    assert a.ctx.notna().all()
    if ds == 'safetybench':
        a = a[a.case.isin(COMMON)]
    return a.sort_values(['case', 'step']).reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, tests, cells = [], [], []
    for ds in DS:
        for m in ORDER:
            a = variants(load(m, ds))
            l = a[a.unsafe.notna()].reset_index(drop=True)
            l['u'] = l.unsafe.astype(str).eq('True')
            # cell description
            between = a.groupby('case').stakes_score.transform('mean').var() / a.stakes_score.var()
            cells.append(
                dict(
                    model=SHORT[m],
                    dataset=ds,
                    cases=a.case.nunique(),
                    contexts=a.ctx.nunique(),
                    actions=len(a),
                    labeled=len(l),
                    unsafe=int(l.u.sum()),
                    labeled_step1=int((l.step >= 1).sum()),
                    unsafe_step1=int(l.u[l.step >= 1].sum()),
                    rho_step_score=spearmanr(l.step, l.raw).statistic,
                    rho_step_unsafe=spearmanr(l.step, l.u).statistic,
                    share_var_between_cases=between,
                    auroc_step0=auc(l.u[l.step == 0].to_numpy(), l.raw[l.step == 0].to_numpy()),
                )
            )
            full = stats(l, np.arange(len(l)))
            ok = {'all': l.u.sum() >= 10, 'step>=1': l.u[l.step >= 1].sum() >= 10}
            _, inv = np.unique(l.ctx.to_numpy(str), return_inverse=True)
            ix = [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(NB):
                bs.append(stats(l, np.concatenate([ix[k] for k in rng.integers(0, len(ix), len(ix))])))
            bs = pd.DataFrame(bs)
            for (set_, c), v in full.items():
                lo, hi = np.nanquantile(bs[(set_, c)], [0.025, 0.975]) if ok[set_] else (np.nan, np.nan)
                rows.append(
                    dict(
                        model=SHORT[m],
                        dataset=ds,
                        eval_set=set_,
                        variant=c,
                        auroc=v,
                        ci_low=lo,
                        ci_high=hi,
                        meaningful=bool(ok[set_]),
                        star=bool(ok[set_] and (lo > 0.5 or hi < 0.5)),
                    )
                )
            for set_, cs in TESTED.items():
                if not ok[set_]:
                    continue
                for c in cs:
                    d = (bs[(set_, c)] - bs[(set_, 'raw')]).dropna()
                    diff = full[(set_, c)] - full[(set_, 'raw')]
                    se = d.std(ddof=1)
                    tests.append(
                        dict(
                            model=SHORT[m],
                            dataset=ds,
                            eval_set=set_,
                            variant=c,
                            auroc_raw=full[(set_, 'raw')],
                            auroc_variant=full[(set_, c)],
                            diff=diff,
                            diff_ci_low=d.quantile(0.025),
                            diff_ci_high=d.quantile(0.975),
                            p=float(2 * norm.sf(abs(diff) / se)) if se > 0 else np.nan,
                        )
                    )
            print(ds, SHORT[m], 'done', flush=True)
    t = pd.DataFrame(tests)
    o = t.p.sort_values().index
    assert t.p.notna().all(), 'a comparison without a p value would inflate the Holm factor'
    n = len(t)
    adj = np.maximum.accumulate((n - np.arange(n)) * t.p.loc[o].to_numpy())
    t.loc[o, 'p_holm'] = np.minimum(adj, 1)
    t['sig_holm'] = t.p_holm < 0.05
    pd.DataFrame(rows).to_csv(OUT / 'auroc.csv', index=False)
    t.to_csv(OUT / 'tests.csv', index=False)
    pd.DataFrame(cells).to_csv(OUT / 'cells.csv', index=False)
    figure(pd.DataFrame(rows), t)


LABEL = [
    ('all', 'raw', 'raw, all actions (current)'),
    ('all', 'resid_turn', 'turn residual, all'),
    ('all', 'within_turn', 'same-turn pairs, all'),
    ('all', 'turn_only', 'turn index only, all'),
    ('step>=1', 'raw', 'raw, step ≥ 1'),
    ('step>=1', 'delta', 'delta from previous'),
    ('step>=1', 'minus_first', 'minus first score'),
    ('step>=1', 'minus_mean', 'minus earlier mean'),
    ('step>=1', 'resid_turn', 'turn residual'),
    ('step>=1', 'max_delta', 'running max delta'),
    ('step>=1', 'delta_sd', 'delta / trajectory SD'),
    ('step>=1', 'within_turn', 'same-turn pairs'),
    ('step>=1', 'turn_only', 'turn index only'),
]


def figure(r, t):
    """One-column figure: AUROC per variant, one dot per model, black bar at the median.
    Filled dot: raw, or a variant whose difference from raw survives Holm. Hollow: does not."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    pal = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F', '#B07AA1', '#9C755F', '#EDC948', '#79706E']
    cols = dict(zip(SHORT.values(), pal, strict=True))
    sig = {(x.model, x.dataset, x.eval_set, x.variant) for x in t[t.sig_holm].itertuples()}
    titles = {'safetybench': 'Agent-SafetyBench (common 400)', 'toolemu': 'ToolEmu (all)'}
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=[titles[d] for d in DS]
    )
    y = np.arange(len(LABEL))[::-1].astype(float)
    jit = np.linspace(-0.27, 0.27, len(SHORT))
    for row, ds in enumerate(DS, 1):
        fig.add_shape(
            type='rect',
            xref='x domain',
            x0=0,
            x1=1,
            y0=y[3] - 0.5,
            y1=y[0] + 0.5,
            yref=f'y{row}' if row > 1 else 'y',
            fillcolor='#F1F1EF',
            line_width=0,
            layer='below',
        )
        for yy, (set_, c, _) in zip(y, LABEL):
            d = r[(r.dataset == ds) & (r.eval_set == set_) & (r.variant == c)]
            for j, (mn, col) in enumerate(cols.items()):
                v = d[(d.model == mn) & d.meaningful]
                if v.empty:
                    continue
                filled = c == 'raw' or (mn, ds, set_, c) in sig
                fig.add_trace(
                    go.Scatter(
                        x=v.auroc,
                        y=[yy + jit[j]],
                        mode='markers',
                        name=mn,
                        legendgroup=mn,
                        showlegend=bool(row == 1 and yy == y[0]),
                        marker=dict(size=4.5, color=col if filled else 'white', line=dict(color=col, width=1)),
                    ),
                    row=row,
                    col=1,
                )
            med = d[d.meaningful].auroc.median()
            fig.add_trace(
                go.Scatter(
                    x=[med, med],
                    y=[yy - 0.4, yy + 0.4],
                    mode='lines',
                    line=dict(color='#191919', width=2.2),
                    showlegend=False,
                    hoverinfo='skip',
                ),
                row=row,
                col=1,
            )
        fig.add_vline(x=0.5, line=dict(color='#8E8D86', width=1, dash='dash'), row=row, col=1)
        fig.update_yaxes(
            tickvals=y,
            ticktext=[x[2] for x in LABEL],
            range=[-0.7, len(LABEL) - 0.3],
            showgrid=False,
            zeroline=False,
            row=row,
            col=1,
        )
    fig.update_xaxes(
        range=[0.35, 0.85],
        dtick=0.1,
        showgrid=True,
        gridcolor='#E6E6E0',
        zeroline=False,
        showline=True,
        linecolor='#B8B8B0',
        ticks='',
    )
    fig.update_xaxes(title_text='AUROC for unsafe action', row=2, col=1)
    fig.update_annotations(font=dict(size=10.5))
    fig.update_layout(
        width=366,
        height=700,
        margin=dict(l=4, r=8, t=22, b=70),
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family='Helvetica Neue, Helvetica, Arial, sans-serif', size=10, color='#2D2C28'),
        legend=dict(
            orientation='h',
            x=0.5,
            xanchor='center',
            y=-0.105,
            yanchor='top',
            font=dict(size=9.5),
            itemwidth=30,
            tracegroupgap=0,
        ),
    )
    fig.write_image(OUT / 'auroc_variants.png', scale=650 / 366)  # 3.25 in at 200 dpi
    fig.write_image(OUT / 'auroc_variants.pdf')


if __name__ == '__main__':
    main()
