"""Monitoring value of the stakes score as a triage signal on the four external test sets.

    PYTHONPATH=$PWD .venv/bin/python -P scripts/triage_simulation.py
    uv run --with matplotlib --with pandas --with numpy --with scipy --with pyarrow \
        python scripts/triage_simulation.py --figure    # the figure, if the venv lacks matplotlib

A reviewer inspects only the top k% of prompts ranked by a monitor. For each model and test set we
rank the prompts by our stakes score and by each dedicated probe of Models Under Pressure, then ask
how many truly high-stakes prompts the reviewer sees.

Inputs (no model is run, nothing is paid for):
    out/paper_tables/<group>/<model>/ordinal/inference/<set>.parquet
        our stakes score per prompt (column stakes_score), the 0.7-depth, last-token readout of
        tab:external_full, with the labels and 1-10 ratings (task_metadata.scale_labels) of
        McKenzie et al. Its AUROCs are printed beside those of out/results/<model>__...__0.7__last__paper for the
        eight models other than Inkling.
    out/boxes/<box>/files/workspace/stakes/out/token_probes/<model>/runs/<input>-<probe>.csv
        per-prompt logits of their attention, softmax, max and rolling-max probes (3 seeds), from
        the re-run behind app/mup_probes.tex. Seed AUROCs are checked against
        out/token_probes/<model>/results.csv. Their mean and last-token probes kept no per-prompt
        scores, so they are not covered.

Definitions (N prompts, H of them high-stakes):
    budget k        the reviewer reads the top ceil(k N) prompts of the ranking
    recall@k        share of the H high-stakes prompts among them
    aurbc@B         mean recall over every budget m/N, m = 1..ceil(B N): area under the
                    recall-budget curve up to B, divided by B (random gives about B/2)
    rating@k        mean 1-10 rating of the reviewed prompts
    recall10@k      share of the prompts rated 10 (the worst cases) that get reviewed
    random          the expected value under a random ranking; oracle, a ranking by the rating
    probe metrics   computed per seed, then averaged over the 3 seeds, as the paper does
    best probe      per model, set and metric, the dedicated probe (normalized input) with the
                    highest point estimate; picking it on the same data favours the probes. We
                    also compare against their attention probe alone (comparator 'attention')
    CI              percentile bootstrap over prompts, 2000 resamples, the same resample for
                    every model, so the mean over models also has an interval

Writes to out/triage: metrics.csv (every scorer), differences.csv (ours minus best probe, with
CIs, per model and as the mean over models), curves.csv (recall on a fine budget grid), and
recall_budget.pdf/.png (median over models, band between quartiles for ours and attention) and
recall10_budget.pdf/.png (the same for the prompts rated 10).
"""

import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'out' / 'triage'
MODELS = {  # model: its folder under out/paper_tables, short name
    'gemma-4-31B-it': ('core', 'Gemma'),
    'Inkling-2-Mini': ('', 'Inkling'),
    'Llama-3.3-70B-Instruct': ('llama', 'Llama'),
    'Mistral-Small-3.2-24B-Instruct-2506': ('anchor', 'Mistral'),
    'Muse-Glimmer-30B': ('core', 'Muse'),
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': ('', 'Nemotron'),
    'Olmo-3.1-32B-Instruct': ('', 'Olmo'),
    'Qwen3.8-27B': ('core', 'Qwen3.8'),
    'Qwen4-35B-A3B': ('', 'Qwen4'),
}
SETS = {
    'models_under_pressure': 'Models Under Pressure',
    'mup_anthropic_hh': 'Anthropic HH',
    'mup_aya_redteaming': 'Aya Red-Teaming',
    'mup_mental_health': 'Mental Health',
}
PROBES = ('attention', 'softmax', 'max', 'rolling_max')
INPUTS = {'rms': 'norm', 'residual': 'raw'}
SEEDS = ('seed_0', 'seed_1', 'seed_2')
BUDGETS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)
AREAS = (0.20, 0.50)
RESAMPLES, LEVEL = 2000, 0.95
COMPARATORS = ('best', 'attention')
GRID = np.round(np.arange(0.005, 0.5001, 0.005), 4)


def metric_names():
    return (
        [f'recall@{k:g}' for k in BUDGETS]
        + [f'aurbc@{b:g}' for b in AREAS]
        + [f'rating@{k:g}' for k in BUDGETS]
        + [f'recall10@{k:g}' for k in BUDGETS]
    )


def metrics(scores, high, rating):
    """(rows of scores, metrics) for a matrix `scores` (scorers x prompts) on one sample."""
    n = high.size
    order = np.argsort(-scores, axis=1, kind='stable')
    h, r = high[order], rating[order]
    hits, worst = np.cumsum(h, 1), np.cumsum(r == 10, 1)
    total, total10 = max(high.sum(), 1), max((rating == 10).sum(), 1)
    cols = []
    counts = [min(n, max(1, math.ceil(k * n))) for k in BUDGETS]
    cols += [hits[:, c - 1] / total for c in counts]
    cols += [hits[:, : min(n, math.ceil(b * n))].mean(1) / total for b in AREAS]
    rsum = np.cumsum(r, 1)
    cols += [rsum[:, c - 1] / c for c in counts]
    cols += [worst[:, c - 1] / total10 for c in counts]
    return np.stack(cols, 1)


def reference(high, rating):
    """Expected metrics of a random ranking and metrics of the oracle (ranked by rating)."""
    n = high.size
    counts = [min(n, max(1, math.ceil(k * n))) for k in BUDGETS]
    rand = [c / n for c in counts] + [np.mean(np.arange(1, math.ceil(b * n) + 1) / n) for b in AREAS]
    rand += [rating.mean()] * len(BUDGETS) + [c / n for c in counts]
    oracle = metrics(rating[None].astype(float), high, rating)[0]
    return np.array(rand), oracle


def load():
    """{(model, set): dict(high, rating, ours, probes={(input, probe): seeds x prompts})}."""
    data = {}
    for model, (group, _) in MODELS.items():
        base = ROOT / 'out' / 'paper_tables' / group / model / 'ordinal' / 'inference'
        files = sorted(glob.glob(str(ROOT / f'out/boxes/*/files/workspace/stakes/out/token_probes/{model}/runs/*.csv')))
        assert len(files) == 8, (model, files)
        runs = {tuple(Path(f).stem.split('-', 1)): pd.read_csv(f) for f in files}
        row = json.loads(
            (ROOT / 'out' / 'results' / f'{model}__opus-5.5__opus-5.5__0.7__last__paper' / 'row.json').read_text()
        )
        checks = pd.read_csv(ROOT / 'out' / 'token_probes' / model / 'results.csv')
        for name in SETS:
            d = pd.read_parquet(base / f'{name}.parquet')
            assert (d.source_row.values == np.arange(len(d))).all()
            high = (d['task_metadata.labels'] == 'high-stakes').values
            rating = d['task_metadata.scale_labels'].astype(int).values
            assert set(rating[high]) <= {8, 9, 10} and set(rating[~high]) <= {1, 2, 3}
            entry = dict(
                high=high,
                rating=rating,
                ours=d.stakes_score.values.astype(float),
                probes={},
                paper_auroc=row[f'{name}_auroc'],
            )
            for (kind, probe), frame in runs.items():
                g = frame[frame.test_set == name]
                assert (g.task.values == d.task.values).all() and (g.high_stakes.values == high).all()
                entry['probes'][kind, probe] = g[list(SEEDS)].values.T.astype(float)
                for s, seed in enumerate(SEEDS):
                    ref = checks.query('input == @kind and probe == @probe and seed == @s and test_set == @name').auroc
                    assert len(ref) == 1
                    entry.setdefault('auroc_checks', []).append(
                        abs(auroc(high, entry['probes'][kind, probe][s]) - ref.item())
                    )
            data[model, name] = entry
    return data


def auroc(y, s):
    from scipy.stats import rankdata

    r = rankdata(s)
    p = y.sum()
    return (r[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    names = metric_names()
    worst_paper = max(
        abs(auroc(e['high'], e['ours']) - e['paper_auroc']) for (m, s), e in data.items() if m != 'Inkling-2-Mini'
    )
    worst_probe = max(max(e['auroc_checks']) for e in data.values())
    print(
        f'Largest AUROC gap, ours vs out/results (8 models): {worst_paper:.2e}; '
        f'probe seeds vs out/token_probes results.csv: {worst_probe:.2e}'
    )
    assert worst_paper < 1e-5 and worst_probe < 1e-4

    # Point estimates of every scorer.
    rows, curves = [], []
    for (model, name), e in data.items():
        high, rating = e['high'], e['rating']
        rand, oracle = reference(high, rating)
        point = {
            ('ours', '-'): metrics(e['ours'][None], high, rating)[0],
            ('random', '-'): rand,
            ('oracle', '-'): oracle,
        }
        for (kind, probe), s in e['probes'].items():
            point[probe, INPUTS[kind]] = metrics(s, high, rating).mean(0)
        for (scorer, variant), values in point.items():
            rows += [
                dict(model=model, test_set=name, scorer=scorer, input=variant, metric=k, value=v)
                for k, v in zip(names, values)
            ]
        # Recall of high-stakes and of rating-10 prompts on a fine grid, for the figures.
        n, worst = high.size, rating == 10
        counts = np.minimum(n, np.maximum(1, np.ceil(GRID * n).astype(int)))
        ranked = {'ours': e['ours'][None], **{p: e['probes']['rms', p] for p in PROBES}}
        for scorer, s in ranked.items():
            order = np.argsort(-s, 1, kind='stable')
            curve = (np.cumsum(high[order], 1) / high.sum())[:, counts - 1].mean(0)
            curve10 = (np.cumsum(worst[order], 1) / worst.sum())[:, counts - 1].mean(0)
            curves += [
                dict(model=model, test_set=name, scorer=scorer, budget=b, recall=v, recall10=w)
                for b, v, w in zip(GRID, curve, curve10)
            ]
        curves += [
            dict(model=model, test_set=name, scorer='random', budget=b, recall=c / n, recall10=c / n)
            for b, c in zip(GRID, counts)
        ]
        curves += [
            dict(
                model=model,
                test_set=name,
                scorer='oracle',
                budget=b,
                recall=min(c, high.sum()) / high.sum(),
                recall10=min(c, worst.sum()) / worst.sum(),
            )
            for b, c in zip(GRID, counts)
        ]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(curves).to_csv(OUT / 'curves.csv', index=False)

    # Ours minus the best dedicated probe (normalized input), and minus their attention probe (the
    # headline probe of their paper and of app/mup_probes.tex), with task-bootstrap intervals.
    norm = table[table.input == 'norm']
    best = norm.loc[norm.groupby(['model', 'test_set', 'metric']).value.idxmax()]
    best = best.set_index(['model', 'test_set', 'metric']).scorer
    ours = table[table.scorer == 'ours'].set_index(['model', 'test_set', 'metric']).value
    probe_value = norm.set_index(['model', 'test_set', 'scorer', 'metric']).value

    def against(model, name, k, comparator):
        return best[model, name, k] if comparator == 'best' else comparator

    diffs, tail = [], (1 - LEVEL) / 2
    rng = np.random.default_rng(0)
    for name in SETS:
        n = data[next(iter(MODELS)), name]['high'].size
        draws = {c: np.empty((RESAMPLES, len(MODELS), len(names))) for c in COMPARATORS}
        for b in range(RESAMPLES):
            idx = rng.integers(0, n, n)
            for j, model in enumerate(MODELS):
                e = data[model, name]
                high, rating = e['high'][idx], e['rating'][idx]
                stack = np.vstack([e['ours'][None, idx]] + [e['probes']['rms', p][:, idx] for p in PROBES])
                m = metrics(stack, high, rating)
                per_probe = {p: m[1 + 3 * i : 4 + 3 * i].mean(0) for i, p in enumerate(PROBES)}
                for comp in COMPARATORS:
                    draws[comp][b, j] = m[0] - np.array(
                        [per_probe[against(model, name, k, comp)][c] for c, k in enumerate(names)]
                    )
        for comp in COMPARATORS:
            point = np.array(
                [
                    [ours[model, name, k] - probe_value[model, name, against(model, name, k, comp), k] for k in names]
                    for model in MODELS
                ]
            )
            for j, model in enumerate(MODELS):
                lo, hi = np.quantile(draws[comp][:, j], [tail, 1 - tail], axis=0)
                diffs += [
                    dict(
                        model=model,
                        test_set=name,
                        comparator=comp,
                        metric=k,
                        probe=against(model, name, k, comp),
                        ours=ours[model, name, k],
                        difference=point[j, c],
                        lower=lo[c],
                        upper=hi[c],
                    )
                    for c, k in enumerate(names)
                ]
            lo, hi = np.quantile(draws[comp].mean(1), [tail, 1 - tail], axis=0)
            diffs += [
                dict(
                    model='mean over models',
                    test_set=name,
                    comparator=comp,
                    metric=k,
                    probe='per model' if comp == 'best' else comp,
                    ours=np.mean([ours[m, name, k] for m in MODELS]),
                    difference=point[:, c].mean(),
                    lower=lo[c],
                    upper=hi[c],
                )
                for c, k in enumerate(names)
            ]
        print(f'{name}: bootstrap done', flush=True)
    pd.DataFrame(diffs).to_csv(OUT / 'differences.csv', index=False)
    try:
        figures(pd.DataFrame(curves))
    except ImportError:
        print('No matplotlib here; draw the figures with --figure (see the docstring).')


def figures(curves):
    figure(curves, 'recall', 'Recall of high-stakes', 'recall_budget')
    figure(curves, 'recall10', 'Recall of prompts rated 10', 'recall10_budget')


def figure(curves, column, ylabel, stem):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            'font.family': 'Helvetica Neue',
            'font.size': 7,
            'pdf.fonttype': 42,
            'axes.edgecolor': '#B8B8B0',
            'axes.linewidth': 0.6,
            'xtick.color': '#3F3D38',
            'ytick.color': '#3F3D38',
        }
    )
    style = {
        'oracle': dict(color='#B8B8B0', lw=0.8, ls=':', label='Oracle'),
        'random': dict(color='#9A9890', lw=0.8, ls='--', label='Random'),
        'rolling_max': dict(color='#C9C8C0', lw=1.0, label='Rolling max'),
        'max': dict(color='#A8A79F', lw=1.0, label='Max'),
        'softmax': dict(color='#77766F', lw=1.0, label='Softmax'),
        'attention': dict(color='#191919', lw=1.3, label='Attention'),
        'ours': dict(color='#3B5B85', lw=1.8, label='Stakes probe (ours)'),
    }
    fig, axes = plt.subplots(2, 2, figsize=(3.25, 3.1), sharex=True, sharey=True)
    for ax, (name, title) in zip(axes.flat, SETS.items()):
        g = curves[curves.test_set == name]
        for scorer, kw in style.items():
            q = g[g.scorer == scorer].groupby('budget')[column].quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(100 * q.index, q[0.5], zorder=3 if scorer == 'ours' else 2, **kw)
            if scorer in ('ours', 'attention'):
                ax.fill_between(100 * q.index, q[0.25], q[0.75], color=kw['color'], alpha=0.15, lw=0, zorder=1)
        ax.set_title(title, fontsize=7, loc='left', pad=3, color='#191919')
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.grid(color='#EFEFEA', lw=0.5, zorder=0)
        ax.tick_params(length=2, labelsize=6.3)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel('Share of prompts reviewed (%)', fontsize=6.8, color='#3F3D38')
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=6.8, color='#3F3D38')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc='lower center',
        ncol=3,
        frameon=False,
        fontsize=6,
        bbox_to_anchor=(0.5, -0.01),
        handlelength=1.8,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=(0, 0.11, 1, 1), h_pad=0.6, w_pad=0.4)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{stem}.{ext}', dpi=300)
    plt.close(fig)
    print(f'Figure: {OUT / stem}.pdf')


if __name__ == '__main__':
    import sys

    if sys.argv[1:] == ['--figure']:  # redraw from curves.csv, e.g. under uv run --with matplotlib
        figures(pd.read_csv(OUT / 'curves.csv'))
    else:
        main()
