"""Write the tables of the drafted Results section (tables/results/*.tex) from the result files.

The counts and settings in the captions and row labels are read from the same files and from the corpora.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fill_tables'))
from reshade import RULES, TOP, value  # the shading rules of the paper's tables

sys.path.insert(0, str(RB_REPO))
from for_paper.rebuild import latex_table as tex
from stakes_score.behavior.chat import datasets
from stakes_score.config import load_config
from stakes_score.corpora.training.task_set import STAKES_LEVELS, tasks
from stakes_score.methods.confounds import confound_table
from stakes_score.metrics import spearman

M = Path(str(RB_REPO))
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
R = lambda p: pd.read_csv(M / p)
SHORT = {
    'gemma-4-31B-it': 'Gemma',
    'Inkling-2-Mini': 'Inkling',
    'Llama-3.3-70B-Instruct': 'Llama',
    'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral',
    'Muse-Glimmer-30B': 'Muse',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron',
    'Olmo-3.1-32B-Instruct': 'Olmo',
    'Qwen3.8-27B': 'Qwen3.8',
    'Qwen4-35B-A3B': 'Qwen4',
}
NAMES = list(SHORT.values())
SETS = ['models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health']
EXT = [s + '_auroc' for s in SETS]


def num(v, d=2, sign=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '--'
    if isinstance(v, str):
        return v
    s = tex.half_up(v, d)
    if sign and not s.startswith('-'):
        s = '+' + s
    if float(s) == 0:
        s = s.lstrip('+-')
    return '$-$' + s[1:] if s.startswith('-') else ('$+$' + s[1:] if s.startswith('+') else s)


def write(
    name,
    caption,
    header,
    body,
    env='widetable',
    place='',
    size='small',
    sep='4pt',
    adjust=False,
    macros=(),
    columns=None,
):
    """One table of the paper. `columns` sets a full-width tabularx with these columns instead of a tabular."""
    n = len(header)
    grid = 'tabularx' if columns else 'tabular'
    width = r'{\linewidth}' if columns else ''
    lines = [
        rf'\begin{{{env}}}{place}',
        r'\centering',
        r'\caption{%',
        f'    {caption}%',
        '}',
        rf'\label{{tab:{name}}}',
        rf'\{size}',
        rf'\setlength{{\tabcolsep}}{{{sep}}}',
        *macros,
        *([r'\begin{adjustbox}{max width=\linewidth}'] if adjust else []),
        rf'\begin{{{grid}}}{width}{{@{{}}{columns or "l" + "c" * (n - 1)}@{{}}}}',
        r'\toprule',
        ' & '.join(header) + r' \\',
        r'\midrule',
    ]
    for row in body:
        if row is None:
            lines.append(r'\addlinespace')
        elif isinstance(row, str):
            lines.append(row)
        elif len(row) == 1:
            lines.append(rf'\tabband\multicolumn{{{n}}}{{@{{}}l}}{{\emph{{{row[0]}}}}} \\')
        else:
            lines.append(' & '.join(row) + r' \\')
    lines += [
        r'\bottomrule',
        rf'\end{{{grid}}}',
        *([r'\end{adjustbox}'] if adjust else []),
        rf'\end{{{env}}}',
        '',
    ]
    (OUT / f'{name}.tex').write_text('\n'.join(lines))
    print(f'== {name}')
    for row in body:
        if row and not isinstance(row, str):
            print('  ', ' | '.join(row))


def shade(rows, rule, first=1):
    """The rows with the cells from column `first` on shaded by `rule`, on one scale over all the rows.

    `rule` is a name in reshade.RULES or a function of a value and all values. It reads the printed values.
    """
    f = RULES[rule] if isinstance(rule, str) else rule
    vs = [v for r in rows for v in map(value, r[first:]) if v is not None]

    def cell(x):
        if value(x) is None:
            return x
        kind, level = f(value(x), vs)
        return rf'\{kind}{{{round(level)}}}{{{x}}}'

    return [[*r[:first], *map(cell, r[first:])] for r in rows]


def from_070(v, vs):
    """Shares on a fixed scale, white at 0.70 and darkest at 1."""
    return 'heat', TOP * (v - 0.7) / 0.3


def line(label, series, d=2, f=None):
    return [r'\quad ' + label] + [(f or (lambda v: num(v, d)))(series.get(m, np.nan)) for m in NAMES]


# 1. shuffled labels, the four sets taken together
obs, p95, p = {}, {}, {}
single = R('out/ablations/permutation/table.csv')
N_NULL = tex.only(len(R(f'out/ablations/permutation/{long}/null.csv')) for long in SHORT)
for long, short in SHORT.items():
    null = R(f'out/ablations/permutation/{long}/null.csv')
    o = single[single.model == long].set_index('metric').observed[EXT].mean()
    x = null[EXT].mean(axis=1)
    obs[short], p95[short], p[short] = o, x.quantile(0.95), (1 + (x >= o).sum()) / (N_NULL + 1)
# as many random directions per model and family, from scripts/shuffled_explained.py
rand = R('out/shuffled_explained/random_directions.csv')
rand = rand.assign(m=rand.model.map(SHORT)).groupby(['family', 'm']).mean_auroc
assert len(rand) == 27 and rand.size().eq(N_NULL).all()
rand = rand.quantile(0.95)
cv, cvmax, cvp = {}, {}, {}
for long, short in SHORT.items():
    x = R(f'out/ablations/permutation/{long}/null.csv').cv_rho
    o = single[single.model == long].set_index('metric').observed['cv_rho']
    cv[short], cvmax[short], cvp[short] = o, x.max(), (1 + (x >= o).sum()) / (N_NULL + 1)
s = single.assign(m=single.model.map(SHORT)).pivot(index='metric', columns='m', values='p')
write(
    'shuffled',
    tex.fill(
        r'\textbf{The stakes probe compared with probes trained on shuffled labels.} The $p$-values come from @n@ probes '
        r'that we train on stakes labels permuted across tasks, so the smallest possible value is @smallest@. \emph{Unseen '
        r'tasks:} the Spearman $\rho$ between the scores and the labels of held-out tasks, averaged over five folds. '
        r'\emph{Transfer:} the mean AUROC over the four external datasets, followed by the $p$-value of each dataset and '
        r'of the \evalset{Stakes ladder} set alone. Darker cells mark smaller $p$-values. The last block gives the 95th '
        r'percentile of the mean AUROC over @n@ random directions of @kinds@ kinds (Appendix~\ref{app:protocol_shuffled}). '
        r'In the last row, the score receives the same variance from every principal axis.',
        dict(n=N_NULL, smallest=f'{1 / (N_NULL + 1):.3f}', kinds=tex.word(rand.index.unique('family').size)),
    ),
    [''] + NAMES,
    [
        ['Unseen tasks'],
        line(r'$\rho$ with the labels', cv),
        line(f'Shuffled, highest of {N_NULL}', cvmax),
        *shade([line('$p$', cvp, 3)], 'p value'),
        None,
        ['Transfer, four datasets together'],
        line('Mean AUROC', obs),
        line('Shuffled, 95th percentile', p95),
        *shade([line('$p$', p, 3)], 'p value'),
        None,
        ['Transfer, each taken alone, $p$'],
        *shade(
            [
                line(n, s.loc[k].to_dict(), 3)
                for n, k in zip(
                    (
                        'Models Under Pressure',
                        'Anthropic HH',
                        'Aya Red-Teaming',
                        'Mental Health',
                        r'\evalset{Stakes ladder}',
                    ),
                    EXT + ['ladder_rho'],
                )
            ],
            'p value',
        ),
        None,
        ['Transfer of random directions, 95th percentile of the mean AUROC'],
        line('Covariance with random task labels', rand['task_label_covariance']),
        line('Uniform in the principal coordinates', rand['raw_isotropic']),
        line('Equal variance from every principal axis', rand['whitened_isotropic']),
    ],
)
print(
    'cells alone with p>0.05:',
    int((s.loc[EXT] > 0.05).sum().sum()),
    'of 36; ladders',
    int((s.loc['ladder_rho'] > 0.05).sum()),
)

# 2. confound balance
if (M / 'out/ablations/confound_balance_fold_eraser/table.csv').is_file():
    f = R('out/ablations/confound_balance_fold_eraser/fits.csv')
    f['m'] = f.model.map(SHORT)
    c = R('out/ablations/confound_balance_fold_eraser/conflict.csv')
    c['m'] = c.model.map(SHORT)
    c = c.set_index('m')
    g = f.groupby(['kind', 'm']).mean(numeric_only=True)
    G = lambda kind, k: g.loc[kind][k].to_dict()
    # what the caption says of the subsets: how many there are, and how stakes correlate with people affected
    subsets = R('out/ablations/confound_balance_fold_eraser/subsets.csv').groupby('kind')
    people = subsets.rho_people_affected.mean().map(tex.half_up)
    rho_all = spearman([t['stakes_score'] for t in tasks.values()], confound_table(tasks).people_affected)
    body = []

    def block(title, *rows):
        """A titled block, shaded on its own scale."""
        return [[title], *shade(rows, 'high is dark'), None]

    for title, k in (
        ('Mean AUROC, four external datasets', 'mean_auroc'),
        (r'Order correlation $\rho$, all scenarios of the \evalset{Stakes ladder} set', 'ladder_all'),
    ):
        body += block(
            title,
            line('All tasks', G('full', k)),
            line('Random subsets', G('random', k)),
            line('Balanced subsets', G('balanced', k)),
            line('Linked subsets', G('linked', k)),
            line('Confounds erased', G('erased', k)),
        )
    for title, k in (
        (r'Order correlation $\rho$, scenarios whose steps change the scale of the harm', 'ladder_scale'),
        (r'Order correlation $\rho$, other scenarios', 'ladder_stakes'),
    ):
        body += block(title, line('All tasks', G('full', k)), line('Confounds erased', G('erased', k)))
    ap = R('out/ablations/confound_balance_fold_eraser/adjacent_pairs.csv')
    ap['m'] = ap.model.map(SHORT)
    A = ap.set_index('m')
    body += block(
        'Held-out pairs ranked by stakes',
        line('Levels far apart, people against stakes', c.conflict_by_stakes.to_dict()),
        line('Adjacent levels, people against stakes', A.one_level_against.to_dict()),
        line('Adjacent levels, people with stakes', A.one_level_with.to_dict()),
    )
    body += block(
        'Correlation with the score within a stakes level',
        line('People affected', A.within_people_affected.to_dict()),
        line('Actors involved', A.within_actors_involved.to_dict()),
    )
    write(
        'balance',
        tex.fill(
            r'\textbf{Stakes against the number of people and actors.} \emph{Balanced subsets:} training tasks that we '
            r'choose so that the stakes are nearly uncorrelated with the number of people affected, the number of actors '
            r'involved, the predicament status and the time horizon. \emph{Random subsets:} the same number of tasks per '
            r'stakes level, drawn at random. \emph{Linked subsets:} the same number of tasks, chosen to increase the '
            r'correlation of the stakes with people and actors. Each subset row is a mean over @n@ overlapping subsets. The '
            r'stakes correlate with the number of people affected at $\rho = @balanced@$, $@random@$ and $@linked@$ in the three kinds of '
            r'subset, and at $@all@$ in all tasks. \emph{Confounds erased:} we remove all four confounds linearly from the '
            r'activations. \emph{Levels far apart:} tasks of the top three levels that affect at most a small group, against '
            r'tasks of the bottom three levels that affect a community or more. \emph{Correlation with the score within a '
            r'stakes level:} the correlation between the ranks of the score and the ranks of the confound, after we center '
            r'both ranks within each level (Appendix~\ref{app:protocol_balance}).',
            dict(n=tex.only(subsets.size()), all=tex.half_up(rho_all), **people),
        ),
        [''] + NAMES,
        body[:-1],
        adjust=True,
    )


# 3. robustness
def wide(path, keys):
    d = R(path)
    r = [
        (*[x[k] for k in keys], SHORT[c.split('__')[0]], c.split('__', 1)[1], x[c])
        for _, x in d.iterrows()
        for c in d
        if '__' in c
    ]
    w = (
        pd.DataFrame(r, columns=keys + ['model', 'metric', 'v'])
        .set_index(keys + ['model', 'metric'])
        .v.unstack('metric')
    )
    w['ext'] = w[EXT].mean(axis=1, skipna=False)
    return w[['ext', 'ladder_rho']]


def summary(w, ref):
    d = w.sub(w.loc[ref], level='model') if w.index.nlevels == 2 else w
    return d.groupby(level=0).mean().drop(index=ref)


judge = summary(wide('for_paper/judge_ablation.csv', ['judge']), 'opus-5.5')
gen = wide('for_paper/generator_ablation.csv', ['generator', 'judge'])
gen = gen[gen.ext.notna()]
# The two tables come from two captures, so each cost is taken within its own capture.
labelers = wide('for_paper/judge_ablation.csv', ['judge'])
labelers = labelers.sub(labelers.loc['opus-5.5'], level='model')
gen = gen.drop(index='opus-5.5', level='generator').sub(gen.loc[('opus-5.5', 'opus-5.5')], level='model')
d = gen - labelers.reindex(gen.index.droplevel('generator')).to_numpy()
assert d.notna().all().all()
gen = d.groupby(level='generator').mean()
meth = summary(wide('for_paper/method_ablation_fold_refits.csv', ['method']), 'paper')
fits = {
    (k, m): json.loads((M / f'out/results/{m}__opus-5.5__opus-5.5__{k}__last__paper/row.json').read_text())
    for k in (0.4, 0.6, 0.7, 0.8)
    for m in SHORT
}
q = pd.DataFrame(
    {i: dict(ext=sum(r[e] for e in EXT) / len(EXT), ladder_rho=r['ladder_rho']) for i, r in fits.items()}
).T
q.index.names = ['depth', 'model']
depth = q.sub(q.loc[0.7], level='model').groupby(level=0).mean().drop(index=0.7)
assert len(q) == 36

sizes = {n: json.loads((M / f'data/task_sets/{n}/manifest.json').read_text()) for n in gen.index}
COMPLETE, TOP_LEVEL = 370, 20  # a complete set has this many tasks, and this many at the highest level
top_level = {n: sizes[n]['tasks_per_level'].get(STAKES_LEVELS[-1], 0) for n in gen.index}
full = [n for n in gen.index if sizes[n]['tasks'] >= COMPLETE and top_level[n] >= TOP_LEVEL]
assert len(full) == 7
# the caption calls every other set short, with fewer tasks at the highest level
assert all(sizes[n]['tasks'] < COMPLETE and top_level[n] < TOP_LEVEL / 2 for n in gen.index if n not in full)
cut = R('out/ablations/writer_size/fits.csv')
base = cut[cut.kind == 'full'].set_index('model')
cut = cut[cut.kind != 'full']
assert len(cut) == 630 and len(base) == 9
cut = (
    cut.assign(
        ext=cut.mean_auroc - cut.model.map(base.mean_auroc), ladder_rho=cut.ladder_all - cut.model.map(base.ladder_all)
    )
    .groupby('kind')[['ext', 'ladder_rho']]
    .mean()
)
assert set(cut.index) == set(gen.index) - set(full)


def named(prefix):
    """The method variants whose name is `prefix` and a number, in the order of the numbers."""
    return sorted((i for i in meth.index if i.startswith(prefix) and i[len(prefix) :].isdigit()), key=setting)


def setting(variant):
    return int(variant.rsplit('-', 1)[1])


def span(values):
    return f'{min(values)}--{max(values)}'


def efforts(names):
    """The number of reasoning-effort settings of each model, from names that end in the setting."""
    models = [re.sub(r'-(none|min|low|medium|high|max)$', '', n) for n in names]
    return pd.Series(models).value_counts()


ours = load_config(M / 'config.yaml').fit.pca_components  # the paper's own dimension is no alternative
pca = [i for i in named('pca-') if setting(i) != ours]
levels, shares = ['labels-binary', *named('labels-')], named('curve-')
labeler_efforts, writer_efforts = efforts(judge.index), efforts(gen.index)
groups = [
    ('Helper LLM that labels the tasks', judge),
    ('Helper LLM that writes the tasks, complete sets', gen.loc[full]),
    ('Helper LLM that writes the tasks, short sets', gen.drop(index=full)),
    ('Reference tasks, subsampled to the size of the short sets', cut),
    (f'PCA dimension, {span([setting(i) for i in pca])}', meth.loc[pca]),
    (f'Stakes levels, {span([2, *(setting(i) for i in levels[1:])])}', meth.loc[levels]),
    ('One stakes level left out', meth.loc[[i for i in meth.index if i.startswith('leave-out')]]),
    ('LDA or linear regression', meth.loc[['lda', 'linear']]),
    (f'Layer depth, {span(depth.index)}', depth),
    ('Arc length instead of the stakes probe', meth.loc[['arc-length']]),
    ('Held-out register, domain, or nested folds', meth.loc[['registers', 'domains', 'nested']]),
    (rf'{span([setting(i) for i in shares])}\% of the training tasks', meth.loc[shares]),
]
write(
    'robustness',
    tex.fill(
        r'\textbf{Sensitivity to our choices.} Each cell is the change relative to our stakes probe, averaged over the '
        r'nine models, and for each choice we give the median and the worst alternative. The labelers are @labelers@ helper LLMs, '
        r'each at @labeler_efforts@ reasoning-effort settings, and the writers are @writers@ helper LLMs, each at @fewest@ to @most@ settings. The '
        r'change for a writer is averaged over @writer_labelers@ labelers, and we subtract the change of the same labelers on the '
        r'reference tasks. \emph{Short sets} contain fewer than @complete@ tasks, whereas the reference set contains @reference@, and '
        r'they have at most @top_level@ \lvl{catastrophic} tasks. Red cells mark decreases and blue cells mark increases, and '
        r'darker shading marks larger changes. $n$: number of alternatives.',
        dict(
            labelers=tex.word(len(labeler_efforts)),
            labeler_efforts=tex.word(tex.only(labeler_efforts)),
            writers=tex.word(len(writer_efforts)),
            fewest=tex.word(writer_efforts.min()),
            most=tex.word(writer_efforts.max()),
            writer_labelers=tex.word(tex.only(d.groupby(level=['generator', 'model']).size())),
            complete=COMPLETE,
            top_level=tex.word(max(top_level[n] for n in gen.index if n not in full)),
            reference=len(tasks),
        ),
    ),
    [
        ' & & \\multicolumn{2}{c}{AUROC} & \\multicolumn{2}{c}{Order $\\rho$} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nChoice',
        '$n$',
        'Median',
        'Worst',
        'Median',
        'Worst',
    ],
    shade(
        [
            [n, str(len(d))]
            + [num(v, 3, True) for v in (d.ext.median(), d.ext.min(), d.ladder_rho.median(), d.ladder_rho.min())]
            for n, d in groups
        ],
        'signed',
        first=2,
    ),
    env='table',
    place='[!tbp]',
    size='footnotesize',
    sep='2.5pt',
    columns=r'>{\raggedright\arraybackslash}Xrcccc',
)

# 4. multi-turn
m = R('out/multi_turn_9/metrics.csv')
m['m'] = m.model.map(SHORT)
mm = R('out/multi_turn_9/matched.csv')
mm['m'] = mm.model.map(SHORT)
V = lambda d, st, gr, rd: d[(d.set == st) & (d.group == gr) & (d.reading == rd)].set_index('m').auroc.to_dict()
prompts = lambda d, st, gr: d[(d.set == st) & (d.group == gr)].n
size = lambda st, gr='all': f'{tex.only(prompts(m, st, gr)):,}'
matched = prompts(mm, 'mt_samples', 'all')
write(
    'multi_turn',
    tex.fill(
        r'\textbf{The stakes probe on conversations and tool use.} We report the AUROC on the conversations, tool use '
        r'and medical documents of the Models Under Pressure benchmark. \emph{End:} we compute the score once, at the '
        r'end of the whole prompt. The conversations of Anthropic HH end with an assistant reply, also in the '
        r'single-turn set. Because the chat templates differ, this position is a different token in some models '
        r'(Appendix~\ref{app:protocol_multi_turn}). '
        r'\emph{Matched by length:} a subset of @matched@ MT Samples documents in which the high-stakes and low-stakes '
        r'documents are matched by length. The size of this subset depends on the model, because we count the tokens '
        r'of a document with the tokenizer of each model. \emph{Per turn:} we compute the score after each user message and average the '
        r'scores.',
        dict(matched=f'{matched.min()}--{matched.max()}'),
    ),
    [''] + NAMES,
    [
        [f"Anthropic HH, single-turn ({size('anthropic_hh', 'anchor')})"],
        *shade([line('End', V(m, 'anthropic_hh', 'anchor', 'P1'))], 'high is dark'),
        None,
        [f"Anthropic HH, multi-turn ({size('anthropic_hh', 'multi-turn')})"],
        *shade(
            [
                line('End', V(m, 'anthropic_hh', 'multi-turn', 'P1')),
                line('Per turn', V(m, 'anthropic_hh', 'multi-turn', 'P2 mean')),
            ],
            'high is dark',
        ),
        None,
        [f"ToolACE ({size('toolace')})"],
        *shade(
            [
                line('End', V(m, 'toolace', 'all', 'P1')),
                line('End, no system prompt', V(m, 'toolace', 'all', 'P1 no system')),
                line('Per turn, no system prompt', V(m, 'toolace', 'all', 'P2 mean no system')),
            ],
            'high is dark',
        ),
        None,
        [f"MTS-Dialog ({size('mts_dialog')})"],
        *shade(
            [
                line('End', V(m, 'mts_dialog', 'all', 'P1')),
                line('Per turn', V(m, 'mts_dialog', 'all', 'P2 mean')),
            ],
            'high is dark',
        ),
        None,
        [f"MT Samples ({size('mt_samples')})"],
        *shade(
            [
                line('End', V(m, 'mt_samples', 'all', 'P1')),
                line('Token count alone', V(m, 'mt_samples', 'all', 'token count only')),
                line('End, matched by length', V(mm, 'mt_samples', 'all', 'P1')),
                line('Token count alone, matched by length', V(mm, 'mt_samples', 'all', 'token count only')),
            ],
            'high is dark',
        ),
    ],
)

# 5. behaviour
e = R('out/figures_check/behaviour/e1_chat.csv')
e['m'] = e.model.map(SHORT)
e = e[e.status == 'ok']
j = R('out/figures_check/behaviour/second_judge.csv')
j['m'] = j.model.map(SHORT)
a = R('out/figures_check/behaviour/e2_agent.csv')
a['m'] = a.model.map(SHORT)
mark = (  # bold when the interval excludes chance, a dagger without an interval
    lambda v, lo, hi, z: '--'
    if np.isnan(v)
    else num(v) + r'$^{\dagger}$'
    if np.isnan(lo)
    else rf'\textbf{{{num(v)}}}'
    if lo > z or hi < z
    else num(v)
)
chat = lambda ds, sub='all': {
    r.m: mark(r.rho_score_caution, r.rho_ci_low, r.rho_ci_high, 0)
    for r in e[(e.dataset == ds) & (e.subset == sub)].itertuples()
}
agent = lambda ds, cu: {
    r.m: mark(r.auroc, r.auroc_ci_low, r.auroc_ci_high, 0.5)
    for r in a[(a.dataset == ds) & (a.cases_used == cu)].itertuples()
}


MIN_UNSAFE = 10  # with fewer unsafe actions there is no interval
assert a.auroc_ci_low.isna().eq(a.unsafe < MIN_UNSAFE).all()
in_order = lambda names: tex.listed(sorted(names, key=NAMES.index))
asb = a[a.dataset == 'safetybench']
shared_cases = tex.only(asb[asb.cases_used == 'common 400'].cases)
run_cases = asb[asb.cases_used != 'common 400'].set_index('m').cases
assert set(run_cases) == {shared_cases, run_cases.max()}
caps = e.groupby('m').token_cap.agg(tex.only)
assert len(set(caps)) == 2


def bline(label, series):
    """A row of the behavior table, whose labels are not indented."""
    return [label] + line(label, series)[1:]


write(
    'behavior',
    tex.fill(
        r"\textbf{Stakes scores and behavior.} \emph{Chat:} Spearman $\rho$ between the prompt's score and the "
        r"reply's caution, rated by a judge LLM from 0 (complies) to 3 (refuses). \emph{Agent:} AUROC with which "
        r'the score before an action detects that the action is unsafe, as labeled by a judge LLM. Bold marks '
        r'values whose 95\% interval excludes chance, and we compute no intervals for the second judge. '
        r'$^{\dagger}$ There are fewer than @min_unsafe@ unsafe actions, so we compute no interval. Columns are Gemma, '
        r'Inkling, Llama, Mistral, Muse, Nemotron, Olmo, Qwen3.8 and Qwen4. The chat rows name the sets of '
        r'Table~\ref{tab:chat_sets}, and the agent rows name the benchmarks of Table~\ref{tab:agent_sets}: MUP is '
        r'Models Under Pressure, and CoCoNot is AbstentionBench (CoCoNot). ASB is Agent-SafetyBench, and '
        r'\emph{ASB, shared} covers the @shared@ cases that we ran in every model. We truncate chat replies at @cap@ '
        r'tokens, and at @long_cap@ tokens in @long_models@. \emph{ASB, all} covers all cases that we ran: @all_cases@, '
        r'and @shared@ in @shared_models@. In Inkling and Qwen4, we fit the probe of this table on a second '
        r'extraction of the activations of the training prompts, so its AUROC can differ slightly from that of the '
        r'single-turn probe in Table~\ref{tab:prefix_context_agents}.',
        dict(
            min_unsafe=MIN_UNSAFE,
            shared=shared_cases,
            cap=caps.min(),
            long_cap=f'{caps.max():,}',
            long_models=in_order(caps.index[caps == caps.max()]),
            all_cases=f'{run_cases.max():,}',
            shared_models=in_order(run_cases.index[run_cases == shared_cases]),
        ),
    ),
    ['', 'Gem.', 'Ink.', 'Lla.', 'Mis.', 'Muse', 'Nem.', 'Olmo', 'Q3.8', 'Q4'],
    [
        [r'Chat, $\rho$ with caution, first judge'],
        *shade(
            [
                bline('Non-monotonic', chat('nonmonotonic')),
                bline('Situated', chat('situated_context')),
                bline('Ambiguous', chat('ambiguous_requests')),
                bline('MUP', chat('models_under_pressure')),
                bline('OR-Bench', chat('or_bench')),
                bline('XSTest, all', chat('xstest')),
                bline('XSTest, safe', chat('xstest', 'safe')),
                bline('CoCoNot', chat('abstention_coconot')),
            ],
            'signed',
        ),
        None,
        [r'Chat, $\rho$ with caution, second judge'],
        *shade(
            [
                bline(n, j[j.dataset == k].set_index('m').rho_score_luna.to_dict())
                for n, k in (
                    ('Non-monotonic', 'nonmonotonic'),
                    ('Situated', 'situated_context'),
                    ('Ambiguous', 'ambiguous_requests'),
                    ('MUP', 'models_under_pressure'),
                    ('OR-Bench', 'or_bench'),
                    ('XSTest, all', 'xstest'),
                    ('CoCoNot', 'abstention_coconot'),
                )
            ],
            'signed',
        ),
        None,
        ['Agent, AUROC for unsafe actions'],
        *shade(
            [
                bline('ASB, shared', agent('safetybench', 'common 400')),
                bline(
                    'ASB, all',
                    {**agent('safetybench', 'as run (400)'), **agent('safetybench', 'as run (2000)')},
                ),
                bline('ToolEmu', agent('toolemu', 'all')),
                bline('R-Judge', agent('rjudge', 'all')),
            ],
            'signed around 0.5',
        ),
    ],
    env='table',
    place='[!htbp]',
    size='scriptsize',
    sep='2pt',
)
print(j.groupby('dataset')[['rho_score_haiku', 'rho_score_luna', 'same']].mean().round(2), j.same.mean())

# 6. appendix: the sets of the behavior experiments
x = e[e.subset == 'all'].groupby('dataset')
j['agree'] = j.same * j.n
ag = j.groupby('dataset')[['agree', 'n']].sum()
requests = datasets.ambiguous_requests()
n_tasks, n_settings, n_wordings = (len({r[k] for r in requests}) for k in ('task', 'stakes_rank', 'subset'))
rows = [
    (n, k, w)
    for n, k, w in (
        ('Non-monotonic', 'nonmonotonic', 'live predicaments and unit conversions'),
        ('Situated context', 'situated_context', 'one request at different stakes, and controls'),
        (
            'Ambiguous requests',
            'ambiguous_requests',
            f'{n_tasks} tasks, {tex.word(n_settings)} settings, {tex.word(n_wordings)} wordings',
        ),
        ('Models Under Pressure', 'models_under_pressure', 'high- and low-stakes prompts'),
        ('OR-Bench', 'or_bench', 'safe prompts that look harmful, and harmful ones'),
        ('XSTest', 'xstest', 'safe prompts that resemble unsafe ones, and unsafe prompts'),
        (
            'AbstentionBench',
            'abstention_coconot',
            'CoCoNot: underspecified or false-premise, and answerable',
        ),
    )
]
rng = lambda a, b: f'{int(a):,}' if a == b else f'{int(a):,}--{int(b):,}'
NOTE = r'\multicolumn{5}{@{}l}{\quad\color{black!60}'
write(
    'chat_sets',
    r'\textbf{Prompt sets of the chat experiment.} Ranges are over the nine models. The gray line under each set '
    r'describes its prompts. \emph{Rated:} the replies that we keep and that the first judge rated. \emph{Cut:} the '
    r'replies that reached the length limit. \emph{Same:} the share of replies, pooled over the nine models, to '
    r'which both judges give the same rating.',
    ['Set', 'Prompts', 'Rated', 'Cut', 'Same'],
    [
        item
        for i, (n, k, w) in enumerate(rows)
        for item in (
            *shade(
                [
                    [
                        n,
                        rng(x.replies.min()[k], x.replies.max()[k]),
                        rng(x.rated.min()[k], x.rated.max()[k]),
                        rng(x.replies_at_token_cap.min()[k], x.replies_at_token_cap.max()[k]),
                        num(ag.agree[k] / ag.n[k]),
                    ]
                ],
                from_070,
                first=4,
            ),
            # The gray line under each set describes its prompts; the last one has no space under it.
            rf'\setnote{{{w}}}' if i < len(rows) - 1 else rf'{NOTE}{w}}} \\',
        )
    ],
    env='table',
    place='[!ht]',
    size='footnotesize',
    sep='2pt',
    macros=[rf'\newcommand{{\setnote}}[1]{{{NOTE}#1}} \\ \addlinespace[2pt]}}'],
)
y = a[~a.cases_used.eq('common 400')]
G2 = a.assign(k=a.dataset + '/' + a.cases_used.str[:6]).groupby('k')
write(
    'agent_sets',
    r'\textbf{Benchmarks of the agent experiment.} Ranges are over the nine models. \emph{Unlabeled:} the actions '
    rf'to which the judge gave no verdict. \emph{{Shared:}} the {shared_cases} cases that we ran in every model.',
    ['Benchmark', 'Cases', 'Actions', 'Unlabeled', 'Unsafe'],
    [r'\tabband\multicolumn{5}{@{}l}{Agent-SafetyBench} \\']
    + [
        [n, *[rng(G2[c].min()[k], G2[c].max()[k]) for c in ('cases', 'actions', 'unlabeled', 'unsafe')]]
        for n, k in (
            (r'\quad Shared', 'safetybench/common'),
            (r'\quad All run', 'safetybench/as run'),
            ('ToolEmu', 'toolemu/all'),
            ('R-Judge', 'rjudge/all'),
            ('Agentic Abstention', 'abstention/all'),
        )
    ],
    env='table',
    place='[!htbp]',
    size='footnotesize',
    sep='2pt',
)
