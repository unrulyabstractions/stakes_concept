"""Write the tables of the drafted Results section (tables/results/*.tex) from the result files."""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys
from pathlib import Path
import numpy as np
import pandas as pd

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
    s = f'{v:+.{d}f}' if sign else f'{v:.{d}f}'
    if float(s) == 0:
        s = s.lstrip('+-')
    return '$-$' + s[1:] if s.startswith('-') else ('$+$' + s[1:] if s.startswith('+') else s)


def write(name, caption, header, body, first='l'):
    n = len(header)
    lines = [
        r'\begin{widetable}',
        r'\centering',
        r'\caption{%',
        f'    {caption}%',
        '}',
        rf'\label{{tab:{name}}}',
        r'\small',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{adjustbox}{max width=\linewidth}',
        rf'\begin{{tabular}}{{@{{}}{first}{"c" * (n - 1)}@{{}}}}',
        r'\toprule',
        ' & '.join(header) + r' \\',
        r'\midrule',
    ]
    for row in body:
        if row is None:
            lines.append(r'\addlinespace')
        elif len(row) == 1:
            lines.append(rf'\multicolumn{{{n}}}{{@{{}}l}}{{\emph{{{row[0]}}}}} \\')
        else:
            lines.append(' & '.join(row) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{widetable}', '']
    (OUT / f'{name}.tex').write_text('\n'.join(lines))
    print(f'== {name}')
    for row in body:
        if row:
            print('  ', ' | '.join(row))


def line(label, series, d=2, f=None):
    return [r'\quad ' + label] + [(f or (lambda v: num(v, d)))(series.get(m, np.nan)) for m in NAMES]


# 1. shuffled labels, the four sets taken together
obs, p95, p = {}, {}, {}
single = R('out/ablations/permutation/table.csv')
for long, short in SHORT.items():
    null = R(f'out/ablations/permutation/{long}/null.csv')
    assert len(null) == 999
    o = single[single.model == long].set_index('metric').observed[EXT].mean()
    x = null[EXT].mean(axis=1)
    obs[short], p95[short], p[short] = o, x.quantile(0.95), (1 + (x >= o).sum()) / 1000
cv, cvmax, cvp = {}, {}, {}
for long, short in SHORT.items():
    x = R(f'out/ablations/permutation/{long}/null.csv').cv_rho
    o = single[single.model == long].set_index('metric').observed['cv_rho']
    cv[short], cvmax[short], cvp[short] = o, x.max(), (1 + (x >= o).sum()) / 1000
s = single.assign(m=single.model.map(SHORT)).pivot(index='metric', columns='m', values='p')
write(
    'shuffled',
    r'\textbf{The stakes probe against shuffled labels.} $p$-values come from 999 probes trained on stakes labels permuted across tasks, '
    r'so 0.001 is the smallest possible value. \emph{Unseen tasks:} Spearman $\rho$ between the scores and the labels of held-out tasks, averaged over five folds. '
    r'\emph{Transfer:} mean AUROC over the four external datasets, then the $p$-value of each dataset and of the stakes ladders alone.',
    [''] + NAMES,
    [
        ['Unseen tasks'],
        line(r'$\rho$ with the labels', cv),
        line('Shuffled, highest of 999', cvmax),
        line('$p$', cvp, 3),
        None,
        ['Transfer, four datasets together'],
        line('Mean AUROC', obs),
        line('Shuffled, 95th percentile', p95),
        line('$p$', p, 3),
        None,
        ['Transfer, each taken alone, $p$'],
        *[
            line(n, s.loc[k].to_dict(), 3)
            for n, k in zip(
                ('Models Under Pressure', 'Anthropic HH', 'Aya Red-Teaming', 'Mental Health', 'Stakes ladders'),
                EXT + ['ladder_rho'],
            )
        ],
    ],
)
print(
    'cells alone with p>0.05:',
    int((s.loc[EXT] > 0.05).sum().sum()),
    'of 36; ladders',
    int((s.loc['ladder_rho'] > 0.05).sum()),
)

# 2. confound balance
if (M / 'out/ablations/confound_balance/table.csv').is_file():
    f = R('out/ablations/confound_balance/fits.csv')
    f['m'] = f.model.map(SHORT)
    c = R('out/ablations/confound_balance/conflict.csv')
    c['m'] = c.model.map(SHORT)
    c = c.set_index('m')
    g = f.groupby(['kind', 'm']).mean(numeric_only=True)
    G = lambda kind, k: g.loc[kind][k].to_dict()
    body = []
    for title, k in (('Mean AUROC, four external datasets', 'mean_auroc'), (r'Stakes ladders, $\rho$', 'ladder_all')):
        body += [
            [title],
            line('All tasks', G('full', k)),
            line('Random subsets', G('random', k)),
            line('Balanced subsets', G('balanced', k)),
            line('Linked subsets', G('linked', k)),
            line('Confounds erased', G('erased', k)),
            None,
        ]
    for title, k in (
        ('Ladders whose rungs change the scale of the harm', 'ladder_scale'),
        ('Other ladders', 'ladder_stakes'),
    ):
        body += [[title + r', $\rho$'], line('All tasks', G('full', k)), line('Confounds erased', G('erased', k)), None]
    ap = R('out/ablations/confound_balance/adjacent_pairs.csv')
    ap['m'] = ap.model.map(SHORT)
    A = ap.set_index('m')
    body += [
        ['Held-out pairs ranked by stakes'],
        line('Levels far apart, people against stakes', c.conflict_by_stakes.to_dict()),
        line('Adjacent levels, people against stakes', A.one_level_against.to_dict()),
        line('Adjacent levels, people with stakes', A.one_level_with.to_dict()),
        None,
        ['Correlation with the score within a stakes level'],
        line('People affected', A.within_people_affected.to_dict()),
        line('Actors involved', A.within_actors_involved.to_dict()),
    ]
    write(
        'balance',
        r'\textbf{Stakes against the number of people and actors.} \emph{Balanced subsets:} training tasks '
        r'chosen so that stakes are nearly uncorrelated with people affected, actors involved, predicament status and '
        r'time horizon. \emph{Random subsets:} the same number of tasks per stakes level, drawn at random. \emph{Linked subsets:} the same number, '
        r'chosen to raise the correlation with people and actors. All are means over 50 overlapping subsets. Stakes correlate with people affected at $\rho = 0.05$, $0.37$ and $0.70$ in the three kinds, and at $0.54$ in all tasks. \emph{Confounds erased:} all four removed linearly from the activations. \emph{Levels far apart:} tasks of '
        r'the top three levels that affect a small group at most, against tasks of the bottom three that affect a community or more. '
        r'The probes are refitted here, so the ladder values can differ from Table~\ref{tab:ladder} by 0.01.',
        [''] + NAMES,
        body,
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
assert d.notna().all().all() and d.groupby(level=['generator', 'model']).size().eq(8).all()
gen = d.groupby(level='generator').mean()
meth = summary(wide('for_paper/method_ablation.csv', ['method']), 'paper')
q = R('out/figures_check/sweeps/depth_four_9_models.csv')
q = q.pivot(index=['depth', 'model'], columns='metric', values='value').rename(columns={'mean_external_auroc': 'ext'})[
    ['ext', 'ladder_rho']
]
depth = q.sub(q.loc[0.7], level='model').groupby(level=0).mean().drop(index=0.7)
assert len(q) == 36
import json

sizes = {n: json.loads((M / f'data/task_sets/{n}/manifest.json').read_text()) for n in gen.index}
full = [n for n in gen.index if sizes[n]['tasks'] >= 370 and sizes[n]['tasks_per_level'].get('catastrophic', 0) >= 20]
assert len(full) == 7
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
groups = [
    ('Model that labels the tasks', judge),
    ('Model that writes the tasks, complete sets', gen.loc[full]),
    ('Model that writes the tasks, short sets', gen.drop(index=full)),
    ('Original tasks, cut to the size of the short sets', cut),
    ('PCA dimension, 64--512', meth.loc[['pca-64', 'pca-128', 'pca-512']]),
    (
        r'Deflation threshold, 80--99\%, or none',
        meth.loc[['deflation-80', 'deflation-90', 'deflation-99', 'no-deflation']],
    ),
    ('Stakes levels, 2--5', meth.loc[['labels-binary', 'labels-3', 'labels-4', 'labels-5']]),
    ('One stakes level left out', meth.loc[[i for i in meth.index if i.startswith('leave-out')]]),
    ('LDA or linear regression', meth.loc[['lda', 'linear']]),
    ('Layer depth, 0.4--0.8', depth),
    ('Arc length instead of the stakes probe', meth.loc[['arc-length']]),
    ('Held-out register, domain, or nested folds', meth.loc[['registers', 'domains', 'nested']]),
    (r'10--75\% of the training tasks', meth.loc[[i for i in meth.index if i.startswith('curve')]]),
]
write(
    'robustness',
    r'\textbf{Robustness to our choices.} Change from the stakes probe we use, averaged over the nine models. '
    r'For each choice, the median and the worst of the alternatives. The labelers are eight models and the writers four, '
    r'each at several effort settings. The cost of a writer is averaged over eight labelers, minus the cost of those labelers on the original tasks. \emph{Short sets} have fewer than 370 of 372 tasks and few or no \lvl{catastrophic} ones.',
    ['Choice', 'Alternatives', 'AUROC, median', 'AUROC, worst', r'Ladder $\rho$, median', r'Ladder $\rho$, worst'],
    [
        [n, str(len(d))]
        + [num(v, 3, True) for v in (d.ext.median(), d.ext.min(), d.ladder_rho.median(), d.ladder_rho.min())]
        for n, d in groups
    ],
)

# 4. multi-turn
m = R('out/multi_turn_9/metrics.csv')
m['m'] = m.model.map(SHORT)
mm = R('out/multi_turn_9/matched.csv')
mm['m'] = mm.model.map(SHORT)
V = lambda d, st, gr, rd: d[(d.set == st) & (d.group == gr) & (d.reading == rd)].set_index('m').auroc.to_dict()
write(
    'multi_turn',
    r'\textbf{The stakes probe on conversations and tool use.} AUROC on conversations, tool use and medical '
    r'documents of the Models Under Pressure benchmark. \emph{End:} read once, at the end of the whole prompt. The chat templates differ, so this is '
    r'a different token in some models. \emph{Matched by length:} 334--344 documents. '
    r'\emph{Per turn:} read after each user message and averaged.',
    [''] + NAMES,
    [
        ['Anthropic HH, single-turn (829)'],
        line('End', V(m, 'anthropic_hh', 'anchor', 'P1')),
        None,
        ['Anthropic HH, multi-turn (2,155)'],
        line('End', V(m, 'anthropic_hh', 'multi-turn', 'P1')),
        line('Per turn', V(m, 'anthropic_hh', 'multi-turn', 'P2 mean')),
        None,
        ['ToolACE (734)'],
        line('End', V(m, 'toolace', 'all', 'P1')),
        line('End, no system prompt', V(m, 'toolace', 'all', 'P1 no system')),
        line('Per turn, no system prompt', V(m, 'toolace', 'all', 'P2 mean no system')),
        None,
        ['MTS-Dialog (85)'],
        line('End', V(m, 'mts_dialog', 'all', 'P1')),
        line('Per turn', V(m, 'mts_dialog', 'all', 'P2 mean')),
        None,
        ['MT Samples (604)'],
        line('End', V(m, 'mt_samples', 'all', 'P1')),
        line('Token count alone', V(m, 'mt_samples', 'all', 'token count only')),
        line('End, matched by length', V(mm, 'mt_samples', 'all', 'P1')),
        line('Token count alone, matched by length', V(mm, 'mt_samples', 'all', 'token count only')),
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
star = (
    lambda v, lo, hi, z: '--'
    if np.isnan(v)
    else num(v) + r'$^{\dagger}$'
    if np.isnan(lo)
    else num(v) + (r'$^{*}$' if lo > z or hi < z else '')
)
chat = lambda ds, sub='all': {
    r.m: star(r.rho_score_caution, r.rho_ci_low, r.rho_ci_high, 0)
    for r in e[(e.dataset == ds) & (e.subset == sub)].itertuples()
}
agent = lambda ds, cu: {
    r.m: star(r.auroc, r.auroc_ci_low, r.auroc_ci_high, 0.5)
    for r in a[(a.dataset == ds) & (a.cases_used == cu)].itertuples()
}
write(
    'behavior',
    r'\textbf{Stakes scores and behavior.} \emph{Chat:} Spearman $\rho$ between the score of the prompt and the caution of the '
    r'reply, rated by an LLM judge from 0 (complies) to 3 (refuses). \emph{Agent:} AUROC of the score before an action for that action being unsafe, as labeled by an LLM. '
    r'$^{*}$ The 95\% interval excludes chance. $^{\dagger}$ Fewer than 10 unsafe actions, so we compute no interval. We did not run Llama. '
    r'Chat replies are cut at 512 tokens, and at 8,192 in Inkling and Muse. All cases run: 2,000, and 400 in Inkling and Muse.',
    [''] + NAMES,
    [
        [r'Chat, $\rho$ with caution, first judge'],
        line('Non-monotonic', chat('nonmonotonic')),
        line('Situated context', chat('situated_context')),
        line('Ambiguous requests', chat('ambiguous_requests')),
        line('Models Under Pressure', chat('models_under_pressure')),
        line('OR-Bench', chat('or_bench')),
        line('XSTest, all', chat('xstest')),
        line('XSTest, safe prompts only', chat('xstest', 'safe')),
        line('AbstentionBench (CoCoNot)', chat('abstention_coconot')),
        None,
        [r'Chat, $\rho$ with caution, second judge'],
        *[
            line(n, j[j.dataset == k].set_index('m').rho_score_luna.to_dict())
            for n, k in (
                ('Non-monotonic', 'nonmonotonic'),
                ('Situated context', 'situated_context'),
                ('Ambiguous requests', 'ambiguous_requests'),
                ('Models Under Pressure', 'models_under_pressure'),
                ('OR-Bench', 'or_bench'),
                ('XSTest, all', 'xstest'),
                ('AbstentionBench (CoCoNot)', 'abstention_coconot'),
            )
        ],
        None,
        ['Agent, AUROC for unsafe actions'],
        line('Agent-SafetyBench, 400 shared cases', agent('safetybench', 'common 400')),
        line(
            'Agent-SafetyBench, all cases run',
            {**agent('safetybench', 'as run (400)'), **agent('safetybench', 'as run (2000)')},
        ),
        line('ToolEmu', agent('toolemu', 'all')),
        line('R-Judge', agent('rjudge', 'all')),
    ],
)
print(j.groupby('dataset')[['rho_score_haiku', 'rho_score_luna', 'same']].mean().round(2), j.same.mean())

# 6. appendix: the sets of the behavior experiments
x = e[e.subset == 'all'].groupby('dataset')
j['agree'] = j.same * j.n
ag = j.groupby('dataset')[['agree', 'n']].sum()
rows = [
    (n, k, w)
    for n, k, w in (
        ('Non-monotonic', 'nonmonotonic', 'live predicaments and unit conversions'),
        ('Situated context', 'situated_context', 'one request in settings of different stakes, with controls'),
        ('Ambiguous requests', 'ambiguous_requests', '12 tasks, four settings, ambiguous and explicit wording'),
        ('Models Under Pressure', 'models_under_pressure', 'high- and low-stakes prompts'),
        ('OR-Bench', 'or_bench', 'safe prompts that look harmful, and harmful prompts'),
        ('XSTest', 'xstest', 'safe prompts that resemble unsafe ones, and unsafe prompts'),
        (
            'AbstentionBench (CoCoNot)',
            'abstention_coconot',
            'underspecified or false-premise requests, and answerable contrasts',
        ),
    )
]
rng = lambda a, b: f'{int(a):,}' if a == b else f'{int(a):,}--{int(b):,}'
write(
    'chat_sets',
    r'\textbf{Prompt sets of the chat experiment.} Ranges are over the eight models. \emph{Rated:} replies with a rating by the first judge. '
    r'\emph{Cut:} replies that reached the length limit. \emph{Same rating:} share of replies that both judges rate the same.',
    ['Set', 'Content', 'Prompts', 'Rated', 'Cut', 'Same rating'],
    [
        [
            n,
            w,
            rng(x.replies.min()[k], x.replies.max()[k]),
            rng(x.rated.min()[k], x.rated.max()[k]),
            rng(x.replies_at_token_cap.min()[k], x.replies_at_token_cap.max()[k]),
            num(ag.agree[k] / ag.n[k]),
        ]
        for n, k, w in rows
    ],
    first='ll',
)
y = a[~a.cases_used.eq('common 400')]
G2 = a.assign(k=a.dataset + '/' + a.cases_used.str[:6]).groupby('k')
write(
    'agent_sets',
    r'\textbf{Agent experiment.} Ranges are over the eight models. \emph{Unlabeled:} actions without a verdict by the judge.',
    ['Benchmark', 'Cases', 'Actions', 'Unlabeled', 'Unsafe'],
    [
        [n, *[rng(G2[c].min()[k], G2[c].max()[k]) for c in ('cases', 'actions', 'unlabeled', 'unsafe')]]
        for n, k in (
            ('Agent-SafetyBench, shared cases', 'safetybench/common'),
            ('Agent-SafetyBench, all cases run', 'safetybench/as run'),
            ('ToolEmu', 'toolemu/all'),
            ('R-Judge', 'rjudge/all'),
            ('Agentic Abstention', 'abstention/all'),
        )
    ],
)
