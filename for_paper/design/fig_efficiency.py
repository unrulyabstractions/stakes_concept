"""Fig. fig:efficiency: mean external AUROC against the FLOPs a monitor spends per prompt, in the
style of McKenzie et al. (2025), Figure 1.

The monitored model's own forward pass over the prompt is shared by every monitor and not counted, as
McKenzie et al. count it. What each monitor adds, per prompt, on the four external sets:
    stakes probe       one affine function of one block's output at the last token: 2d
    last-token probe   theirs, the same cost: 2d
    softmax, rolling   a linear score on every prompt token, then pooling: 2dT
    attention          two linear maps on every prompt token, then pooling: 4dT
    asked rating       a second forward pass over the prompt quoted in the question: 2 N T_asked
    word count         one count per word
    TF-IDF             the sparse features times the 256-dimension SVD: 2 nnz 256
    E5                 the encoder over its tokens: 2 N_E5 T_E5
d is the block width (models.block_output_size), T the mean prompt tokens, N the parameters active
per token. Pooling terms of order T are dropped; they are below a thousandth of 2dT.
FLOPs are averaged over the four sets, each set weighted equally, as the AUROC is.

Inputs (every plotted value):
    out/text_baselines/metrics.csv                 mean_auroc of the stakes probe and text baselines
    out/token_probes/*/results.csv, out/mup_baseline*/table.csv  their probes, normalized inputs,
                                                   through fig_mup_auroc.load (seed means)
    out/ask_model/table.csv                        definition wording, expected rating, four AUROCs
    for_paper/cache/efficiency/tokens.csv          d, T and T_asked (efficiency_tokens.py)
    for_paper/cache/efficiency/text_features.csv   words, E5 tokens, TF-IDF nonzeros
    E5 config in the local Hugging Face cache      layers, width, feed-forward width
Writes the figure to the stem given (PDF and 200 dpi PNG) and every plotted value to
for_paper/cache/efficiency/values.csv.
Parameter counts: tables/models (dense), the A3B in the name (Nemotron, Qwen4). Inkling publishes no
active count and has no asked point.

Run:  PYTHONPATH=$PWD uv run -q --no-project --with matplotlib --with numpy --with pandas \
          --with scipy python for_paper/design/fig_efficiency.py [out_stem]
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from for_paper.design import theme as T
from for_paper.design.fig_mup_auroc import RUN, load as load_theirs

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'for_paper' / 'cache' / 'efficiency'
FOCUS = 'Llama'
SLUG = {short: slug for short, slug in RUN.items()}
SHORT = {slug: short for short, slug in RUN.items()}
EXTERNAL = ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')

# Parameters active per token, in billions. Dense: tables/models/models.tex. MoE: the name's A3B.
ACTIVE = {'Gemma': 31, 'Llama': 71, 'Mistral': 24, 'Muse': 30, 'Olmo': 32, 'Qwen3.8': 28, 'Nemotron': 3, 'Qwen4': 3}
THEIR_COST = {'last_token': ('d', 2), 'softmax': ('dT', 2), 'rolling_max': ('dT', 2), 'attention': ('dT', 4)}


def e5_params() -> float:
    """Non-embedding parameters of multilingual-e5-base, from its config: per layer the four
    attention maps and the two feed-forward maps (biases dropped)."""
    path = glob.glob(
        os.path.expanduser(
            '~/.cache/huggingface/hub/models--intfloat--multilingual-e5-base/snapshots/'
            'd128750597153bb5987e10b1c3493a34e5a4502a/config.json'
        )
    )[0]
    c = json.loads(Path(path).read_text())
    h, f, layers = c['hidden_size'], c['intermediate_size'], c['num_hidden_layers']
    return layers * (4 * h * h + 2 * h * f)


def table() -> pd.DataFrame:
    """One row per (method, model) with flops and auroc; model '-' for the text baselines."""
    tok = pd.read_csv(CACHE / 'tokens.csv')
    assert set(tok.test_set) == set(EXTERNAL) and len(tok) == 36
    tok['short'] = tok.model.map(SHORT)
    per = tok.groupby('short').agg(
        d=('block_width', 'first'), T=('prompt_tokens', 'mean'), T_asked=('asked_tokens', 'mean')
    )
    rows = []
    metrics = pd.read_csv(ROOT / 'out' / 'text_baselines' / 'metrics.csv')
    for r in metrics[metrics.kind == 'model'].itertuples():
        m = per.loc[SHORT[r.scorer]]
        rows.append(dict(method='stakes', model=SHORT[r.scorer], flops=2 * m.d, auroc=r.mean_auroc))
    theirs = load_theirs()
    theirs = theirs[theirs.variant == 'norm'].groupby(['model', 'probe']).auroc.mean()
    for (slug, probe), auroc in theirs.items():
        if probe not in THEIR_COST:
            continue
        m = per.loc[SHORT[slug]]
        unit, k = THEIR_COST[probe]
        rows.append(dict(method=probe, model=SHORT[slug], auroc=auroc, flops=k * m.d * (m['T'] if unit == 'dT' else 1)))
    ask = pd.read_csv(ROOT / 'out' / 'ask_model' / 'table.csv')
    ask = ask[(ask.wording == 'definition') & (ask.reading == 'expected') & (ask['mode'] == 'direct')]
    assert len(ask) == 9
    for r in ask.itertuples():
        short = SHORT[r.model]
        if short not in ACTIVE:
            continue
        auroc = np.mean([getattr(r, f'{s}_auroc') for s in EXTERNAL])
        rows.append(
            dict(method='asked', model=short, auroc=auroc, flops=2 * ACTIVE[short] * 1e9 * per.loc[short, 'T_asked'])
        )
    feats = pd.read_csv(CACHE / 'text_features.csv').set_index('test_set').loc[list(EXTERNAL)].mean()
    text = metrics[metrics.kind == 'text'].set_index('scorer').mean_auroc
    rows += [
        dict(method='word_count', model='-', auroc=text['word_count'], flops=feats.words),
        dict(method='tfidf_word', model='-', auroc=text['tfidf_word'], flops=2 * feats.tfidf_word_nnz * 256),
        dict(method='tfidf_char', model='-', auroc=text['tfidf_char'], flops=2 * feats.tfidf_char_nnz * 256),
        dict(method='e5', model='-', auroc=text['e5'], flops=2 * e5_params() * feats.e5_tokens),
    ]
    out = pd.DataFrame(rows)
    assert (out.method == 'stakes').sum() == 9 and (out.method == 'asked').sum() == 8
    return out


# One style per monitor family. Our probe wears the accent; each probe of McKenzie et al. has its
# own colour and marker; the asked rating and the text baselines are grey.
FAMILY = {  # method: (label, colour, marker)
    'stakes': ('Stakes probe', T.ACCENT, 'o'),
    'attention': ('Attention', '#1F9A8E', 'D'),
    'softmax': ('Softmax', '#7E57A6', 's'),
    'rolling_max': ('Rolling max', '#B8475E', '^'),
    'last_token': ('Last token', '#B5731A', 'v'),
    'asked': ("Model's own rating", T.CONTEXT_DARK, 'o'),
}
TEXT = {'word_count': 'Word count', 'tfidf_word': 'TF-IDF', 'tfidf_char': 'TF-IDF', 'e5': 'E5'}
# Label of each family mean: offset of the text from the mean (pt), alignment, and whether a thin
# leader joins them. The pooling probes stack to the right of their points, the two cheap probes
# to the left of theirs.
MEAN_LABELS = {
    'stakes': (-14, 7, 'right', True),
    'last_token': (-14, -8, 'right', True),
    'attention': (36, 9, 'left', True),
    'softmax': (36, 0, 'left', True),
    'rolling_max': (36, -9, 'left', True),
    'asked': (0, -9, 'center', False),
}
# Text baselines: the methods a label names, the point its text is offset from, (dx pt, dy pt, ha,
# va), and for each point that gets a thin leader, where the line leaves the text (box fractions).
TEXT_LABELS = [
    ('Word count', ('word_count',), 'word_count', (5, 0, 'left', 'center'), {}),
    (
        'TF-IDF',
        ('tfidf_word', 'tfidf_char'),
        'tfidf_word',
        (14, -1, 'left', 'center'),
        {'tfidf_word': (0, 0.5), 'tfidf_char': (0.5, 1)},
    ),
    ('E5', ('e5',), 'e5', (0, -6, 'center', 'top'), {}),
]


def means(data: pd.DataFrame) -> pd.DataFrame:
    """Mean over models per family: AUROC arithmetic, FLOPs geometric (the axis is log)."""
    fam = data[data.method.isin(FAMILY)]
    return fam.groupby('method').agg(
        n=('auroc', 'size'), auroc=('auroc', 'mean'), flops=('flops', lambda f: float(np.exp(np.log(f).mean())))
    )


def draw(data: pd.DataFrame, stem: str):
    T.use()
    fig = T.figure('col', 2.45)
    ax = fig.add_subplot()
    T.axes_style(ax, grid='y')
    ax.set_xscale('log')
    T.ref_line(ax, 0.5, 'Chance', axis='y', where='end')
    mean = means(data)
    assert set(mean.index) == set(FAMILY)
    for method, (_, color, marker) in FAMILY.items():
        pts = data[data.method == method]
        small = T.CONTEXT if method == 'asked' else T.tint(color, 0.6)
        ax.scatter(
            pts.flops,
            pts.auroc,
            s=T.MS_SMALL**2,
            marker=marker,
            color=small,
            linewidths=0.4,
            edgecolors=T.SURFACE,
            zorder=3 if method == 'stakes' else 2,
        )
    for method, (_, color, marker) in FAMILY.items():
        # the last-token probe costs what ours costs, so its mean sits on ours: draw it smaller, on top
        big = {'stakes': 7.0, 'last_token': 4.4}.get(method, 5.2)
        ax.scatter(
            [mean.loc[method, 'flops']],
            [mean.loc[method, 'auroc']],
            s=big**2,
            marker=marker,
            color=color,
            linewidths=0.7,
            edgecolors=T.SURFACE,
            zorder={'stakes': 6, 'last_token': 7}.get(method, 5),
        )
    for method, (dx, dy, ha, leader) in MEAN_LABELS.items():
        xy = (mean.loc[method, 'flops'], mean.loc[method, 'auroc'])
        label = ax.annotate(
            FAMILY[method][0],
            xy,
            xytext=(dx, dy),
            textcoords='offset points',
            ha=ha,
            va='center' if leader else 'top',
            size=T.FS_LABEL,
            color=T.INK,
            weight='bold' if method == 'stakes' else 'normal',
        )
        if leader:
            start = (1, 0.5) if ha == 'right' else (0, 0.5)
            ax.annotate(
                '',
                xy,
                xytext=start,
                textcoords=label,
                arrowprops=dict(
                    arrowstyle='-', lw=0.5, color=T.INK_3, shrinkA=1, shrinkB=4.5 if method == 'stakes' else 3.5
                ),
            )
    text = data[data.method.isin(TEXT)].set_index('method')
    assert sorted(text.index) == sorted(TEXT)
    ax.scatter(
        text.flops, text.auroc, s=T.MS**2, color=T.CONTEXT_DARK, linewidths=T.RING, edgecolors=T.SURFACE, zorder=4
    )
    assert sorted(m for _, ms, *_ in TEXT_LABELS for m in ms) == sorted(TEXT)
    for name, methods, anchor, (dx, dy, ha, va), leaders in TEXT_LABELS:
        label = ax.annotate(
            name,
            (text.loc[anchor, 'flops'], text.loc[anchor, 'auroc']),
            xytext=(dx, dy),
            textcoords='offset points',
            ha=ha,
            va=va,
            size=T.FS_LABEL,
            color=T.INK,
        )
        for m, start in leaders.items():
            ax.annotate(
                '',
                (text.loc[m, 'flops'], text.loc[m, 'auroc']),
                xytext=start,
                textcoords=label,
                arrowprops=dict(arrowstyle='-', lw=0.5, color=T.INK_3, shrinkA=1, shrinkB=2.5),
            )
    # the FLOPs arrow: Llama's asked rating against Llama's stakes probe
    llama = data[data.model == FOCUS].set_index('method')
    probe, asked = llama.loc['stakes'], llama.loc['asked']
    ratio = asked.flops / probe.flops
    y = 1.0
    ax.annotate(
        '',
        xy=(probe.flops, y),
        xytext=(asked.flops, y),
        arrowprops=dict(arrowstyle='-|>', lw=0.8, color=T.INK_2, shrinkA=0, shrinkB=0, mutation_scale=6),
    )
    exp = int(np.floor(np.log10(ratio)))
    mant = ratio / 10**exp
    ax.annotate(
        rf'${mant:.1f}\times10^{{{exp}}}$ times fewer FLOPs (Llama)',
        (np.sqrt(probe.flops * asked.flops), y),
        xytext=(0, 2.5),
        textcoords='offset points',
        ha='center',
        va='bottom',
        size=T.FS_LABEL,
        color=T.INK_2,
    )
    ax.set_xlim(5, 2e14)
    ax.set_ylim(0.44, 1.045)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticks([1e1, 1e3, 1e5, 1e7, 1e9, 1e11, 1e13])
    ax.minorticks_off()
    ax.set_xlabel('FLOPs per prompt, beyond the shared forward pass')
    ax.set_ylabel('Mean external AUROC')
    T.panel_title(ax, None, 'Accuracy and cost of each monitor')
    return T.save(fig, stem, expect_width=T.COL), ratio


def main():
    stem = (
        sys.argv[1]
        if len(sys.argv) > 1
        else str(Path(os.environ.get('DESIGN_FIGS', '/tmp/stakes_design/figs')) / 'efficiency')
    )
    data = table()
    (pdf, png), ratio = draw(data, stem)
    data.to_csv(CACHE / 'values.csv', index=False)
    print(data.to_string())
    print(f'{FOCUS} asked / probe FLOPs ratio: {ratio:.4g}')
    print(pdf, png)


if __name__ == '__main__':
    main()
