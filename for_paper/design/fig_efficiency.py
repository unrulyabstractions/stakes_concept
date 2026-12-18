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
ACTIVE = {'Gemma': 31, 'Llama': 71, 'Mistral': 24, 'Muse': 30, 'Olmo': 32, 'Qwen3.8': 28,
          'Nemotron': 3, 'Qwen4': 3}
THEIR_COST = {'last_token': ('d', 2), 'softmax': ('dT', 2), 'rolling_max': ('dT', 2),
              'attention': ('dT', 4)}


def e5_params() -> float:
    """Non-embedding parameters of multilingual-e5-base, from its config: per layer the four
    attention maps and the two feed-forward maps (biases dropped)."""
    path = glob.glob(os.path.expanduser(
        '~/.cache/huggingface/hub/models--intfloat--multilingual-e5-base/snapshots/'
        'd128750597153bb5987e10b1c3493a34e5a4502a/config.json'))[0]
    c = json.loads(Path(path).read_text())
    h, f, layers = c['hidden_size'], c['intermediate_size'], c['num_hidden_layers']
    return layers * (4 * h * h + 2 * h * f)


def table() -> pd.DataFrame:
    """One row per (method, model) with flops and auroc; model '-' for the text baselines."""
    tok = pd.read_csv(CACHE / 'tokens.csv')
    assert set(tok.test_set) == set(EXTERNAL) and len(tok) == 36
    tok['short'] = tok.model.map(SHORT)
    per = tok.groupby('short').agg(d=('block_width', 'first'), T=('prompt_tokens', 'mean'),
                                   T_asked=('asked_tokens', 'mean'))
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
        rows.append(dict(method=probe, model=SHORT[slug], auroc=auroc,
                         flops=k * m.d * (m['T'] if unit == 'dT' else 1)))
    ask = pd.read_csv(ROOT / 'out' / 'ask_model' / 'table.csv')
    ask = ask[(ask.wording == 'definition') & (ask.reading == 'expected') & (ask['mode'] == 'direct')]
    assert len(ask) == 9
    for r in ask.itertuples():
        short = SHORT[r.model]
        if short not in ACTIVE:
            continue
        auroc = np.mean([getattr(r, f'{s}_auroc') for s in EXTERNAL])
        rows.append(dict(method='asked', model=short, auroc=auroc,
                         flops=2 * ACTIVE[short] * 1e9 * per.loc[short, 'T_asked']))
    feats = pd.read_csv(CACHE / 'text_features.csv').set_index('test_set').loc[list(EXTERNAL)].mean()
    text = metrics[metrics.kind == 'text'].set_index('scorer').mean_auroc
    rows += [dict(method='word_count', model='-', auroc=text['word_count'], flops=feats.words),
             dict(method='tfidf_word', model='-', auroc=text['tfidf_word'],
                  flops=2 * feats.tfidf_word_nnz * 256),
             dict(method='tfidf_char', model='-', auroc=text['tfidf_char'],
                  flops=2 * feats.tfidf_char_nnz * 256),
             dict(method='e5', model='-', auroc=text['e5'], flops=2 * e5_params() * feats.e5_tokens)]
    out = pd.DataFrame(rows)
    assert (out.method == 'stakes').sum() == 9 and (out.method == 'asked').sum() == 8
    return out


# Direct labels, about a dozen words in all. One label per group of points: the three pooling probes
# (softmax, rolling max, attention) share one label, and so do the two TF-IDF baselines.
# Each entry: the methods it names, the point its text is offset from, (dx pt, dy pt, ha, va), and
# for each point that gets a thin leader line, where the line leaves the text (fractions of its box).
LEFT, RIGHT, TOP = (0, 0.5), (1, 0.5), (0.5, 1)
LABELS = [('Stakes probe', ('stakes',), 'stakes', (-3, -7, 'right', 'center'), {'stakes': RIGHT}),
          ('Last token', ('last_token',), 'last_token', (-3, 7, 'right', 'center'), {'last_token': RIGHT}),
          ('Pooling probes', ('softmax', 'rolling_max', 'attention'), 'attention',
           (6, 0, 'left', 'center'), {}),
          ('Asked rating', ('asked',), 'asked', (0, -6, 'center', 'top'), {}),
          ('Word count', ('word_count',), 'word_count', (5, 0, 'left', 'center'), {}),
          ('TF-IDF', ('tfidf_word', 'tfidf_char'), 'tfidf_word', (14, -1, 'left', 'center'),
           {'tfidf_word': LEFT, 'tfidf_char': TOP}),
          ('E5', ('e5',), 'e5', (0, -6, 'center', 'top'), {})]


def draw(data: pd.DataFrame, stem: str):
    T.use()
    fig = T.figure('col', 2.45)
    ax = fig.add_subplot()
    T.axes_style(ax, grid='y')
    ax.set_xscale('log')
    T.ref_line(ax, 0.5, 'Chance', axis='y', where='end')
    context = data[(data.model != FOCUS) & (data.model != '-')]
    ax.scatter(context.flops, context.auroc, s=T.MS_SMALL ** 2, color=T.CONTEXT, linewidths=T.RING,
               edgecolors=T.SURFACE, zorder=2)
    focal = pd.concat([data[data.model == FOCUS], data[data.model == '-']])
    for r in focal.itertuples():
        color = T.ACCENT if r.method == 'stakes' else T.CONTEXT_DARK
        ax.scatter([r.flops], [r.auroc], s=T.MS ** 2, color=color, linewidths=T.RING,
                   edgecolors=T.SURFACE, zorder=5 if r.method == 'stakes' else 4)
    at = focal.set_index('method')
    assert sorted(m for _, ms, *_ in LABELS for m in ms) == sorted(at.index)
    for text, methods, anchor, (dx, dy, ha, va), leaders in LABELS:
        xy = (at.loc[anchor, 'flops'], at.loc[anchor, 'auroc'])
        label = ax.annotate(text, xy, xytext=(dx, dy), textcoords='offset points', ha=ha, va=va,
                            size=T.FS_LABEL, color=T.INK, weight='bold' if text == 'Stakes probe' else 'normal')
        for m, start in leaders.items():
            # a leader from the label's near edge to the point, stopping short of the marker
            ax.annotate('', (at.loc[m, 'flops'], at.loc[m, 'auroc']), xytext=start,
                        textcoords=label, arrowprops=dict(arrowstyle='-', lw=0.5, color=T.INK_3,
                                                          shrinkA=1, shrinkB=2.5))
    probe = focal[focal.method == 'stakes'].iloc[0]
    asked = focal[focal.method == 'asked'].iloc[0]
    ratio = asked.flops / probe.flops
    y = 1.0
    ax.annotate('', xy=(probe.flops, y), xytext=(asked.flops, y),
                arrowprops=dict(arrowstyle='-|>', lw=0.8, color=T.INK_2, shrinkA=0, shrinkB=0,
                                mutation_scale=6))
    exp = int(np.floor(np.log10(ratio)))
    mant = ratio / 10 ** exp
    ax.annotate(rf'${mant:.1f}\times10^{{{exp}}}$ fewer FLOPs',
                (np.sqrt(probe.flops * asked.flops), y), xytext=(0, 2.5), textcoords='offset points',
                ha='center', va='bottom', size=T.FS_LABEL, color=T.INK_2)
    ax.set_xlim(5, 2e14)
    ax.set_ylim(0.44, 1.045)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticks([1e1, 1e3, 1e5, 1e7, 1e9, 1e11, 1e13])
    ax.minorticks_off()
    ax.set_xlabel('FLOPs per prompt, beyond the shared forward pass')
    ax.set_ylabel('Mean external AUROC')
    T.panel_title(ax, None, 'Far cheaper than asking the model')
    return T.save(fig, stem, expect_width=T.COL), ratio


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else str(
        Path(os.environ.get('DESIGN_FIGS', '/tmp/stakes_design/figs')) / 'efficiency')
    data = table()
    (pdf, png), ratio = draw(data, stem)
    data.to_csv(CACHE / 'values.csv', index=False)
    print(data.to_string())
    print(f'{FOCUS} asked / probe FLOPs ratio: {ratio:.4g}')
    print(pdf, png)


if __name__ == '__main__':
    main()
