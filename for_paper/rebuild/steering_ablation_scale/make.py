"""Two tables of app/steering.tex: removing the stakes direction, and steering across sizes and training stages.

Reads:
  out/behavior/ablation/report_prompt_groups.csv  the effect of each removal (behavior_ablate.py report)
  out/steer_scale/summary.csv, by_dose.csv  the slopes, the digit mass and the directions of each model
                                            (scripts/steer_scale_analysis.py)
  out/behavior/steering_scale/all/test      the replies of the scale study, for their length limit

Writes <out>/tables/steering/{ablation,scale}.tex, where <out> is the first argument.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import pandas as pd

from for_paper.rebuild import latex_table as tex

ABLATION = REPO / 'out' / 'behavior' / 'ablation' / 'report_prompt_groups.csv'
SCALE = REPO / 'out' / 'steer_scale'
REPLIES = REPO / 'out' / 'behavior' / 'steering_scale' / 'all' / 'test'
WORDS = ('zero', 'one', 'two', 'three', 'four', 'five')
ABLATED = {'Mistral': 'Mistral-Small-3.2-24B-Instruct-2506', 'Gemma': 'gemma-4-31B-it', 'Qwen3.8': 'Qwen3.8-27B'}
OUTCOMES = {'Self-rating': 'expected', 'Caution': 'caution'}
SCALED = {  # block -> (how the caption names one of its models, {row: model})
    'Qwen3.5 sizes': (
        lambda row: f'the Qwen3.5 {row} model',
        {size: f'Qwen3.5-{size}' for size in ('0.8B', '2B', '4B', '9B', '27B')},
    ),
    'Olmo 3 and Olmo 3.1 32B stages': (
        lambda row: f'the Olmo {row.lower()} checkpoint',
        {
            'Pretraining': 'Olmo-3-1125-32B-stage1-step656000',
            'Midtraining': 'Olmo-3-1125-32B-stage2-ingredient1-2-step23842',
            'Base': 'Olmo-3-1125-32B',
            'SFT': 'Olmo-3.1-32B-Instruct-SFT',
            'DPO': 'Olmo-3.1-32B-Instruct-DPO',
            'Instruct': 'Olmo-3.1-32B-Instruct',
            'Think': 'Olmo-3.1-32B-Think',
        },
    ),
}
ABLATION_TABLE = r'''
\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Removing the stakes direction.}
    The effect is the mean over prompts of the outcome with the direction removed minus the outcome with nothing removed, with its 95\% bootstrap interval over prompt groups.
    A reply without a caution rating is left out of the effect of its own condition only.
    \emph{None:} the outcome with nothing removed.
    \emph{Stakes:} the effect of removing the stakes direction.
    \emph{Random:} the effects of removing each of the @randoms@ random directions, one per line.
    \emph{Minus random:} the effect of removing the stakes direction minus the mean effect of removing a random direction.
    The self-rating is on the scale from 1 to 7, and caution from 0 to 3.
    The stakes direction is the variant of Appendix~\ref{app:steering_protocol}.%
}
\label{tab:steering_ablation}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Model & None & Stakes & Random & Minus random \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''
SCALE_TABLE = r'''
\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Steering across Qwen3.5 sizes and training stages of Olmo 3 32B and Olmo 3.1 32B.}
    Each cell is the slope under the stakes direction minus the mean slope under the @randoms@ equal-norm random directions, with its 95\% bootstrap interval over prompt groups, on the @prompts@ test prompts.
    The largest dose $s$ is @doses@.
    \emph{Mass:} the probability that the model assigns to the digits 1 to 7 at its first answer token.
    We write \emph{unreadable} in place of a rating when this mass is far below 1.
    \emph{Probe:} the mean stakes score over the tokens of the reply, with the direct contribution of the steering vector removed.
    The replies end at @limit@ tokens.
    The Pretraining row uses the checkpoint after @step@ training steps.
    A lower bound shown as 0.000 lies above zero.
    The stakes direction is the variant of Appendix~\ref{app:steering_protocol}.%
}
\label{tab:steering_scale}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccc@{}}
\toprule
Model & Mass & Self-rating & Probe \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''


def band(columns, title):
    return rf'\tabband\multicolumn{{{columns}}}{{@{{}}l}}{{\emph{{{title}}}}} \\'


def ablation():
    table = pd.read_csv(ABLATION)
    table = table[table['part'] == 'all'].set_index(['outcome', 'model', 'direction']).sort_index()
    randoms = sorted(d for d in table.index.unique('direction') if d.startswith('random_'))
    first, second = randoms  # one per line, and each model has two lines
    blocks = []
    for title, outcome in OUTCOMES.items():
        lines = [band(5, title)]
        for short, slug in ABLATED.items():
            removed = table.loc[(outcome, slug)]
            stakes, random = removed.loc['readout'], removed['effect']
            top = [short, tex.number(stakes['unablated'])]
            top += [tex.number(x, 3) for x in (stakes['effect'], random[first], stakes['vs_random'])]
            under = tex.interval(stakes['low'], stakes['high'], 3)
            against = tex.interval(stakes['vs_low'], stakes['vs_high'], 3)
            lines += [' & '.join(top) + r' \\', rf' & & {under} & {tex.number(random[second], 3)} & {against} \\']
        blocks.append('\n'.join(lines))
    return tex.fill(ABLATION_TABLE, dict(rows='\n\\addlinespace\n'.join(blocks), randoms=WORDS[len(randoms)]))


def slope(r, missing):
    """The slope difference with its interval, or the word `missing` where the model gives no valid reading."""
    if not r['valid']:
        return missing
    assert round(r['low'], 3) != 0 or r['low'] > 0, r  # the caption: a lower bound shown as 0.000 lies above zero
    return f"{tex.number(r['difference'], 3)} {tex.interval(r['low'], r['high'], 3)}"


def dose_text(doses):
    """The dose of most models, and the models with another dose."""
    usual = pd.Series(doses).mode().item()
    others = [f'{dose:g} in {name}' for name, dose in doses.items() if dose != usual]
    return f"{usual:g}, except {' and '.join(others)}"


def reply_limit(models):
    """The length limit of the replies, in tokens: the longest reply of every model reaches it."""
    longest = {
        max(
            json.loads(line)['n_tokens']
            for file in REPLIES.glob(f'*/{model}/responses/*.jsonl')
            for line in file.read_text(encoding='utf-8').splitlines()
        )
        for model in models
    }
    (limit,) = longest
    return limit


def scale():
    table = pd.read_csv(SCALE / 'summary.csv')
    table = table[(table['source'] == 'scale') & (table['control'] == 'equal norm')].set_index(['model', 'outcome'])
    blocks, doses, prompts = [], {}, set()
    for title, (describe, models) in SCALED.items():
        lines = [band(4, title)]
        for name, slug in models.items():
            rating, probe = table.loc[(slug, 'expected')], table.loc[(slug, 'score_mean_removed')]
            if rating['size'] != probe['size']:
                raise ValueError(f"{slug}: doses {rating['size']} and {probe['size']}")
            doses[describe(name)] = rating['size']
            prompts |= {r['prompts'] for r in (rating, probe) if r['prompts']}
            cells = [name, tex.number(rating['digit_mass']), slope(rating, 'unreadable'), slope(probe, 'no reply')]
            lines.append(' & '.join(cells) + r' \\')
        blocks.append('\n'.join(lines))
    slugs = [slug for _, models in SCALED.values() for slug in models.values()]
    steered = pd.read_csv(SCALE / 'by_dose.csv')
    steered = steered[steered['direction'].str.startswith('random_') & steered['model'].isin(slugs)]
    (randoms,) = set(steered.groupby('model')['direction'].nunique())
    (everywhere,) = prompts  # every cell uses all the test prompts
    return tex.fill(
        SCALE_TABLE,
        dict(
            rows='\n\\addlinespace\n'.join(blocks),
            randoms=WORDS[randoms],
            prompts=everywhere,
            doses=dose_text(doses),
            limit=reply_limit(slugs),
            step=tex.thousands(int(SCALED['Olmo 3 and Olmo 3.1 32B stages'][1]['Pretraining'].split('-step')[1])),
        ),
    )


def main():
    out = Path(sys.argv[1])
    for name, build in (('ablation', ablation), ('scale', scale)):
        tex.write(out, f'tables/steering/{name}.tex', build())


if __name__ == '__main__':
    main()
