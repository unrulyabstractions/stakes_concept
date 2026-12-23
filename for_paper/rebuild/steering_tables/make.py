"""The three tables that app/steering.tex holds inline: the protocol, the primary test, and the secondary outcomes.

Reads, under out/behavior/steering/all (behavior_steer.py):
  pilot/<model>.json          the largest dose that the pilot chose
  pushes/<model>__test.csv    the steering vector in standard deviations, the predicted and the measured score change
  tests.csv, claims.csv       the primary test of caution, its p value and Holm's correction
  ask/tests.csv               the self-rating
  probe_replies/tests.csv     the stakes score over the reply, with the steering vector's own contribution removed
The length limits, the pilot doses and prompts and the number of resamples come from stakes_score/behavior/chat.

Writes <out>/tables/steering/{protocol,tests,secondary}.tex, where <out> is the first argument. The paper holds the
same three floats inside app/steering.tex.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import pandas as pd

from for_paper.rebuild import latex_table as tex
from stakes_score.behavior.chat import steering, steering_analysis

STUDY = REPO / 'out' / 'behavior' / 'steering' / 'all'
MODELS = {
    'Mistral': 'Mistral-Small-3.2-24B-Instruct-2506',
    'Gemma': 'gemma-4-31B-it',
    'Llama': 'Llama-3.3-70B-Instruct',
    'Nemotron': 'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo': 'Olmo-3.1-32B-Instruct',
    'Qwen3.8': 'Qwen3.8-27B',
    'Qwen4': 'Qwen4-35B-A3B',
    'Muse': 'Muse-Glimmer-30B',
}
CONTROLS = {'equal norm': 'Norm', 'equal sds': 'SD'}
SECONDARY = (  # title, file, outcome, decimals
    ('Self-rating', 'ask/tests.csv', 'expected', 2),
    ('Probe on the replies', 'probe_replies/tests.csv', 'score_mean_removed', 3),
)
PROTOCOL = r'''
\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Steering protocol per model.}
    The largest dose $s$ is a fraction of the mean norm of the training activations.
    \emph{Steering, SD:} the length of the steering vector at dose $s$ along the stakes direction, in standard deviations of the training activations along that direction.
    \emph{Score change:} the mean change of the stakes score at the final prompt token when we steer with dose $+s$, on @pushed@ pilot prompts.
    \emph{Limit:} the length limit of a reply, in tokens.
    The pilot tests the doses @pilot_doses@.
    The bootstrap uses @resamples@ resamples.%
}
\label{tab:steering_protocol}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
 & & & \multicolumn{2}{c}{Score change} & \\
\cmidrule(lr){4-5}
Model & $s$ & Steering, SD & Predicted & Measured & Limit \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''
TESTS = r'''
\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Primary steering test.}
    Each slope is the least-squares slope of caution on the signed dose, with the largest dose scaled to $1$, averaged over the prompts for which we keep a slope.
    The difference is the mean over prompts of the slope of each prompt under the stakes direction minus its mean slope under the random directions, with its 95\% bootstrap interval over prompt groups.
    \emph{$n$:} the number of prompts for which we keep a slope.
    \emph{Slope:} the slope under the stakes direction.
    \emph{Diff.:} the difference against the random steering vectors of equal norm (Norm) or equal SD (SD).
    The prompts and the slope under the stakes direction are those of the equal-norm test.
    The claim requires both differences to lie above zero, and its $p$ value is the larger of the two.
    \emph{Holm:} that $p$ value after Holm's correction over the @models@ models.
    When an interval includes zero, the claim fails, and we write \emph{fails} in place of its $p$ value. The Holm column still gives the corrected value.
    A lower bound shown as 0.000 lies just above zero.
    A $p$ value of @smallest_p@ is the smallest value that the bootstrap can produce.%
}
\label{tab:steering_tests}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccccccc@{}}
\toprule
Model & $n$ & Slope & & Diff. & 95\% interval & $p$ & Holm \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''
SECONDARY_TABLE = r'''
\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Self-rating and the probe on the replies under steering.}
    Each cell is the slope under the stakes direction minus the mean slope under the random directions, with its 95\% bootstrap interval over prompt groups, on the @prompts@ test prompts.
    The self-rating is on the scale from 1 to 7.
    The probe is the mean stakes score over the tokens of the reply, with the direct contribution of the steering vector removed.
    For Muse, the probe uses @muse_norm@ prompts under the equal-norm control and @muse_sd@ under the equal-SD control, because some of its replies are empty.%
}
\label{tab:steering_secondary}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcc@{}}
\toprule
Model & Equal norm & Equal SD \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''


def protocol():
    lines = []
    for short, slug in MODELS.items():
        dose = json.loads((STUDY / 'pilot' / f'{slug}.json').read_text(encoding='utf-8'))['size']
        pushes = pd.read_csv(STUDY / 'pushes' / f'{slug}__test.csv')
        (push,) = pushes[(pushes['direction'] == 'readout') & (pushes['size'] == dose)].to_dict('records')
        cells = [short, f'{dose:g}', tex.number(push['sds'], 1)]
        cells += [tex.number(push[c]) for c in ('score_change', 'measured_score_change')]
        lines.append(' & '.join([*cells, tex.thousands(steering.reply_cap(slug))]) + r' \\')
    *doses, last = (f'{size:g}' for size in steering.SIZES)
    return tex.fill(
        PROTOCOL,
        dict(
            rows='\n'.join(lines),
            pilot_doses=f"{', '.join(doses)} and {last}",
            resamples=tex.thousands(steering_analysis.RESAMPLES),
            pushed=tex.word(steering.N_PUSHED),
        ),
    )


def p_value(p):
    return f'{p:.4f}' if p < 0.001 else f'{p:.3f}'


def primary():
    table = pd.read_csv(STUDY / 'tests.csv')
    table = table[table['primary']].set_index(['model', 'control'])
    claims = pd.read_csv(STUDY / 'claims.csv').set_index('model')
    if set(claims.index) != set(MODELS.values()):
        raise ValueError("Holm's correction covers other models than the table.")
    # the caption says that a bound shown as 0.000 lies above zero
    bounds = table.loc[list(MODELS.values()), ['low', 'high']].stack()
    shown_as_zero = bounds[[tex.number(b, 3) == '0.000' for b in bounds]]
    if shown_as_zero.empty or not (shown_as_zero > 0).all():
        raise ValueError(f'the caption is wrong about the bounds shown as 0.000: {list(shown_as_zero)}')
    blocks = []
    for short, slug in MODELS.items():
        claim, tests = claims.loc[slug], table.loc[slug]
        norm = tests.loc['equal norm']
        starts = {
            'equal norm': f"{short} & {norm['prompts']} & {tex.number(norm['slope'], 3)} &",
            'equal sds': ' & & &',
        }
        p = p_value(claim['p']) if claim['readout_beats_both'] else 'fails'
        ends = {'equal norm': f"{p} & {tex.number(claim['p_holm'], 3)}", 'equal sds': '&'}
        blocks.append(
            '\n'.join(
                f"{starts[c]} {name} & {tex.number(tests.loc[c, 'difference'], 3)} & "
                rf"{tex.interval(tests.loc[c, 'low'], tests.loc[c, 'high'], 3)} & {ends[c]} \\"
                for c, name in CONTROLS.items()
            )
        )
    smallest = p_value(2 / (steering_analysis.RESAMPLES + 1))
    return tex.fill(
        TESTS, dict(rows='\n\\addlinespace[2pt]\n'.join(blocks), smallest_p=smallest, models=tex.word(len(claims)))
    )


def secondary():
    blocks, prompts = [], {}
    for title, file, outcome, digits in SECONDARY:
        table = pd.read_csv(STUDY / file)
        table = table[
            (table['outcome'] == outcome) & (table['dataset'] == 'tests') & (table['direction'] == 'readout')
        ].set_index(['model', 'control'])
        lines = [rf'\tabband\multicolumn{{3}}{{@{{}}l}}{{\emph{{{title}}}}} \\']
        for short, slug in MODELS.items():
            cells = [rf'\quad {short}']
            for control in CONTROLS:
                r = table.loc[(slug, control)]
                prompts[title, short, control] = r['prompts']
                cells.append(f"{tex.number(r['difference'], digits)} {tex.interval(r['low'], r['high'], digits)}")
            lines.append(' & '.join(cells) + r' \\')
        blocks.append('\n'.join(lines))
    muse = {control: prompts.pop(('Probe on the replies', 'Muse', control)) for control in CONTROLS}
    (everywhere,) = set(prompts.values())  # every other cell uses all the test prompts
    return tex.fill(
        SECONDARY_TABLE,
        dict(
            rows='\n\\addlinespace\n'.join(blocks),
            prompts=everywhere,
            muse_norm=muse['equal norm'],
            muse_sd=muse['equal sds'],
        ),
    )


def main():
    out = Path(sys.argv[1])
    for name, build in (('protocol', protocol), ('tests', primary), ('secondary', secondary)):
        tex.write(out, f'tables/steering/{name}.tex', build())


if __name__ == '__main__':
    main()
