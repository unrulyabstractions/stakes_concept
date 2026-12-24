"""Three tables of app/steering.tex: the protocol, the primary test, and the secondary outcomes.

    python for_paper/rebuild/steering_tables/make.py OUT [--partial] [--without-probe]

Reads, under the two roots of for_paper/steering_runs.py (behavior_steer.py):
  BASE/pilot/<model>.json     the largest dose that the pilot chose
  BASE/pushes/<model>__test.csv  the length of the equal-SD random vectors in standard deviations
and under STEERED:
  pushes/<model>__test.csv    the steering vector in standard deviations, the predicted and the measured score change
  tests.csv, claims.csv       the primary test of caution, its p value and Holm's correction
  ask/tests.csv               the self-rating
  probe_replies/tests.csv     the stakes score over the reply, with the steering vector's own contribution removed
The length limits, the pilot doses and prompts and the number of resamples come from stakes_score/behavior/chat.

Writes <out>/tables/steering/{protocol,tests,secondary}.tex, where <out> is the first argument. A model without its
analysis is an error; --partial leaves it out instead, for a look at the tables before every model is in. The probe on
the replies needs a run of its own (behavior_steer.py probe_replies); --without-probe builds the secondary table from
the self-rating alone, since the values of another direction may not stand beside it.
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import pandas as pd

from for_paper import steering_runs as runs
from for_paper.rebuild import latex_table as tex
from stakes_score.behavior.chat import steering, steering_analysis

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
RATING = ('Self-rating', 'ask/tests.csv', 'expected', 2)  # title, file, outcome, decimals
PROBE = ('Probe on the replies', 'probe_replies/tests.csv', 'score_mean_removed', 3)
PROTOCOL = r'''
\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Steering protocol per model.}
    The largest dose $s$ is a fraction of the mean norm of the training activations.
    \emph{Length, SD:} the length of a steering vector at dose $s$, in standard deviations of the training activations along its own direction, for the stakes direction and for the random directions of the equal-SD control.
    \emph{Score change:} the mean change of the stakes score at the final prompt token when we steer with dose $+s$, on @pushed@ pilot prompts.
    \emph{Limit:} the length limit of a reply, in tokens.
    The pilot tests the doses @pilot_doses@.
    The bootstrap uses @resamples@ resamples.%
}
\label{tab:steering_protocol}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & & \multicolumn{2}{c}{Length, SD} & \multicolumn{2}{c}{Score change} & \\
\cmidrule(lr){3-4} \cmidrule(lr){5-6}
Model & $s$ & Stakes & Control & Predicted & Measured & Limit \\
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
@notes@%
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
    \textbf{@title@}
    \emph{Slope:} the slope on the signed dose under the stakes direction, with the largest dose scaled to $1$, averaged over the @prompts@ test prompts.
    The other two columns give this slope minus the mean slope under the random directions of each control, with its 95\% bootstrap interval over prompt groups.
    The rating is on the scale from 1 to 7.@probe@%
}
\label{tab:steering_secondary}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccc@{}}
\toprule
Model & Slope & Equal norm & Equal SD \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''


def analysed(partial):
    """The rows of the tables: every model, or with `partial` those that the analysis holds."""
    claims = set(pd.read_csv(runs.STEERED / 'claims.csv')['model'])
    if claims - set(MODELS.values()) or not (partial or claims == set(MODELS.values())):
        raise ValueError(f"Holm's correction covers other models than the table: {sorted(claims)}")
    absent = [short for short, slug in MODELS.items() if slug not in claims]
    if absent:
        print(f'PARTIAL tables, without {tex.listed(absent)}: not for the paper', file=sys.stderr)
    return {short: slug for short, slug in MODELS.items() if slug in claims}


def protocol(models):
    lines = []
    for short, slug in models.items():
        dose = json.loads((runs.BASE / 'pilot' / f'{slug}.json').read_text(encoding='utf-8'))['size']
        push = runs.stakes_push(slug, dose)
        cells = [short, f'{dose:g}', tex.number(push['sds'], 1), tex.number(runs.control_sds(slug, dose), 1)]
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


def primary(models):
    table = pd.read_csv(runs.STEERED / 'tests.csv')
    table = table[table['primary']].set_index(['model', 'control'])
    claims = pd.read_csv(runs.STEERED / 'claims.csv').set_index('model')
    shown = table.loc[list(models.values())]
    bounds = shown[['low', 'high']].stack()
    shown_as_zero = bounds[[tex.number(b, 3) == '0.000' for b in bounds]]
    notes = []
    if len(shown_as_zero):
        # A bound of exactly zero is in the interval, so the claim fails and the table says so. A bound that only
        # rounds to 0.000 needs a note, and the two cases cannot share one table without naming the cells.
        exact, above = shown_as_zero == 0, shown_as_zero > 0
        if not (exact | above).all() or (exact.any() and above.any()):
            raise ValueError(f'the caption is wrong about the bounds shown as 0.000: {list(shown_as_zero)}')
        notes.append(
            'An interval with a lower bound of exactly zero includes zero.'
            if exact.any()
            else 'A lower bound shown as 0.000 lies just above zero.'
        )
    smallest = 2 / (steering_analysis.RESAMPLES + 1)
    if (claims['p'] <= smallest * 1.001).any():
        notes.append(f'A $p$ value of {p_value(smallest)} is the smallest value that the bootstrap can produce.')
    blocks = []
    for short, slug in models.items():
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
    return tex.fill(
        TESTS,
        dict(
            rows='\n\\addlinespace[2pt]\n'.join(blocks),
            notes='\n'.join(f'    {note}' for note in notes),
            models=tex.word(len(claims)),
        ),
    )


def secondary(models, with_probe=True):
    blocks, prompts = [], {}
    for title, file, outcome, digits in (RATING, PROBE) if with_probe else (RATING,):
        table = pd.read_csv(runs.STEERED / file)
        table = table[
            (table['outcome'] == outcome) & (table['dataset'] == 'tests') & (table['direction'] == 'readout')
        ].set_index(['model', 'control'])
        # a table of one measure needs no band and no indent
        lines = [rf'\tabband\multicolumn{{4}}{{@{{}}l}}{{\emph{{{title}}}}} \\'] if with_probe else []
        for short, slug in models.items():
            slope = tex.only(table.loc[(slug, control), 'slope'] for control in CONTROLS)
            cells = [rf'\quad {short}' if with_probe else short, tex.number(slope, digits)]
            for control in CONTROLS:
                r = table.loc[(slug, control)]
                prompts[title, short, control] = r['prompts']
                cells.append(f"{tex.number(r['difference'], digits)} {tex.interval(r['low'], r['high'], digits)}")
            lines.append(' & '.join(cells) + r' \\')
        blocks.append('\n'.join(lines))
    title, probe = "The model's own rating of the stakes under steering.", ''
    if with_probe:
        title = 'Self-rating and the probe on the replies under steering.'
        probe = (
            '\n    The probe is the mean stakes score over the tokens of the reply, with the direct contribution of '
            'the steering vector removed.'
        )
        muse = {c: n for (t, short, c), n in prompts.items() if (t, short) == (PROBE[0], 'Muse')}
        if muse:
            prompts = {k: n for k, n in prompts.items() if k[:2] != (PROBE[0], 'Muse')}
            probe += (
                f"\n    For Muse, the probe uses {muse['equal norm']} prompts under the equal-norm control and "
                f"{muse['equal sds']} under the equal-SD control, because some of its replies are empty."
            )
    everywhere = tex.only(prompts.values())  # every other cell uses all the test prompts
    return tex.fill(
        SECONDARY_TABLE, dict(rows='\n\\addlinespace\n'.join(blocks), prompts=everywhere, title=title, probe=probe)
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('out', type=Path, help='the paper, or a folder that gets tables/steering')
    parser.add_argument('--partial', action='store_true', help='only the models that the analysis holds')
    parser.add_argument('--without-probe', action='store_true', help='no probe on the replies in the secondary table')
    args = parser.parse_args(argv)
    models = analysed(args.partial)
    built = dict(protocol=protocol(models), tests=primary(models), secondary=secondary(models, not args.without_probe))
    for name, text in built.items():  # written only when all three are built
        tex.write(args.out, f'tables/steering/{name}.tex', text)


if __name__ == '__main__':
    main()
