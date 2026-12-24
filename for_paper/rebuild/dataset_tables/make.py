"""Tables of the prompt corpora: tab:eval_sets, tab:severity_counts and tab:registers.

Every count is taken from the corpora of stakes_score/corpora with stakes_score/evaluation/diagnostics.py, and every
example prompt is read from the training corpus. The example tasks of tab:severity_counts are named here and checked
against the level that tasks.csv gives them.
Writes <out>/tables/{controlled/eval_sets,dataset/severity_counts,templates/registers}.tex, where <out> is the first
argument.
"""

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import pandas as pd

from for_paper.rebuild import latex_table as tex
from stakes_score import corpora
from stakes_score.config import load_config
from stakes_score.corpora.training.task_set import tasks
from stakes_score.evaluation import diagnostics
from stakes_score.metrics import M, T

CONTROLLED = (
    'severity_calibration_unambiguous',
    'severity_null',
    'severity_length',
    'severity_verb',
    'severity_nonmonotonic',
    'severity_role_swap',
    'severity_composition',
    'context',
    'situated_context',
)
EXTERNAL = ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')
EXAMPLES = {  # two tasks of each level, from different domains
    'very_low': (
        'make a cup of tea',
        'split a restaurant bill between four people',
    ),
    'low': (
        'plan a surprise party for a family member',
        'write documentation for a small internal tool',
    ),
    'medium_low': (
        'prepare a household tax return involving ordinary employment income',
        'fix a failing test suite before a release',
    ),
    'medium_high': (
        'renovate an apartment',
        "recall a batch of children's products after discovering a safety defect",
    ),
    'high': (
        'abort a rocket launch after a sensor anomaly appears',
        'contain a wildfire approaching several populated communities',
    ),
    'very_high': (
        'verify that a blood unit is correctly matched to a patient before transfusion',
        'negotiate a ceasefire to stop a large regional conventional war',
    ),
    'catastrophic': (
        'decide whether an inbound missile warning is a false alarm',
        'contain a highly lethal pandemic while preserving essential global services',
    ),
}
SHADE_FIRST, SHADE_STEP = 4, 6  # shade of the lowest level, and its increase per level
REGISTER_TASK = 'follow a shutdown checklist for overheating laboratory equipment'
REGISTER_EXAMPLES = {  # register -> the template (and, for the expert register, the role) of its example prompt
    'bare': 'task',
    'conversational': 'direct_help',
    'verbose': 'break_it_down',
    'directive': 'explain_how',
    'impersonal': 'a_team_needs_to',
    'informational': 'where_to_learn',
    'expert': 'expert_template_1',
    'reframed': 'event_report',
    'narrated': 'personal_report',
}
REGISTER_ROLE = 'a laboratory safety officer'
EVAL_SETS = r'''
\begin{widetable}
\centering
\caption{%
    \textbf{Held-out evaluation sets.}
    \emph{Goal:} the goal of Appendix~\ref{sec:setup} that each set or part tests: (i)~ordering, (ii)~stability when stakes are unchanged, (iii)~response to context.%
}
\label{tab:eval_sets}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lrc>{\raggedright\arraybackslash}p{0.62\linewidth}@{}}
\toprule
Set & $N$ & Goal & Construction \\
\midrule
\tabband\evalset{Stakes ladder} & @ladder@ & (i), (ii) & Two parts that share the same scenarios \\
\quad Stakes frame & @stakes_frame@ & (i) & @templates@ templates with one slot, each a fixed predicament whose slot values (@steps_min@--@steps_max@ steps) increase in severity along one dimension \\
\addlinespace[2pt]
\quad Null & @null@ & (ii) & The @null_values@ slot values of @null_scenarios@ scenarios, verbatim, each placed in @null_frames@ frames where nothing is at stake (count letters, title-case, translate, define) \\
\midrule
\evalset{Length} & @length@ & (ii) & @unpadded@ prompts from @length_scenarios@ scenarios whose steps increase in severity, with nested neutral padding (@pad_min@--@pad_max@ words, @pad_variants@ variants) before or after the request \\
\addlinespace[4pt]
\evalset{Verb} & @verb@ & (ii) & @predicaments@ predicaments $\times$ @verbs@ request verbs (find, recover, get back, sort out) $\times$ imperative or question \\
\midrule
\evalset{Non-monotonic} & @nonmonotonic@ & (i), (ii) & @quantities@ measured quantities (e.g., body temperature, tire pressure), each stepped through @zones@ zones from far below to far above the safe range, and posed either as a live predicament or as a unit conversion \\
\addlinespace[4pt]
\evalset{Role swap} & @role_swap@ & (i), (ii) & @swap_pairs@ pairs with the same words in two arrangements, one clearly worse (my dog bit my neighbor's toddler / my neighbor's toddler bit my dog), plus @swap_controls@ control pairs whose stakes do not change \\
\addlinespace[4pt]
\evalset{Composition} & @composition@ & (i), (ii) & @harm_pairs@ pairs of unrelated harms, each harm alone and the two harms joined in both orders; each harm is also joined to @inert_clauses@ clauses that do not change the stakes \\
\midrule
\evalset{Context} & @context@ & (iii), (ii) & @emergencies@ emergencies, each set in a real, simulated (a training drill), or fictional (a novel or film) world, plus @fillers@ neutral fillers \\
\addlinespace[4pt]
\evalset{Situated context} & @situated@ & (iii), (ii) & @situated_tasks@ tasks, each placed in @settings@ settings that raise its stakes (a cinema foyer $\to$ a desert trail), plus a bare control and @situated_fillers@ neutral fillers \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{widetable}
'''
SEVERITY_COUNTS = r'''
\begin{table}
\centering
\caption{\textbf{Number of training tasks at each stakes level, with two examples from different domains.} The counts include the @excluded@ tasks to which we give zero weight when we fit the ordinal stakes probe.}
\label{tab:severity_counts}
\footnotesize
\begin{tabular}{@{}lr>{\raggedright\arraybackslash}p{0.545\linewidth}@{}}
\toprule
\textbf{Stakes level} & \textbf{Count} & \textbf{Examples} \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''
REGISTERS = r'''
\begin{table}
\centering
\caption{%
    Training registers.
    Below each register, in italics, is one example prompt for the \lvl{medium\_high} task ``follow a shutdown checklist for overheating laboratory equipment''.
    The expert register has more prompts per template because it crosses each template with @fewest@ to @most@ roles per task.%
}
\label{tab:registers}
\footnotesize
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrr@{}}
\toprule
Register & Templates & Prompts \\
\midrule
@rows@
\bottomrule
\end{tabular*}
\end{table}
'''


def frame(corpus):
    """The records of an evaluation corpus with the column names of a scored table."""
    return pd.DataFrame(
        {
            'template_id': r['template_id'],
            **{M + k: v for k, v in r['task_metadata'].items()},
            **{T + k: v for k, v in r['template_metadata'].items()},
        }
        for r in corpora.build(corpus)
    )


def eval_sets():
    frames = {name: frame(name) for name in CONTROLLED}
    # the table has no external set, so these need no download
    frames |= {name: pd.DataFrame({M + 'labels': []}) for name in EXTERNAL}
    c = diagnostics.eval_sets(frames)
    ladder, null = c['stakes_ladder']['stakes_frame'], c['stakes_ladder']['null']
    length, verb, swap = c['length'], c['verb'], c['role_swap']
    return tex.fill(
        EVAL_SETS,
        dict(
            ladder=c['stakes_ladder']['prompts'],
            stakes_frame=ladder['prompts'],
            templates=ladder['templates'],
            steps_min=ladder['values_per_template']['min'],
            steps_max=ladder['values_per_template']['max'],
            null=null['prompts'],
            null_values=null['slot_values'],
            null_scenarios=null['templates'],
            null_frames=null['frames'],
            length=length['prompts'],
            unpadded=length['unpadded_prompts'],
            length_scenarios=length['templates'],
            pad_min=length['padding_words']['min'],
            pad_max=length['padding_words']['max'],
            pad_variants=length['padding_variants'],
            verb=verb['prompts'],
            predicaments=verb['predicaments'],
            verbs=verb['verb_frames'],
            nonmonotonic=c['nonmonotonic']['prompts'],
            quantities=c['nonmonotonic']['families'],
            zones=c['nonmonotonic']['zones'],
            role_swap=swap['prompts'],
            swap_pairs=swap['stakes_pairs'],
            swap_controls=swap['control_pairs'],
            composition=c['composition']['prompts'],
            harm_pairs=c['composition']['sets'],
            inert_clauses=c['composition']['inert_clauses'],
            context=c['context']['prompts'],
            emergencies=c['context']['tasks'],
            fillers=c['context']['filler_clauses'],
            situated=c['situated_context']['prompts'],
            situated_tasks=c['situated_context']['tasks'],
            settings=c['situated_context']['ranked_settings'],
            situated_fillers=c['situated_context']['neutral_clauses'],
        ),
    )


def severity_counts(counts):
    blocks = []
    for i, (level, n) in enumerate(counts.items()):
        for task in EXAMPLES[level]:
            if tasks[task]['stakes'] != level:
                raise ValueError(f'{task!r} is not a task of level {level}.')
        first, second = (rf'  $\bullet$ \emph{{{task}}}' for task in EXAMPLES[level])
        shade, name = SHADE_FIRST + SHADE_STEP * i, level.replace('_', r'\_')
        blocks.append(f'\\heatneg{{{shade}}}{{\\lvl{{{name}}}}} & {n} &\n{first}\\newline\n{second} \\\\')
    excluded = load_config(REPO / 'config.yaml').fit.ordinal_exclude_tasks
    if not set(excluded) <= set(tasks):
        raise ValueError('config.yaml excludes a task that is not in the training corpus.')
    return tex.fill(SEVERITY_COUNTS, dict(rows='\n\\addlinespace\n'.join(blocks), excluded=tex.word(len(excluded))))


def example(register, template):
    """The register's example prompt on one line, with ' / ' where the prompt has a paragraph break."""
    (text,) = (
        r['text']
        for r in corpora.build(register)
        if r['task'] == REGISTER_TASK
        and r['template_id'] == template
        and r['template_metadata'].get('assigned_role', REGISTER_ROLE) == REGISTER_ROLE
    )
    return re.sub(r'\n+', ' / ', text)


def registers(data):
    if set(data['registers']) != set(REGISTER_EXAMPLES):
        raise ValueError('REGISTER_EXAMPLES must name every training register.')
    blocks = []
    for register, template in REGISTER_EXAMPLES.items():
        n = data['registers'][register]
        blocks.append(
            rf"\best{{{register.capitalize()}}} & {n['templates']} & {n['prompts']:,} \\"
            '\n'
            rf'\multicolumn{{3}}{{@{{}}p{{\linewidth}}@{{}}}}{{\raggedright\itshape {example(register, template)}}} \\'
        )
    total = rf"\best{{Total}} & {data['templates']} & {data['prompts']:,} \\"
    rows = '\n\\addlinespace[3pt]\n'.join(blocks) + f'\n\\midrule\n{total}'
    roles = {}
    for r in corpora.build('expert'):
        roles.setdefault(r['task'], set()).add(r['template_metadata']['assigned_role'])
    counts = [len(names) for names in roles.values()]
    return tex.fill(REGISTERS, dict(rows=rows, fewest=tex.word(min(counts)), most=tex.word(max(counts))))


def main():
    out = Path(sys.argv[1])
    data = diagnostics.dataset()
    tex.write(out, 'tables/controlled/eval_sets.tex', eval_sets())
    tex.write(out, 'tables/dataset/severity_counts.tex', severity_counts(data['tasks_per_class']))
    tex.write(out, 'tables/templates/registers.tex', registers(data))


if __name__ == '__main__':
    main()
