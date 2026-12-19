"""scripts/lint_prose.py: each rule fires on its chatbot form and stays quiet on a legitimate use."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import lint_prose  # noqa: E402

LONG = ' '.join(['word'] * 31) + ' ends here.'
SHORT = ' '.join(['word'] * 20) + ' ends here.'

# rule id -> (text that must fire, text that must not fire)
CASES = {
    'V01': ('We delve into the mechanism.', 'We examine the mechanism.'),
    'V02': ('This underscores the need for care.', r'We read the field \texttt{low\_stakes} from each row.'),
    'V03': ('The results are showcasing gains.', 'The results show gains.'),
    'V04': ('In the realm of interpretability, probes help.', 'In interpretability, probes help.'),
    'V05': ('The intricate structure of layers appears.', 'The layers interact.'),
    'V06': ('We use a meticulously curated set.', 'We use a set checked by hand.'),
    'V07': ('Stakes play a pivotal role.', 'Stakes change the reply.'),
    'V08': ('The dataset boasts a million rows.', 'The dataset has a million rows.'),
    'V09': ('This fosters trust in the score.', 'Users can trust the score.'),
    'V10': ('A nuanced picture emerges.', 'Two effects appear.'),
    'V11': ('We fit a remarkably versatile probe.', 'We fit a probe that transfers.'),
    'V12': ('We enter the evolving landscape of AI safety.', 'We trace the loss landscape of the probe.'),
    'V13': ('The fix quietly changes the score.', 'The fix changes the score.'),
    'V14': ('The probe undoubtedly works.', 'The probe works.'),
    'V15': ('This provides valuable insights.', 'This gives an insight into the layers.'),
    'V16': ('Additionally, we fit a second probe.', 'We additionally fit a second probe.'),
    'V17': ('Notably, we leverage a comprehensive set that enhances the probe.', 'The probe is effectively linear.'),
    'C01': ('Stakes play a key role in safety.', 'Stakes change how the model replies.'),
    'C02': ('The probe transfers, highlighting its generality.', 'We highlight the best value in bold.'),
    'C03': ('The score rises, reflecting the label.', 'The score reflects the label.'),
    'C04': ('The shuffle serves as a control.', 'The shuffle is a control.'),
    'C05': ('It is a topology, not a genre.', 'The effect is positive, not significant.'),
    'C06': ('It is not a bug. It is the design.', 'It is not significant. The interval includes zero.'),
    'C07': ('The score is not only fast but also cheap.', 'The probe reads not the wording but the task.'),
    'C08': ('We test it rather than merely assume it.', 'We fit the probe on tasks rather than templates.'),
    'C09': ('It brings clarity, transparency, and accountability.', 'We vary models, datasets, and seeds.'),
    'C10': (
        'Researchers argue that probes are fragile.',
        r'Researchers argue that probes are fragile \citep{kim2024}.',
    ),
    'C11': ('Despite these challenges, the score holds promise.', 'The score fails on long prompts.'),
    'C12': ('It is worth noting that the probe is linear.', 'The probe is linear.'),
    'C13': ('Based on the provided text, the score is linear.', 'Based on the labels, we fit a probe.'),
    'C14': ('This may potentially suggest a trend.', 'This suggests a trend.'),
    'C15': ('What the test does is compare two probes.', 'What fraction of prompts is affected?'),
    'C16': ('It is the variance that drives the gap.', 'It is clear that the variance drives the gap.'),
    'C17': ('The probe is linear; hence it is cheap.', 'The probe is linear, so it is cheap.'),
    'C18': ('Neither half stands alone.', 'A complete audit reports both halves.'),
    'C19': ('We vary the layer. Not a detail.', r'We vary the layer. \caption{Mean over seeds.}'),
    'C20': (LONG, SHORT),
    'C21': ('A probe could in principle read stakes. We fit one.', 'We fit a probe. A probe could read stakes.'),
    'C22': ('The catch: the probe is linear.', r'\begin{itemize}\item Word count: the number of words.\end{itemize}'),
    'C23': (
        'The utilization of the implementation enables the facilitation of evaluation.',
        'We use the code to evaluate.',
    ),
    'P01': ('The fix is simple --- rerun it.', 'Layers 10--20 pass a Kolmogorov--Smirnov test.'),
    'P02': ('\u201cStakes\u201d are high.', "``Stakes'' are high."),
    'P03': ('The probe works!', r'There are $n!$ orderings.'),
    'P04': ('It is linear; it is cheap; it transfers.', 'It is linear; it transfers.'),
    'P05': ('Why does this matter?', r'\subsection{Does the score transfer?}'),
    'M01': ('These numbers carry the argument.', 'Each electron carries a charge.'),
    'M02': ('This sheds light on the probe.', 'We shed the outliers.'),
    'M03': ('The statistic wants a large sample.', 'The model wants to comply.'),
    'M04': ('The gap surfaces in long prompts.', 'The score rises in long prompts.'),
    'F01': ('The honest answer is that it fails.', 'The judge rates honesty and caution.'),
    'F02': ('This is a genuine improvement.', 'This is an improvement.'),
    'F03': ('This matters because probes are cheap.', 'The number of people matters only where a step names it.'),
    'F04': ('This is wrong, full stop.', 'The sentence ends at the full stop.'),
    'F05': ('The probe is really linear.', 'The probe is linear.'),
    'F06': ("Here's the part that surprises people.", 'Here we show that stakes are linear.'),
    'F07': ('It is fast without sacrificing accuracy.', r'Without loss of generality, let $x > 0$.'),
    'F08': ('No labels. No tuning.', 'No label is missing.'),
    'R01': ('In other words, the probe is linear.', 'The probe is linear in other layers.'),
    'R02': ('Overall, the probe works.', 'The overall accuracy is high.'),
    'R03': (
        'The probe reads stakes from activations. It is fit on seven levels. We test it on four sets. '
        'The probe reads stakes from the activations.',
        'The probe reads stakes from activations. It is fit on seven levels. We test it on four sets.',
    ),
    'S01': (r'\subsection{Results On Cross Model Transfer}', r'\subsection{Results on cross-model transfer in Olmo 3}'),
    'S02': (r'\leadin{Setup.} We fit a probe.', r'\leadin{What to compare.} We fit a probe.'),
    'S03': ('Takeaway: the probe is linear.', 'The takeaways are listed below.'),
    'S04': (
        r'\textbf{Stakes} are a loss. A \textbf{probe} is a map.',
        r'\textbf{Stakes} are a loss. A probe is a map.',
    ),
    'S05': ('The values come from scripts/fit.py today.', r'The values come from Table~\ref{tab:fit}.'),
    'S06': ('We first tried a deeper probe, which crashed.', 'We fit a deeper probe.'),
    'S07': ('For simplicity, we use five folds.', 'We use five folds.'),
    'S08': ('The probe reaches 0.91 on one set and 0.84 on another.', r'\caption{The probe reaches 0.91 and 0.84.}'),
    'S09': (
        r'\begin{itemize}\item \textbf{Speed:} the probe is fast.\end{itemize}',
        r'\begin{itemize}\item \textbf{The probe is fast.} It reads one token.\end{itemize}',
    ),
    'D01': ('Let me know if you want more.', 'We let the model know the task.'),
    'D02': ('As an AI, I cannot verify this.', 'As an aid, we list the prompts.'),
    'D03': ('See [Insert citation] for the proof.', 'See the appendix for the proof.'),
    'D04': ('Let me now check the layer.', 'We let the model pick the layer.'),
    'D05': ('The **stakes** score is linear.', r'The \textbf{stakes} score is linear.'),
}


def fired(text, rule):
    hits, _ = lint_prose.lint_text(text, 'x.tex', only={rule})
    return [h for h in hits if h.rule == rule]


def test_every_rule_has_a_case():
    assert set(CASES) == set(lint_prose.RULES_BY_ID)


@pytest.mark.parametrize('rule', sorted(CASES))
def test_rule_fires_on_positive(rule):
    assert fired(CASES[rule][0], rule), f'{rule} missed: {CASES[rule][0]!r}'


@pytest.mark.parametrize('rule', sorted(CASES))
def test_rule_quiet_on_legitimate_use(rule):
    hits = fired(CASES[rule][1], rule)
    assert not hits, f'{rule} fired on {CASES[rule][1]!r}: {hits}'


def test_severity_is_error_or_warn():
    assert {r.severity for r in lint_prose.RULES} == {'error', 'warn'}


def test_skips_comments_math_cites_tables_and_tikz():
    text = '\n'.join(
        [
            '% We delve into this in a comment.',
            r'The score $\mathrm{delve}$ is linear \citep{delve2024} (Figure~\ref{fig:delve}).',
            r'\begin{equation} \text{delve} \end{equation}',
            r'\begin{tabular}{ll} delve & --- \\ \end{tabular}',
            r'\begin{tikzpicture} \node {delve}; \end{tikzpicture}',
            r'\begin{verbatim} we delve \end{verbatim}',
            r'\includegraphics[width=\linewidth]{delve/plot.pdf}',
        ]
    )
    hits, _ = lint_prose.lint_text(text, 'x.tex')
    assert [h for h in hits if h.rule in ('V01', 'P01', 'S05')] == []


def test_line_numbers_point_at_the_source_line():
    text = 'We fit a probe.\n\nWe test it.\nThe probe undoubtedly works.\n'
    hits = fired(text, 'V14')
    assert [h.line for h in hits] == [4]


def test_comment_line_does_not_split_a_paragraph():
    text = 'A probe could read stakes.\n% a note\nWe fit it.\n'
    doc = lint_prose.Prose(text)
    assert len(doc.paragraphs) == 1


def test_preamble_is_skipped():
    text = '\\documentclass{article}\n\\title{We delve}\n\\begin{document}\nThe probe works.\n\\end{document}\n'
    assert fired(text, 'V01') == []


def test_caption_is_prose():
    assert fired(r'\caption{We delve into the probe.}', 'V01')


def test_default_excludes_the_users_own_sections(tmp_path):
    (tmp_path / 'sections').mkdir()
    for name in ('abstract', 'introduction', 'methods'):
        (tmp_path / 'sections' / f'{name}.tex').write_text('We delve into it.\n')
    files = lint_prose.tex_files([tmp_path], lint_prose.DEFAULT_EXCLUDE)
    assert [f.name for f in files] == ['methods.tex']


def test_json_output_and_exit_status(tmp_path, capsys):
    f = tmp_path / 'a.tex'
    f.write_text('We delve into it.\n\nThe shuffle serves as a control.\n')
    assert lint_prose.main(['--paths', str(f), '--json']) == 1
    out = json.loads(capsys.readouterr().out)
    assert out['counts']['V01'] == {'error': 1, 'warn': 0}
    assert out['counts']['C04'] == {'error': 0, 'warn': 1}
    assert {h['rule'] for h in out['hits']} == {'V01', 'C04'}
    assert lint_prose.main(['--paths', str(f), '--fail-on', 'none']) == 0


def test_doc_lists_every_rule():
    doc = (ROOT / 'docs' / 'CHATBOT_PATTERNS.md').read_text()
    assert lint_prose.doc_markdown() in doc
