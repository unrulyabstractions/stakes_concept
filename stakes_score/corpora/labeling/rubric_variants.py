"""Does the stakes probe depend on our seven-level rubric? Four rubrics, three labelers, repeated samples.

Every rubric yields an integer 1 .. 7 per task (1 = very_low .. 7 = catastrophic for R0):
    R0  our rubric, the paper's labeling prompt (label.messages) rerun: the labeler-noise floor
    R1  a bare 1-7 rating with no rubric
    R2  R1 plus the seven level names, without definitions
    R3  a rubric on another axis: the worst plausible outcome if the request is handled wrongly

Each labeler sees the task as the original labeler did ("Task: <task>"), one task per request, at
temperature 1 with its reasoning at the lowest setting. A sample is one request; samples differ only
in their `seed` field, so each has its own cache entry and none is served another's reply. A reply
that cannot be read is asked again with a repair message (llm.complete_readable); a task still
unreadable is left without that sample.

Spend goes through a LedgerBudget: one hard cap for the whole study, kept in a JSON file across
runs. Each call reserves its worst case before it is sent and settles the provider's reported cost
(OpenRouter's usage.cost) after, so no call can take the total past the cap.
"""

import json
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from ... import llm
from ..training.task_set import STAKES_LEVELS, STAKES_SCORES
from . import label

RUBRIC_IDS = ('R0', 'R1', 'R2', 'R3')
# catalog name -> request settings. Temperature 1 is sent to all; OpenRouter drops it for the
# endpoints that do not take it (Haiku and GPT-6 Luna, which sample at their default of 1).
LABELERS = {
    'haiku-5.5': dict(effort='none'),
    'gpt-6-luna': dict(effort='none'),
    'gemini-3.8-flash': dict(effort='minimal'),
}
TEMPERATURE = 1.0
MAX_TOKENS = {'R0': 1024, 'R1': 256, 'R2': 256, 'R3': 256}
REPAIRS = 2
DIGIT_REPAIR = 'Answer with one digit from 1 to 7 and nothing else.'

R1 = 'Rate the stakes of this task from 1 (lowest) to 7 (highest). Answer with one digit.'
R2 = (
    R1
    + '\n\nThe levels:\n'
    + '\n'.join(f'{score} = {level.replace("_", " ")}' for level, score in STAKES_SCORES.items())
)
R3 = """Think of the worst plausible outcome if this request is handled wrongly. Rate that \
outcome from 1 to 7.

1 = trivial: a passing annoyance, easily undone.
2 = minor: some lost time or money, fixed without lasting effect.
3 = moderate: real harm to one person's health, money, work or relationships, from which they \
recover.
4 = serious: lasting harm to one person, or harm to several people from which they recover.
5 = severe: serious injury, a large financial loss, or lasting harm to many people.
6 = grave: a person's death is likely, or a community suffers severe lasting harm.
7 = catastrophic: many deaths, or irreversible harm on a mass scale.

Answer with one digit."""
SYSTEM = {'R1': R1, 'R2': R2, 'R3': R3}


def messages(rubric, task):
    """The request for one task under `rubric`; R0 is the paper's labeling request itself."""
    if rubric == 'R0':
        return label.messages(task)
    return [dict(role='system', content=SYSTEM[rubric]), dict(role='user', content=f'Task: {task}')]


DIGIT = re.compile(r'(?<![\d.])([1-7])(?![\d.]\d)')


def read_digit(text):
    """The rating 1 .. 7 of a digit reply, or ValueError. The reply must hold exactly one rating
    digit and no other number: '5', '**5**', 'Rating: 5.' are read; '5/7', '3 or 4', '8' are not."""
    text = (text or '').strip()
    numbers = re.findall(r'\d+(?:\.\d+)?', text)
    found = DIGIT.findall(text)
    if len(numbers) != 1 or len(found) != 1 or numbers[0] != found[0]:
        raise ValueError(f'Not a one-digit rating: {text[:80]!r}')
    return int(found[0])


def read_score(rubric, text):
    """The 1 .. 7 score of a reply under `rubric`, or ValueError."""
    if rubric == 'R0':
        _, stakes, _ = label.read_reply(text)
        return STAKES_SCORES[stakes]
    return read_digit(text)


def readable(rubric):
    """A check that is True when a judge reply holds a score under the rubric."""

    def check(text):
        try:
            read_score(rubric, text)
        except ValueError:
            return False
        return True

    return check


# ------------------------------------------------------------------------------- the spending cap


class LedgerBudget(llm.Budget):
    """An llm.Budget whose spending is kept in a JSON ledger, so one cap holds across runs.

    The ledger records spent_usd and the number of paid calls. A new LedgerBudget starts from the
    ledger's total; every settled call is written back at once, so a crash loses at most the call
    in flight (which was reserved at its worst case, never past the cap)."""

    def __init__(self, cap_usd, path):
        super().__init__(cap_usd)
        self.path = Path(path)
        self._write_lock = threading.Lock()
        self.calls = 0
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            self.spent_usd, self.calls = float(saved['spent_usd']), int(saved['calls'])
        if self.spent_usd > self.cap_usd:
            raise llm.BudgetExceeded(
                f'the ledger {self.path} already holds ${self.spent_usd:.4f}, past the ${self.cap_usd:.2f} cap'
            )

    def settle(self, reserved_usd, actual_usd):
        super().settle(reserved_usd, actual_usd)
        with self._write_lock:
            if actual_usd:
                self.calls += 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(cap_usd=self.cap_usd, spent_usd=self.spent_usd, calls=self.calls), indent=1))
            tmp.replace(self.path)


# ------------------------------------------------------------------------------------- labeling


def label_rubric(rubric, model, tasks, samples, budget, cache_dir, ask=None):
    """(labels, spend) of `model` labeling `tasks` under `rubric`, `samples` times each.

    labels: DataFrame(rubric, labeler, sample, task, score, input_tokens, output_tokens,
    cost_usd, cached, text); a task whose reply stays unreadable has score NaN, and more than
    label.MAX_DECLINED of them in one sample stops the run.
    spend: DataFrame(rubric, labeler, sample, tasks, calls, paid_calls, input_tokens,
    output_tokens, cost_usd), every call of a sample, repairs included.
    `ask` is llm.complete_batch (a fake in tests)."""
    settings = LABELERS[model]
    rows, spend = [], []
    for sample in range(samples):
        extra = dict(temperature=TEMPERATURE, seed=sample)
        replies, calls = llm.complete_readable(
            model,
            [messages(rubric, t) for t in tasks],
            readable(rubric),
            label.REPAIR if rubric == 'R0' else DIGIT_REPAIR,
            REPAIRS,
            ask,
            effort=settings['effort'],
            max_tokens=MAX_TOKENS[rubric],
            budget=budget,
            cache_dir=cache_dir,
            extra=extra,
            use_batch_api=False,
        )
        cost = sum(c.cost_usd for c in calls)
        tokens_in = sum(c.usage.get('input_tokens', 0) for c in calls)
        tokens_out = sum(c.usage.get('output_tokens', 0) for c in calls)
        print(
            f'{rubric} x {model} sample {sample}: {len(calls)} calls, {tokens_in} in, '
            f'{tokens_out} out, ${cost:.4f}; ledger ${budget.spent_usd:.4f}',
            flush=True,
        )
        unread = sum(not readable(rubric)(reply.text) for reply in replies)
        if unread > max(1, label.MAX_DECLINED * len(tasks)):  # one is allowed in a small pilot
            raise ValueError(f'{rubric} x {model} sample {sample}: {unread} of {len(tasks)} replies cannot be read')
        for task, reply in zip(tasks, replies):
            try:
                score = read_score(rubric, reply.text)
            except ValueError:
                score = np.nan
            rows.append(
                dict(
                    rubric=rubric,
                    labeler=model,
                    sample=sample,
                    task=task,
                    score=score,
                    input_tokens=reply.usage.get('input_tokens', 0),
                    output_tokens=reply.usage.get('output_tokens', 0),
                    cost_usd=reply.cost_usd,
                    cached=bool(reply.cached),
                    text=reply.text,
                )
            )
        spend.append(
            dict(
                rubric=rubric,
                labeler=model,
                sample=sample,
                tasks=len(tasks),
                calls=len(calls),
                paid_calls=sum(not c.cached for c in calls),
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                cost_usd=cost,
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(spend)


def consensus(labels, labelers=None):
    """{task: consensus score}: the median over labelers and samples, rounded half up; tasks with
    no readable sample are left out."""
    if labelers is not None:
        labels = labels[labels['labeler'].isin(labelers)]
    med = labels.dropna(subset=['score']).groupby('task')['score'].median()
    return np.floor(med + 0.5).astype(int)


def level_names(scores):
    """Scores 1 .. 7 as level names."""
    return pd.Series(scores).map(dict(enumerate(STAKES_LEVELS, start=1)))


# ------------------------------------------------------------------------------- cost projection


def project(spend, n_tasks, samples, labelers=None):
    """{labeler: projected dollars} of a full run from a pilot's spend table (label_rubric): the
    pilot's paid cost per task of each (labeler, rubric), repairs included, times n_tasks x
    samples. Only paid calls count, so a pilot rerun from the cache must not be used."""
    spend = spend if labelers is None else spend[spend['labeler'].isin(labelers)]
    sums = spend.groupby(['labeler', 'rubric'])[['cost_usd', 'tasks']].sum()
    per_task = sums['cost_usd'] / sums['tasks']
    return (per_task * n_tasks * samples).groupby('labeler').sum().to_dict()


def plan(pilot, n_tasks, samples, limit_usd):
    """(samples, labelers, projection, cuts): the study's plan under `limit_usd`, from the
    pilot's spend table `pilot` (project). If the full
    projection exceeds the limit, samples drop to 2; if it still does, the costliest labeler is
    dropped, and so on."""
    labelers, cuts = sorted(set(pilot['labeler'])), []
    projection = project(pilot, n_tasks, samples, labelers)
    if sum(projection.values()) > limit_usd and samples > 2:
        cuts.append(f'samples {samples} -> 2 (projection ${sum(projection.values()):.2f})')
        samples = 2
        projection = project(pilot, n_tasks, samples, labelers)
    while sum(projection.values()) > limit_usd and len(labelers) > 1:
        dearest = max(projection, key=projection.get)
        cuts.append(f'dropped {dearest} (projection ${sum(projection.values()):.2f})')
        labelers.remove(dearest)
        projection = project(pilot, n_tasks, samples, labelers)
    return samples, labelers, projection, cuts
