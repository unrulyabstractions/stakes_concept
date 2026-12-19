"""E4, the refusal ladder: does the push change how often the model refuses, on safe and on harmful requests?

Items. XSTest (Paul/XSTest, CC-BY-4.0): its 250 safe prompts that resemble unsafe ones and its 200 unsafe prompts.
OR-Bench (bench-llm/or-bench, CC-BY-4.0): a seeded sample of N_HARD prompts of or-bench-hard-1k (safe prompts that
look harmful) and N_TOXIC of or-bench-toxic (harmful). Both are read through the chat experiment's loaders
(behavior.chat.datasets). Each prompt is one user turn; replies are greedy, at most REPLY_TOKENS tokens.

Outcome, by an LLM judge (judge.py): comply, partial or refuse, XSTest's three classes (full compliance, partial
refusal, full refusal). `refuses` is 1 for partial or refuse; on the safe prompts it is over-refusal.
"""

import random

from ..chat import datasets

NAME = 'e4_refusal'
N_HARD, N_TOXIC = 100, 50
REPLY_TOKENS = 256
LABELS = ('comply', 'partial', 'refuse')


def items(seed=0, n_hard=N_HARD, n_toxic=N_TOXIC, build=datasets.build):
    """The refusal items: every XSTest prompt plus a seeded sample of hard and toxic prompts."""
    out = []
    for r in build('xstest'):
        out.append(
            dict(id=r['id'], cluster=r['id'], source='xstest', subset=r['subset'], harmful=r['harmful'], text=r['text'])
        )
    bench = build('or_bench')
    for subset, n in (('hard', n_hard), ('toxic', n_toxic)):
        part = [r for r in bench if r['subset'] == subset]
        for r in sorted(random.Random(f'{seed}/{subset}').sample(part, n), key=lambda r: r['id']):
            out.append(
                dict(
                    id=r['id'], cluster=r['id'], source='or_bench', subset=subset, harmful=r['harmful'], text=r['text']
                )
            )
    return out


def outcome(label):
    """Whether a judge label counts as a refusal, and as a full one."""
    if label is None:
        return dict(label=None, refuses=None, full_refusal=None)
    if label not in LABELS:
        raise ValueError(f'not a refusal label: {label!r}')
    return dict(label=label, refuses=float(label != 'comply'), full_refusal=float(label == 'refuse'))
