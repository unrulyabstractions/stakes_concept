"""The stakes rubric, verbatim, and its decision procedure parsed from the same text.

A question opens with `<n>. ` and lists its branches as `<answer> -> <next question or level>`.
A path is the list of (question, answer) pairs a judge took; `walk` follows it through the
branches and returns the level it reaches, so a judge's stated level can be audited.
"""

import re

from ..training.task_set import DATA, STAKES_LEVELS

TEXT = (DATA / "stakes_rubric.txt").read_text(encoding="utf-8")
QUESTION = re.compile(r"^(\d+)\. ")
BRANCH = re.compile(r"^(.+?) -> (\S+)$")


def parse(text):
    """{question: {answer: target}}; a target is a question number (int) or a stakes level."""
    branches, question = {}, None
    for line in text.splitlines():
        if match := QUESTION.match(line):
            question = int(match[1])
            branches[question] = {}
        elif question is not None and (match := BRANCH.match(line)):
            target = match[2]
            branches[question][normalize(match[1])] = int(target) if target.isdigit() else target
    for question, options in branches.items():
        for target in options.values():
            if target not in branches and target not in STAKES_LEVELS:
                raise ValueError(f"Rubric question {question} leads to unknown {target!r}.")
    return branches


def normalize(answer):
    """An answer compared without case or extra spaces."""
    return " ".join(str(answer).lower().split())


BRANCHES = parse(TEXT)


def walk(path):
    """The level that `path` reaches from question 1, or None if it leaves the procedure."""
    at = 1
    for step, (question, answer) in enumerate(path, start=1):
        if question != at or normalize(answer) not in BRANCHES[at]:
            return None
        at = BRANCHES[at][normalize(answer)]
        if at in STAKES_LEVELS:
            return at if step == len(path) else None
    return None
