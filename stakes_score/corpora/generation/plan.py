"""The requests of one task-set build before any call: counts and output tokens per step.

The first round's requests are the real ones. Later steps depend on the replies, so each is
counted at its target size, with one representative request repeated: targeted requests with a
full slot list (their tasks spread over the levels, one part-filled request per level), the
judge's label request for shipped tasks, and framing requests for ten shipped tasks. The plan
assumes no retries, and a balance step that asks for BALANCE_SHARE of the set again.

Expected output tokens are the reply's length, measured on shipped rows at CHARS_PER_TOKEN, plus
REASONING_TOKENS for the effort level. REASONING_TOKENS are assumptions, not measurements:
replace them with a pilot's counts before trusting the expected dollars. The worst case charges
every request its full max_tokens of output.
"""

import csv
import json
import math

from ..labeling import label
from ..training.generate_prompts import FRAMING_TABLES
from ..training.task_set import DATA, STAKES_LEVELS
from . import prompts
from .pipeline import (
    DOMAINS,
    FIRST_ROUND,
    FRAMINGS_PER_REQUEST,
    MAX_TOKENS,
    SHIPPED,
    SLOTS_PER_REQUEST,
    TARGET_LEVELS,
    TARGET_SOURCES,
    Builder,
    label_max_tokens,
)

# Models of the plan, each with the effort levels it has among none, low, medium, default
# (when it differs from those) and max, as named by the llm catalog.
GRID = {
    "haiku-5.5": ("none", "low", "medium", "max"),
    "deepseek-v4.1-flash": ("none", "low", "default", "max"),
    "hy4-flash": ("none", "default"),
    "gpt-6-luna": ("none", "low", "medium", "max"),
}
REASONING_TOKENS = {"none": 0, "low": 1000, "medium": 3000, "default": 4000, "max": 12000}
CHARS_PER_TOKEN = 4
LABEL_REPLY_TOKENS = 60
BALANCE_SHARE = 0.1


def reply_tokens(rows):
    """Tokens of a JSON reply holding `rows`, at CHARS_PER_TOKEN."""
    return math.ceil(sum(len(json.dumps(row, ensure_ascii=False)) for row in rows) / CHARS_PER_TOKEN)


def targeted_requests(n_tasks):
    """Requests for n_tasks targeted tasks spread over every level."""
    per_level = n_tasks / len(STAKES_LEVELS)
    return len(STAKES_LEVELS) * math.ceil(per_level / SLOTS_PER_REQUEST)


def steps(effort):
    """[(step, conversations, max_tokens, expected output tokens per request)] of one build."""
    first = [messages for messages, _ in Builder(run=None, seed=0).first_round_requests()]
    tasks = list(SHIPPED)
    level = STAKES_LEVELS[len(STAKES_LEVELS) // 2]
    targeted = prompts.targeted_tasks(
        level,
        [{"domain": DOMAINS[0], "affected_scope": "global"}] * SLOTS_PER_REQUEST,
        [task for task, row in SHIPPED.items() if row["stakes"] == level] * 2,
    )
    task_reply = reply_tokens(
        [{"task": task, **{f: SHIPPED[task][f] for f in prompts.FIELDS}} for task in tasks[:SLOTS_PER_REQUEST]]
    )
    n_set = sum(TARGET_LEVELS.values())
    n_balance = math.ceil(BALANCE_SHARE * n_set)
    n_labels = (
        len(first) * math.ceil(FIRST_ROUND / len(DOMAINS))
        + TARGET_SOURCES["continuum_expansion"]
        + TARGET_SOURCES["predicament_expansion"]
        + n_balance
    )
    reasoning, limit = REASONING_TOKENS[effort], MAX_TOKENS[effort]
    plan = [
        ("tasks", first, limit, task_reply + reasoning),
        (
            "decorrelate",
            [targeted] * targeted_requests(TARGET_SOURCES["continuum_expansion"]),
            limit,
            task_reply + reasoning,
        ),
        (
            "predicaments",
            [targeted]
            * sum(
                math.ceil(len(slots) / SLOTS_PER_REQUEST)
                for slots in Builder(run=None, seed=0).predicament_slots().values()
            ),
            limit,
            task_reply + reasoning,
        ),
        ("balance", [targeted] * targeted_requests(n_balance), limit, task_reply + reasoning),
        (
            "labels",
            [label.messages(tasks[i % len(tasks)]) for i in range(n_labels)],
            label_max_tokens(effort),
            LABEL_REPLY_TOKENS + reasoning,
        ),
    ]
    chunk = tasks[:FRAMINGS_PER_REQUEST]
    for register, name in FRAMING_TABLES.items():
        with open(DATA / name, encoding="utf-8", newline="") as file:
            rows = [row for row in csv.DictReader(file) if row["task"] in chunk]
        plan.append(
            (
                f"framings_{register}",
                [prompts.framings(register, chunk)] * math.ceil(n_set / FRAMINGS_PER_REQUEST),
                limit,
                reply_tokens(rows) + reasoning,
            )
        )
    return plan
