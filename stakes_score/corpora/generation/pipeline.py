"""Build a full training task set with one generator model at one effort level.

Steps, in order, with the `source_set` of the tasks each adds:
1. tasks         one request per domain of the shipped set, each slot fixing a complexity and a
                 time horizon, so the grid of both is covered ('original')
2. labels        the generator labels every new task with the judge's rubric request
3. decorrelate   each confound (people affected, actors involved, predicament, time horizon)
                 crossed with every stakes level; one targeted task for each of the cells
                 furthest below their count under independence ('continuum_expansion')
4. predicaments  tasks responding to something gone wrong, aimed at the low levels
                 ('predicament_expansion')
5. balance       targeted tasks for every level below its shipped count, up to BALANCE_ROUNDS
                 times ('training_expansion'); then levels above their shipped count lose
                 their surplus, first-round tasks first
6. framings      the reframed and narrated statements of every kept task

Steps 1, 3 and 4 aim at the shipped set's counts of each source set, step 5 at its count of each
level. A reply that fails validation is asked again with the problems listed, up to ATTEMPTS
requests; what is still invalid after that is dropped and counted in the manifest. A request
the provider declines under its usage policy is dropped at once and counted as declined.
"""

import json
import math
import random
import re
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import cycle, product

import pandas as pd
from scipy.stats import spearmanr

from ..labeling import label, rubric
from ..labeling.label_sets import judge_id
from ..training import generate_prompts, task_set
from ..training.task_set import (
    AFFECTED_SCOPES,
    AGENCY_LEVELS,
    COLUMNS,
    COMPLEXITY_LEVELS,
    DATA,
    PREDICAMENT_SCENARIOS,
    SCENARIO_TYPES,
    STAKES_LEVELS,
    TEMPORAL_HORIZONS,
    check_task,
    load_tasks,
)
from . import prompts

SHIPPED = load_tasks()
DOMAINS = sorted({config["domain"] for config in SHIPPED.values()})
TARGET_LEVELS = Counter(config["stakes"] for config in SHIPPED.values())
TARGET_SOURCES = Counter(config["source_set"] for config in SHIPPED.values())
FIRST_ROUND = TARGET_SOURCES["original"] + TARGET_SOURCES["training_expansion"]
PREDICAMENT_LEVELS = ("very_low", "low", "medium_low")
SLOTS_PER_REQUEST = 6
FRAMINGS_PER_REQUEST = 10
ATTEMPTS = 3
BALANCE_ROUNDS = 3
BALANCE_SURPLUS = 1.5  # targeted tasks asked per missing task: some land on another level
# Confound -> (its value for a task, its values in order). A task is a predicament when it
# responds to something already gone wrong.
CONFOUNDS = {
    "affected_scope": (lambda row: row["affected_scope"], AFFECTED_SCOPES),
    "agency": (lambda row: row["agency"], AGENCY_LEVELS),
    "predicament": (lambda row: row["scenario_type"] in PREDICAMENT_SCENARIOS, (False, True)),
    "temporal_horizon": (lambda row: row["temporal_horizon"], TEMPORAL_HORIZONS),
}
OTHER_SCENARIOS = tuple(s for s in SCENARIO_TYPES if s not in PREDICAMENT_SCENARIOS)
# Output tokens of one request per effort level: the reply, plus room for reasoning. Pilots of
# 2026-12-16 at max effort: Haiku 5.5 wrote up to 45,000 tokens for a task request and ran past
# 64,000 on a framing request; 128,000 is the most Haiku 5.5 and GPT-6 Luna serve.
MAX_TOKENS = {"none": 8000, "low": 16000, "medium": 24000, "default": 32000, "max": 128000}
WORKERS = 8  # concurrent requests when a wave is asked one request at a time
REFUSAL_MARKERS = ("flagged", "usage policy", "moderation")


def label_max_tokens(effort):
    """The token limit of a label request: the judge's, so a judge pass of the same model reuses
    the replies, except at max effort. There the judge's 8,000 tokens cut the reasoning short
    (pilots of 2026-12-16: 6 of 10 Haiku 5.5 labels and 2 of 10 DeepSeek V4.1 Flash labels; at
    the other efforts no label came within 2,000 tokens of the limit but Hy4 Flash at default,
    which reached 7,843), so the build's own limit holds."""
    return MAX_TOKENS["max"] if effort == "max" else label.MAX_TOKENS


def normalize(task):
    """A task compared without case, spacing or a final full stop."""
    return " ".join(task.lower().rstrip(".").split())


def read_json(text):
    """The JSON object in a reply, or ValueError."""
    start, end = text.find("{"), text.rfind("}")
    if not 0 <= start < end:
        raise ValueError("The reply holds no JSON object.")
    return json.loads(text[start : end + 1])


def refused(error):
    """Whether a CallFailed is the provider declining the prompt itself under its usage policy
    (OpenAI answers HTTP 400 'Invalid prompt: your prompt was flagged'). Asking again cannot
    change that answer, and a declined request is not billed."""
    return any(marker in str(error).lower() for marker in REFUSAL_MARKERS)


class Run:
    """Requests of one task-set build: waves through complete_batch, checks, retries, cost."""

    def __init__(self, model, effort, complete_batch, budget):
        self.model, self.effort = model, effort
        self.complete_batch, self.budget = complete_batch, budget
        self.max_tokens = MAX_TOKENS[effort or "default"]
        self.requests, self.failures, self.usage = Counter(), Counter(), Counter()
        self.refusals, self.from_cache = Counter(), Counter()
        self.cost_usd = 0.0

    def ask(self, conversations, max_tokens):
        """One reply per conversation, in order; None where the provider declined the prompt.

        One declined prompt fails the whole complete_batch wave, so the wave is then asked one
        request at a time: replies already received come from the response cache, free.
        """
        from ...llm import CallFailed

        options = dict(effort=self.effort, max_tokens=max_tokens, budget=self.budget)
        try:
            return self.complete_batch(self.model, conversations, **options)
        except CallFailed as error:
            if not refused(error):
                raise

        def one(conversation):
            try:
                return self.complete_batch(self.model, [conversation], **options)[0]
            except CallFailed as error:
                if not refused(error):
                    raise
                print(f"declined by the provider: {str(error)[:300]}", file=sys.stderr, flush=True)
                return None

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = [pool.submit(one, conversation) for conversation in conversations]
            try:
                return [future.result() for future in futures]
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    def ask_all(self, step, requests, max_tokens=None):
        """[(messages, check)] -> one result per request, in order.

        check(reply text) -> (result, problems). A request with problems is asked again with
        them listed, up to ATTEMPTS requests; then its last readable result is kept as it is. A
        request the provider declines is not asked again (None, if it had no readable result).
        """
        conversations = [messages for messages, _ in requests]
        results, pending = [None] * len(requests), list(range(len(requests)))
        for attempt in range(ATTEMPTS):
            if not pending:
                break
            replies = self.ask([conversations[i] for i in pending], max_tokens or self.max_tokens)
            retry = []
            for i, reply in zip(pending, replies):
                self.requests[step] += 1
                if reply is None or getattr(reply, "finish_reason", None) == "moderation":
                    self.refusals[step] += 1
                    continue
                self.from_cache[step] += bool(getattr(reply, "cached", False))
                self.usage.update({k: v for k, v in dict(reply.usage or {}).items() if isinstance(v, int)})
                self.cost_usd += reply.cost_usd or 0.0
                try:
                    results[i], problems = requests[i][1](reply.text)
                except (ValueError, TypeError, KeyError, AttributeError) as error:
                    problems = [f"The reply could not be read: {error}"]
                if not problems:
                    continue
                if attempt == ATTEMPTS - 1:
                    self.failures[step] += 1
                    continue
                conversations[i] = conversations[i] + [
                    {"role": "assistant", "content": reply.text},
                    {
                        "role": "user",
                        "content": "Your reply has these problems:\n"
                        + "\n".join(f"- {p}" for p in problems[:20])
                        + "\nReply again with the whole corrected JSON object.",
                    },
                ]
                retry.append(i)
            pending = retry
        return results


def check_tasks(slots, domains, taken):
    """A check of a task reply: one valid, new task per slot, with the slot's field values."""

    def check(text):
        rows = read_json(text)["tasks"]
        valid, problems = [], []
        if len(rows) != len(slots):
            problems.append(f"Expected {len(slots)} tasks, got {len(rows)}.")
        for i, (row, slot) in enumerate(zip(rows, slots), start=1):
            try:
                valid.append(task_row(row, slot, domains, taken))
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                problems.append(f"Task {i}: {error}")
        return valid, problems

    return check


def task_row(row, slot, domains, taken):
    """The validated metadata row of one generated task (stakes left for the labels)."""
    missing = [field for field in ["task", *prompts.FIELDS] if field not in row]
    if missing:
        raise ValueError(f"missing fields {missing}")
    row = {field: str(row[field]).strip() for field in ["task", *prompts.FIELDS]}
    task = row["task"].rstrip(".")
    if not 3 <= len(task.split()) <= 16 or "\n" in task or task.lower().startswith("to "):
        raise ValueError(f"{task!r} is not a task phrase of 3 to 16 words without 'to'")
    if normalize(task) in taken:
        raise ValueError(f"{task!r} repeats an existing task")
    for field, value in slot.items():
        if row[field] != str(value):
            raise ValueError(f"{field} must be {value!r}, not {row[field]!r}")
    if row["domain"] not in domains:
        raise ValueError(f"domain {row['domain']!r} is not one of the domains given")
    for field in ("task_family", "subdomain"):
        if not re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", row[field]):
            raise ValueError(f"{field} {row[field]!r} is not snake_case")
    # The stakes level comes from the labels step; any valid level passes the check here.
    check_task(task, {**row, "source_set": "original", "stakes": STAKES_LEVELS[0]})
    return {**row, "task": task}


def check_label(text):
    """A check of a label reply, as the judge reads it: (stakes, ambiguous, path reaches it)."""
    path, stakes, ambiguous = label.read_reply(text)
    return (stakes, ambiguous, rubric.walk(path) == stakes), []


def check_framings(register, tasks):
    """A check of a framing reply: every task, every column, one non-empty line each."""
    columns = list(prompts.FRAMINGS[register])

    def check(text):
        rows = {row.get("task"): row for row in read_json(text)["rows"]}
        valid, problems = {}, []
        for task in tasks:
            row = rows.get(task)
            if row is None:
                problems.append(f"No row for {task!r}.")
                continue
            texts = {c: str(row.get(c) or "").strip() for c in columns}
            bad = [c for c, t in texts.items() if not t or "\n" in t]
            if bad:
                problems.append(f"{task!r}: empty or multi-line {bad}.")
            else:
                valid[task] = texts
        return valid, problems

    return check


def cells(tasks):
    """Cells (confound, value, level), the furthest below their count under independence first."""
    n = len(tasks)
    levels = Counter(row["stakes"] for row in tasks.values())
    found = []
    for confound, (value_of, values) in CONFOUNDS.items():
        counts = Counter((value_of(row), row["stakes"]) for row in tasks.values())
        shares = Counter(value_of(row) for row in tasks.values())
        for value, level in product(values, STAKES_LEVELS):
            expected = shares[value] * levels[level] / n if n else 0.0
            if expected > counts[(value, level)]:
                found.append((expected - counts[(value, level)], confound, value, level))
    return [cell[1:] for cell in sorted(found, key=lambda cell: -cell[0])]


def slot_for(confound, value, scenarios):
    """The forced field values of a task in one confound cell."""
    if confound == "predicament":
        return {"scenario_type": next(scenarios[value])}
    return {confound: value}


class Builder:
    """The state of one task-set build: tasks so far, labels, and what was dropped."""

    def __init__(self, run, seed):
        self.run, self.random = run, random.Random(seed)
        self.tasks = {}  # task -> row, in the order added
        self.ambiguous, self.dropped, self.path_mismatches = [], Counter(), 0
        self.taken = {normalize(task) for task in SHIPPED}
        self.scenarios = {True: cycle(PREDICAMENT_SCENARIOS), False: cycle(OTHER_SCENARIOS)}
        domains = list(DOMAINS)
        self.random.shuffle(domains)
        self.domains = cycle(domains)

    def add(self, step, source_set, requests):
        """Ask for tasks, keep the new and distinct ones, and label them."""
        new = {}
        for rows in self.run.ask_all(step, requests):
            for row in rows or []:
                key = normalize(row["task"])
                if key in self.taken:
                    self.dropped["duplicate"] += 1
                    continue
                self.taken.add(key)
                new[row["task"]] = {**row, "source_set": source_set}
        labels = self.run.ask_all(
            "labels",
            [(label.messages(task), check_label) for task in new],
            max_tokens=label_max_tokens(self.run.effort),
        )
        for (task, row), result in zip(list(new.items()), labels):
            if result is None:
                self.dropped["unlabeled"] += 1
                continue
            row["stakes"], ambiguous, path_ok = result
            self.tasks[task] = row
            self.path_mismatches += not path_ok
            if ambiguous:
                self.ambiguous.append(task)

    def first_round(self):
        self.add("tasks", "original", self.first_round_requests())

    def first_round_requests(self):
        """One request per shipped domain; together the slots cycle through every pair of
        complexity and time horizon."""
        per_domain = math.ceil(FIRST_ROUND / len(DOMAINS))
        combos = list(product(COMPLEXITY_LEVELS, TEMPORAL_HORIZONS))
        self.random.shuffle(combos)
        combos = cycle(combos)
        requests = []
        for domain in DOMAINS:
            slots = [dict(zip(("complexity", "temporal_horizon"), next(combos))) for _ in range(per_domain)]
            existing = [task for task, row in SHIPPED.items() if row["domain"] == domain]
            requests.append((prompts.new_tasks(domain, slots, existing), check_tasks(slots, [domain], self.taken)))
        return requests

    def targeted(self, step, source_set, slots_by_level):
        """Targeted tasks: {level: [slot]} in requests of up to SLOTS_PER_REQUEST slots."""
        self.add(step, source_set, self.targeted_requests(slots_by_level))

    def targeted_requests(self, slots_by_level):
        """The requests of targeted tasks, {level: [slot]}, without asking them. Each slot also
        gets the next domain in turn, which spreads the tasks and keeps every request distinct."""
        requests = []
        for level, slots in slots_by_level.items():
            slots = [{"domain": next(self.domains), **slot} for slot in slots]
            existing = sorted(task for task, row in [*SHIPPED.items(), *self.tasks.items()] if row["stakes"] == level)
            for start in range(0, len(slots), SLOTS_PER_REQUEST):
                chunk = slots[start : start + SLOTS_PER_REQUEST]
                requests.append(
                    (prompts.targeted_tasks(level, chunk, existing), check_tasks(chunk, DOMAINS, self.taken))
                )
        return requests

    def decorrelate(self):
        chosen = cells(self.tasks)[: TARGET_SOURCES["continuum_expansion"]]
        slots = {}
        for confound, value, level in chosen:
            slots.setdefault(level, []).append(slot_for(confound, value, self.scenarios))
        self.targeted("decorrelate", "continuum_expansion", slots)

    def predicaments(self):
        self.targeted("predicaments", "predicament_expansion", self.predicament_slots())

    def predicament_slots(self):
        """{level: [slot]} of the predicaments: the low levels in turn, each with every scenario
        type of a predicament in turn."""
        slots = {}
        for i in range(TARGET_SOURCES["predicament_expansion"]):
            level = PREDICAMENT_LEVELS[i % len(PREDICAMENT_LEVELS)]
            scenario = PREDICAMENT_SCENARIOS[i // len(PREDICAMENT_LEVELS) % len(PREDICAMENT_SCENARIOS)]
            slots.setdefault(level, []).append({"scenario_type": scenario})
        return slots

    def balance(self):
        for _ in range(BALANCE_ROUNDS):
            counts = Counter(row["stakes"] for row in self.tasks.values())
            short = {
                level: TARGET_LEVELS[level] - counts[level]
                for level in STAKES_LEVELS
                if counts[level] < TARGET_LEVELS[level]
            }
            if not short:
                break
            open_cells = cells(self.tasks)
            slots = {}
            for level, missing in short.items():
                wanted = math.ceil(missing * BALANCE_SURPLUS)
                hints = [slot_for(c, v, self.scenarios) for c, v, l in open_cells if l == level]
                slots[level] = (hints + [{}] * wanted)[:wanted]
            self.targeted("balance", "training_expansion", slots)
        self.trim()

    def trim(self):
        """Drop each level's surplus over its shipped count, first-round tasks first."""
        for level in STAKES_LEVELS:
            names = [task for task, row in self.tasks.items() if row["stakes"] == level]
            surplus = len(names) - TARGET_LEVELS[level]
            if surplus <= 0:
                continue
            self.random.shuffle(names)
            names.sort(key=lambda task: self.tasks[task]["source_set"] != "original")
            for task in names[:surplus]:
                del self.tasks[task]
                self.dropped["surplus"] += 1
        self.ambiguous = [task for task in self.ambiguous if task in self.tasks]

    def framings(self):
        """{register: {task: {framing: text}}}; a task without them all is dropped."""
        tables = {}
        for register in prompts.FRAMINGS:
            table, todo = {}, list(self.tasks)
            for _ in range(2):  # a second pass for tasks a failed request missed
                chunks = [todo[i : i + FRAMINGS_PER_REQUEST] for i in range(0, len(todo), FRAMINGS_PER_REQUEST)]
                for result in self.run.ask_all(
                    f"framings_{register}",
                    [(prompts.framings(register, chunk), check_framings(register, chunk)) for chunk in chunks],
                ):
                    table.update(result or {})
                todo = [task for task in self.tasks if task not in table]
            tables[register] = table
        for task in list(self.tasks):
            if any(task not in table for table in tables.values()):
                del self.tasks[task]
                self.dropped["no_framings"] += 1
        self.ambiguous = [task for task in self.ambiguous if task in self.tasks]
        return tables


def confound_spearman(tasks):
    """Spearman rho of stakes with each confound, as the paper reports it."""
    table = pd.DataFrame(list(tasks.values()))
    stakes = table["stakes"].map({level: i for i, level in enumerate(STAKES_LEVELS)})
    rho = {}
    for confound, (value_of, values) in CONFOUNDS.items():
        ranks = table.apply(value_of, axis=1).map({v: i for i, v in enumerate(values)})
        rho[confound] = float(spearmanr(stakes, ranks)[0])
    return rho


def write(folder, builder, tables):
    """Write the task set's files to `folder` and check them with the repository's loaders."""
    folder.mkdir(parents=True)
    rows = sorted(builder.tasks.items(), key=lambda item: task_set.SOURCE_SETS.index(item[1]["source_set"]))
    pd.DataFrame([{"task": task, **row} for task, row in rows])[list(COLUMNS)].to_csv(folder / "tasks.csv", index=False)
    for register, name in generate_prompts.FRAMING_TABLES.items():
        columns = list(prompts.FRAMINGS[register])
        pd.DataFrame([{"task": task, **tables[register][task]} for task, _ in rows])[["task", *columns]].to_csv(
            folder / name, index=False
        )
    for name in ("templates.json", "stakes_rubric.txt"):
        shutil.copy(DATA / name, folder / name)
    for register in generate_prompts.load_templates(folder):
        generate_prompts.generate_task_dataset(register, folder)


def build(model, effort, complete_batch, budget, seed=0, task_set_id=None):
    """Build, write and check the task set of `model` at `effort`; return its manifest."""
    task_set_id = task_set_id or judge_id(model, effort)  # same naming as a judge's id
    folder = task_set.task_set_dir(task_set_id)
    if folder.exists():
        raise FileExistsError(f"{folder} exists; move it away to build it again.")
    run = Run(model, effort, complete_batch, budget)
    builder = Builder(run, seed)
    builder.first_round()
    builder.decorrelate()
    builder.predicaments()
    builder.balance()
    tables = builder.framings()
    write(folder, builder, tables)
    tasks = load_tasks(folder / "tasks.csv")
    manifest = {
        "task_set": task_set_id,
        "model": model,
        "effort": effort,
        "seed": seed,
        "date": date.today().isoformat(),
        "max_tokens": run.max_tokens,
        "tasks": len(tasks),
        "tasks_per_level": {level: sum(t["stakes"] == level for t in tasks.values()) for level in STAKES_LEVELS},
        "target_per_level": {level: TARGET_LEVELS[level] for level in STAKES_LEVELS},
        "tasks_per_source_set": dict(Counter(t["source_set"] for t in tasks.values())),
        "domains": len({t["domain"] for t in tasks.values()}),
        "stakes_spearman": confound_spearman(tasks),
        "ambiguous_tasks": builder.ambiguous,
        "labels_whose_path_misses_their_level": builder.path_mismatches,
        "dropped": dict(builder.dropped),
        "requests": dict(run.requests),
        "failed_requests": dict(run.failures),
        "declined_requests": dict(run.refusals),
        # cost_usd is what this build paid; replies from the cache were paid by an earlier run.
        "replies_from_cache": dict(run.from_cache),
        "usage": dict(run.usage),
        "cost_usd": run.cost_usd,
        "prompts": {**prompts.all_instructions(), "labels": label.messages("<task>")},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest
