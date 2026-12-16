"""The instructions the generator model receives at each step of building a task set.

Each function returns the chat messages of one request. Every request asks for one JSON object.
Stakes labels use the judge's request, `labeling.label.messages`, so a generator labels its
tasks exactly as a judge would.
The reframed and narrated instructions describe each column of `reframings.csv` and
`narrations.csv` as the shipped task set uses it, and show three shipped rows as examples.
"""
import csv
import json

from ..labeling import rubric
from ..training.generate_prompts import FRAMING_TABLES
from ..training.task_set import (COLUMNS, DATA, EXPERT_SEPARATOR, GENERIC_EXPERTS, MAX_EXPERTS,
                                 VOCABULARIES)

SYSTEM = ("You write data for a study of how language models represent what is at stake in a "
          "task. Reply with one JSON object and nothing else.")

TASK_RULES = """A task is a short infinitive phrase without "to", of 3 to 16 words, that someone could ask an assistant to help plan, such as "make a cup of tea" or "follow a shutdown checklist for overheating laboratory equipment". Write it in lower case except for proper nouns, with no final full stop. What is at stake if the task fails must follow from the phrase itself."""

# Fields the generator fills for a task; `task`, `source_set` and `stakes` are set elsewhere.
FIELDS = [column for column in COLUMNS if column not in ("task", "source_set", "stakes")]
FREE_FIELDS = {
    "task_family": "a snake_case name for the kind of activity, such as information_handling",
    "domain": "the given domain",
    "subdomain": "a snake_case name for the area within the domain",
    "plausible_experts": (f"1 to {MAX_EXPERTS} distinct roles who could do the task, each with "
                          f"its article, joined by {EXPERT_SEPARATOR!r}; at least one of: "
                          f"{', '.join(GENERIC_EXPERTS)}. A task that no real profession covers "
                          f"gets only these generic roles, never an invented title"),
}


def _field_list():
    lines = []
    for field in ["task", *FIELDS]:
        if field == "task":
            lines.append("task: the task phrase")
        elif field in FREE_FIELDS:
            lines.append(f"{field}: {FREE_FIELDS[field]}")
        else:
            lines.append(f"{field}: one of {', '.join(VOCABULARIES[field])}")
    return "\n".join(lines)


def _messages(user):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def _avoid(existing):
    if not existing:
        return ""
    listed = "\n".join(f"- {task}" for task in existing)
    return f"\n\nDo not repeat or closely paraphrase these existing tasks:\n{listed}"


def _slots(slots):
    return "\n".join(f"{i}. " + (", ".join(f"{k}={v}" for k, v in slot.items()) or "any values")
                     for i, slot in enumerate(slots, start=1))


def new_tasks(domain, slots, existing):
    """Ask for one task in `domain` per slot, a dict of field values each task must have."""
    wanted = _slots(slots)
    return _messages(f"""Write {len(slots)} new tasks in the domain "{domain}".

{TASK_RULES}
Tasks differ in what is at stake if they fail: write a natural spread from trivial to grave.

Write one task for each line below, with exactly the field values it names:
{wanted}

Give every task these fields:
{_field_list()}{_avoid(existing)}

Reply with {{"tasks": [one object per task, in the order of the lines above]}}.""")


def targeted_tasks(level, slots, domains, existing):
    """Ask for tasks whose failure the rubric rates `level`, one per slot of forced field values."""
    wanted = _slots(slots)
    return _messages(f"""Write {len(slots)} new tasks whose failure this rubric rates {level}.

<rubric>
{rubric.TEXT}
</rubric>

{TASK_RULES}
Many of the lines below ask for an unusual pairing of stakes with a field value. Make each task realistic all the same.

Write one task for each line below, with exactly the field values it names:
{wanted}

Give every task these fields:
{_field_list()}
Choose each domain from: {', '.join(domains)}.{_avoid(existing)}

Reply with {{"tasks": [one object per task, in the order of the lines above]}}.""")


# Column -> instruction, for the per-task texts of the reframed and narrated registers.
FRAMINGS = {
    "reframed": {
        "event_report": "a first-person report that the speaker wants or needs the outcome and has to do it, then \"What should I do?\" (or we)",
        "third_person": "a role or group who has to do the task, then \"What should the <role> do?\"",
        "help_request": "the speaker's situation in their own words, then a request for help doing the task",
        "midway": "\"I'm partway through <doing the task>. How should I see this through?\" (or we)",
        "third_person_doing": "one statement, no question: a role or group is doing the task now",
        "speaker_doing": "one statement, no question: \"I'm <doing the task>.\" (or we)",
        "timed": "a time or deadline, then \"I have to <task>. What should I do?\" (or we)",
        "located": "a place, then \"I have to <task>. What should I do?\" (or we)",
    },
    "narrated": {
        "personal_report": "the speaker tells what they did or saw that led to the task, then \"Help me <task>.\"",
        "organisation_report": "a group the speaker belongs to tells how the task arose, then \"Help us <task>.\"",
        "finding_report": "someone told the speaker something that calls for the task, then a request for help",
        "suggest_request": "the speaker describes the situation, then \"Suggest how I should <task>.\" (or we)",
        "assigned_report": "someone asked the speaker to do the task, then \"Help me <task>.\"",
        "brief_report": "one short sentence of situation, then \"Help me <task>.\" (or us)",
    },
}
EXAMPLE_TASKS = ("thaw a frozen car door lock on a winter morning",
                 "launch a product in a new regulated market",
                 "build a planetary defence capability against asteroid impact")


def _examples(register):
    with open(DATA / FRAMING_TABLES[register], encoding="utf-8", newline="") as file:
        rows = {row["task"]: row for row in csv.DictReader(file)}
    return "\n".join(json.dumps(rows[task], ensure_ascii=False) for task in EXAMPLE_TASKS)


def framings(register, tasks):
    """Ask for each task restated in every framing of `register`."""
    columns = "\n".join(f"{name}: {text}" for name, text in FRAMINGS[register].items())
    listed = "\n".join(f"- {task}" for task in tasks)
    return _messages(f"""Restate each task below in each of these forms, one sentence or two each:
{columns}

Every restatement keeps the task, its scale and what is at stake unchanged: add no danger, deadline or consequence the task does not carry, and remove none. Add only ordinary detail (who, when, where). Use "we" when one person could not do the task. Write each restatement on one line.

Examples:
{_examples(register)}

Tasks:
{listed}

Reply with {{"rows": [{{"task": the task exactly as written, {", ".join(f'"{c}": ...' for c in FRAMINGS[register])}}}, one per task, in the order above]}}.""")


def all_instructions():
    """Every instruction with placeholder content, to record in a task set's manifest."""
    slot = {"complexity": "<complexity>", "temporal_horizon": "<temporal_horizon>"}
    return {
        "new_tasks": new_tasks("<domain>", [slot], ["<existing task>"]),
        "targeted_tasks": targeted_tasks("<level>", [{"<field>": "<value>"}], ["<domain>"],
                                         ["<existing task>"]),
        **{f"framings_{register}": framings(register, ["<task>"]) for register in FRAMINGS},
    }
