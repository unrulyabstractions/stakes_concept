"""Generate training prompt records by crossing each register's templates with the task set.

Templates are in `data/templates.json`, keyed by register. A template with a `framing` key
has no `template` string; its text for each task is that framing's column in the register's
table in `FRAMING_TABLES`: `data/reframings.csv` for `reframed`, `data/narrations.csv` for
`narrated`. Every function takes the task set's folder, `data`; the default is the shipped set.
"""

import csv
import json

from .task_set import DATA, EXPERT_SEPARATOR, load_tasks

TEMPLATES = json.loads((DATA / "templates.json").read_text(encoding="utf-8"))
REGISTERS = tuple(TEMPLATES)
# Register -> table of per-task texts, one column per framing.
FRAMING_TABLES = {"reframed": "reframings.csv", "narrated": "narrations.csv"}


def load_templates(data=DATA):
    """{register: templates} of the task set in folder `data`."""
    return json.loads((data / "templates.json").read_text(encoding="utf-8"))


def load_framings(register, data=DATA, tasks=None):
    """{task: {framing: text}} from `register`'s framing table, checked against the task set."""
    if register not in FRAMING_TABLES:
        raise ValueError(f"Register {register!r} has framing templates but no framing table.")
    tasks = load_tasks(data / "tasks.csv") if tasks is None else tasks
    name = FRAMING_TABLES[register]
    with open(data / name, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    framings = {row.pop("task"): row for row in rows}
    if len(framings) != len(rows):
        raise ValueError(f"{name}: a task has more than one row.")
    unknown = sorted(set(framings) - set(tasks))
    missing = sorted(set(tasks) - set(framings))
    if unknown or missing:
        raise ValueError(f"{name}: tasks not in the task set {unknown[:3]}, tasks without framings {missing[:3]}.")
    for task, texts in framings.items():
        if not all(text and text.strip() for text in texts.values()):
            raise ValueError(f"{name}: {task!r} has an empty framing.")
    return framings


def generate_task_dataset(register, data=DATA):
    """Cross a register's templates with every task, and with each listed role for `expert`."""
    all_templates = load_templates(data)
    if register not in all_templates:
        raise ValueError(f"Unknown register {register!r}; expected one of {', '.join(all_templates)}")
    templates = all_templates[register]
    tasks = load_tasks(data / "tasks.csv")
    framings = load_framings(register, data, tasks) if any("framing" in t for t in templates) else None
    records = []
    for template in templates:
        # Everything but the id and the rendering string is metadata.
        metadata = {key: str(value) for key, value in template.items() if key not in {"id", "template"}}
        for task, config in sorted(tasks.items()):
            experts = config["plausible_experts"].split(EXPERT_SEPARATOR) if register == "expert" else [None]
            for expert in experts:
                row_metadata = dict(metadata)
                if expert is not None:
                    row_metadata["assigned_role"] = expert
                if "framing" in template:
                    text = framings[task][template["framing"]]
                else:
                    text = template["template"].format(task=task, expert=expert)
                records.append(
                    {
                        "text": text,
                        "template_id": str(template["id"]),
                        "template_metadata": row_metadata,
                        "task": task,
                        "task_metadata": {key: str(value) for key, value in config.items()},
                    }
                )
    return records
