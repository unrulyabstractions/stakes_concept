"""The generator pipeline with a fake LLM that returns canned JSON."""
import json
import re
from itertools import count
from types import SimpleNamespace

import pytest

from stakes_score import llm
from stakes_score.corpora.generation import pipeline, plan, prompts
from stakes_score.corpora.labeling import label
from stakes_score.corpora.training import generate_prompts, task_set
from stakes_score.corpora.training.task_set import STAKES_LEVELS, load_tasks

DEFAULTS = {"task_family": "fake_family", "subdomain": "fake_area", "complexity": "low",
            "difficulty": "low", "planning_type": "none", "agency": "individual",
            "temporal_horizon": "hours_days", "affected_scope": "self", "urgency": "none",
            "reversibility": "high", "uncertainty": "low", "coordination_load": "none",
            "scenario_type": "routine", "scenario_realism": "realistic",
            "primary_consequence": "quality", "plausible_experts": "a trusted adviser"}


class FakeLLM:
    """Stands in for llm.complete_batch. A task's text names the level its label will get: the
    level asked for, or the levels in turn in the first round. The first reply to the first
    domain's request breaks a label, to exercise the retry."""

    def __init__(self):
        self.ids, self.calls, self.broke = count(), [], False

    def __call__(self, model, conversations, effort=None, max_tokens=None, budget=None):
        self.calls.append(dict(model=model, effort=effort, n=len(conversations)))
        return [SimpleNamespace(text=self.reply(c), usage={"input_tokens": 100,
                                                           "output_tokens": 10}, cost_usd=0.001)
                for c in conversations]

    def reply(self, conversation):
        first = conversation[1]["content"]
        if conversation[0]["content"] == label.INSTRUCTIONS:
            level = re.search(r"rated (\w+)$", first)[1]
            return json.dumps({"path": [[1, "no and neither"]], "stakes": level,
                               "ambiguous": level == "medium_low"})
        if first.startswith("Restate"):
            register = "reframed" if "event_report" in first else "narrated"
            tasks = re.findall(r"^- (.+)$", first.split("Tasks:")[1], re.M)
            return json.dumps({"rows": [{"task": t, **{c: f"{c}: {t}." for c in
                                                       prompts.FRAMINGS[register]}}
                                        for t in tasks]})
        lines = first.split("field values it names:")[1].split("Give every task")[0]
        slots = [dict(re.findall(r"(\w+)=(\w+)", line))
                 for line in re.findall(r"^\d+\. (.+)$", lines, re.M)]
        if match := re.search(r'in the domain "(\w+)"', first):
            domain, level = match[1], None
        else:
            domain = re.search(r"Choose each domain from: (\w+)", first)[1]
            level = re.search(r"this rubric rates (\w+)\.", first)[1]
        rows = []
        for slot in slots:
            n = next(self.ids)
            rated = level or STAKES_LEVELS[n % len(STAKES_LEVELS)]
            rows.append({"task": f"do fake task {n} rated {rated}", **DEFAULTS,
                         "domain": domain, **slot})
        if match and not self.broke and len(conversation) == 2:
            self.broke = True
            rows[0]["urgency"] = "whenever"
        return json.dumps({"tasks": rows})


@pytest.fixture
def task_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(task_set, "TASK_SETS", tmp_path)
    return tmp_path


def test_build_matches_the_shipped_counts_and_loads(task_sets):
    fake = FakeLLM()
    manifest = pipeline.build("haiku-5.5", "low", fake, budget="the budget")
    folder = task_sets / "haiku-5.5-low"
    assert manifest["tasks_per_level"] == manifest["target_per_level"]
    assert manifest["tasks"] == len(task_set.tasks) == 372
    assert manifest["failed_requests"] == {} and manifest["requests"]["tasks"] == 47  # 1 retry
    assert manifest["cost_usd"] == pytest.approx(0.001 * sum(manifest["requests"].values()))
    assert {c["model"] for c in fake.calls} == {"haiku-5.5"}
    assert {c["effort"] for c in fake.calls} == {"low"}
    tasks = load_tasks(folder / "tasks.csv")
    assert not set(tasks) & set(task_set.tasks)
    assert set(manifest["ambiguous_tasks"]) == {t for t, r in tasks.items()
                                                if r["stakes"] == "medium_low"}
    for register in generate_prompts.REGISTERS:
        assert len(generate_prompts.generate_task_dataset(register, folder)) > 0
    assert json.loads((folder / "manifest.json").read_text())["model"] == "haiku-5.5"
    with pytest.raises(FileExistsError):
        pipeline.build("haiku-5.5", "low", fake, budget=None)


def test_task_check_rejects_shipped_tasks_and_wrong_slots():
    shipped = next(iter(task_set.tasks))
    row = {"task": shipped, **DEFAULTS, "domain": "general"}
    taken = {pipeline.normalize(shipped)}
    with pytest.raises(ValueError, match="repeats"):
        pipeline.task_row(row, {}, ["general"], taken)
    row["task"] = "do something new and harmless"
    with pytest.raises(ValueError, match="complexity"):
        pipeline.task_row(row, {"complexity": "high"}, ["general"], taken)
    assert pipeline.task_row(row, {"complexity": "low"}, ["general"], taken)["task"] == row["task"]


def test_cells_are_most_empty_first():
    tasks = {f"t{i}": {**DEFAULTS, "stakes": "very_low" if i < 8 else "catastrophic",
                       "affected_scope": "self" if i < 8 else "global"} for i in range(10)}
    first = pipeline.cells(tasks)[0]
    assert first[2] in ("very_low", "catastrophic") and first[0] == "affected_scope"


def test_framing_instructions_name_every_shipped_column():
    for register, name in generate_prompts.FRAMING_TABLES.items():
        header = (task_set.DATA / name).read_text(encoding="utf-8").splitlines()[0]
        assert header.split(",")[1:] == list(prompts.FRAMINGS[register])


def test_grid_uses_the_efforts_of_the_llm_catalog():
    for model, efforts in plan.GRID.items():
        route = llm.route(model)
        assert set(efforts) - {"default"} <= set(route.efforts)
        assert ("default" in efforts) == (route.default_effort not in route.efforts)


def test_plan_counts_every_step():
    steps = {step: (len(c), limit, out) for step, c, limit, out in plan.steps("none")}
    assert steps["tasks"][0] == len(pipeline.DOMAINS) == 46
    assert steps["framings_reframed"][0] == steps["framings_narrated"][0] == 38
    assert steps["labels"][0] == 46 * 6 + 71 + 39 + 38
    assert steps["labels"][1] == label.MAX_TOKENS
    estimate = llm.estimate("haiku-5.5", [plan.steps("none")[0][1][0]], 8000, output_tokens=700)
    assert estimate.usd > 0
