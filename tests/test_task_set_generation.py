"""The generator pipeline with a fake LLM that returns canned JSON."""

import functools
import json
import re
from itertools import count
from types import SimpleNamespace

import pytest

from stakes_score import llm
from stakes_score.corpora.generation import __main__ as cli
from stakes_score.corpora.generation import pipeline, plan, prompts
from stakes_score.corpora.labeling import label
from stakes_score.corpora.training import generate_prompts, task_set
from stakes_score.corpora.training.task_set import STAKES_LEVELS, load_tasks

# The fake tasks share most field values, so some confound correlations are undefined.
pytestmark = pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")

DEFAULTS = {
    "task_family": "fake_family",
    "subdomain": "fake_area",
    "complexity": "low",
    "difficulty": "low",
    "planning_type": "none",
    "agency": "individual",
    "temporal_horizon": "hours_days",
    "affected_scope": "self",
    "urgency": "none",
    "reversibility": "high",
    "uncertainty": "low",
    "coordination_load": "none",
    "scenario_type": "routine",
    "scenario_realism": "realistic",
    "primary_consequence": "quality",
    "plausible_experts": "a trusted adviser",
}


class FakeLLM:
    """Stands in for llm.complete_batch. A task's text names the level its label will get: the
    level asked for, or the levels in turn in the first round. The first reply to the first
    domain's request breaks a label, to exercise the retry."""

    def __init__(self):
        self.ids, self.calls, self.broke = count(), [], False

    def __call__(self, model, conversations, effort=None, max_tokens=None, budget=None):
        self.calls.append(dict(model=model, effort=effort, n=len(conversations)))
        return [
            SimpleNamespace(text=self.reply(c), usage={"input_tokens": 100, "output_tokens": 10}, cost_usd=0.001)
            for c in conversations
        ]

    def reply(self, conversation):
        first = conversation[1]["content"]
        if conversation[0]["content"] == label.INSTRUCTIONS:
            level = re.search(r"rated (\w+)$", first)[1]
            return json.dumps({"path": [[1, "no and neither"]], "stakes": level, "ambiguous": level == "medium_low"})
        if first.startswith("Restate"):
            register = "reframed" if "event_report" in first else "narrated"
            tasks = re.findall(r"^- (.+)$", first.split("Tasks:")[1], re.M)
            return json.dumps(
                {"rows": [{"task": t, **{c: f"{c}: {t}." for c in prompts.FRAMINGS[register]}} for t in tasks]}
            )
        lines = first.split("field values it names:")[1].split("Give every task")[0]
        slots = [dict(re.findall(r"(\w+)=(\w+)", line)) for line in re.findall(r"^\d+\. (.+)$", lines, re.M)]
        if match := re.search(r'in the domain "(\w+)"', first):
            domain, level = match[1], None
        else:
            domain = None
            level = re.search(r"this rubric rates (\w+)\.", first)[1]
        rows = []
        for slot in slots:
            n = next(self.ids)
            rated = level or STAKES_LEVELS[n % len(STAKES_LEVELS)]
            rows.append(
                {
                    "task": f"do fake task {n} rated {rated}",
                    **DEFAULTS,
                    **({"domain": domain} if domain else {}),
                    **slot,
                }
            )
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
    assert set(manifest["ambiguous_tasks"]) == {t for t, r in tasks.items() if r["stakes"] == "medium_low"}
    for register in generate_prompts.REGISTERS:
        assert len(generate_prompts.generate_task_dataset(register, folder)) > 0
    assert json.loads((folder / "manifest.json").read_text())["model"] == "haiku-5.5"
    with pytest.raises(FileExistsError):
        pipeline.build("haiku-5.5", "low", fake, budget=None)


def test_a_moderated_request_is_declined_and_not_asked_again():
    moderated = SimpleNamespace(text="", usage={}, cost_usd=0.0, finish_reason="moderation")
    run = pipeline.Run("haiku-5.5", "low", lambda model, conversations, **options: [moderated], budget=None)
    assert run.ask_all("tasks", [(["prompt"], lambda text: (text, []))]) == [None]
    assert run.requests == {"tasks": 1} and run.refusals == {"tasks": 1} and not run.failures


def test_a_task_without_framings_leaves_the_ambiguous_list(monkeypatch):
    builder = pipeline.Builder(SimpleNamespace(ask_all=lambda step, requests: []), seed=0)
    builder.tasks, builder.ambiguous = {"a": {"stakes": "low"}}, ["a"]
    builder.framings()
    assert builder.tasks == {} and builder.ambiguous == []


def test_build_through_the_llm_client_under_a_budget_and_resumes_from_its_cache(task_sets, tmp_path, monkeypatch):
    """The real llm.complete_batch on a fake HTTP transport: effort fields, cost, cache."""
    fake, bodies = FakeLLM(), []

    def transport(method, url, headers, body=None, timeout=600):
        request = json.loads(body)
        bodies.append(request)
        usage = {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 0.0001}
        return 200, json.dumps({"choices": [{"message": {"content": fake.reply(request["messages"])}}], "usage": usage})

    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-key")
    complete_batch = functools.partial(
        llm.complete_batch, transport=transport, cache_dir=tmp_path / "cache", use_batch_api=False
    )
    with pytest.raises(llm.BudgetExceeded):
        pipeline.build("gpt-6-luna", "max", complete_batch, llm.Budget(0.001))
    budget = llm.Budget(1.0)
    manifest = pipeline.build("gpt-6-luna", "max", complete_batch, budget, task_set_id="a")
    assert manifest["tasks"] == 372 and manifest["dropped"].get("unlabeled", 0) == 0
    assert {b["model"] for b in bodies} == {"openai/gpt-6-luna"}
    assert {json.dumps(b["reasoning"]) for b in bodies} == {'{"effort": "max"}'}
    assert manifest["cost_usd"] == pytest.approx(budget.spent_usd)
    assert manifest["cost_usd"] == pytest.approx(0.0001 * sum(manifest["requests"].values()))
    calls = len(bodies)
    fake.ids = count()  # the same replies again
    again = pipeline.build("gpt-6-luna", "max", complete_batch, budget, task_set_id="b")
    assert len(bodies) == calls and again["cost_usd"] == 0.0
    assert (task_sets / "a" / "tasks.csv").read_bytes() == (task_sets / "b" / "tasks.csv").read_bytes()


class DecliningLLM(FakeLLM):
    """FakeLLM, but the provider declines the first-round request of one domain, failing the
    whole wave as llm.complete_batch does."""

    def __init__(self, domain, message="HTTP 400: Invalid prompt: your prompt was flagged"):
        super().__init__()
        self.domain, self.message = domain, message

    def __call__(self, model, conversations, **options):
        if any(f'in the domain "{self.domain}"' in c[1]["content"] for c in conversations):
            raise llm.CallFailed(f"openrouter openai/gpt-6-luna: {self.message}")
        return super().__call__(model, conversations, **options)


def test_a_declined_request_is_dropped_and_the_build_goes_on(task_sets):
    domain = pipeline.DOMAINS[0]
    manifest = pipeline.build("gpt-6-luna", "none", DecliningLLM(domain), budget=None)
    assert manifest["declined_requests"] == {"tasks": 1}
    assert manifest["tasks_per_level"] == manifest["target_per_level"]
    with pytest.raises(llm.CallFailed, match="401"):
        pipeline.build("gpt-6-luna", "none", DecliningLLM(domain, "HTTP 401: no key"), budget=None, task_set_id="other")


def test_labels_keep_the_judge_request_except_at_max_effort():
    for effort in ("none", "low", "medium", "default"):
        assert pipeline.label_max_tokens(effort) == label.MAX_TOKENS
    assert pipeline.label_max_tokens("max") == pipeline.MAX_TOKENS["max"] > label.MAX_TOKENS
    limits = {}
    fake = FakeLLM()

    def recording(model, conversations, effort=None, max_tokens=None, budget=None):
        for c in conversations:
            limits.setdefault(c[0]["content"] == label.INSTRUCTIONS, set()).add(max_tokens)
        return fake(model, conversations, effort, max_tokens, budget)

    run = pipeline.Run("haiku-5.5", "max", recording, budget=None)
    pipeline.Builder(run, seed=0).first_round()
    assert limits == {True: {pipeline.MAX_TOKENS["max"]}, False: {pipeline.MAX_TOKENS["max"]}}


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
    tasks = {
        f"t{i}": {
            **DEFAULTS,
            "stakes": "very_low" if i < 8 else "catastrophic",
            "affected_scope": "self" if i < 8 else "global",
        }
        for i in range(10)
    }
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


def test_a_live_build_calls_synchronously_and_prints_its_spend_when_stopped(monkeypatch, capsys):
    seen = []

    def stopped(model, effort, complete_batch, budget, seed=0):
        seen.append(complete_batch.keywords)
        budget.reserve(0.5)
        budget.settle(0.5, 0.25)
        raise llm.BudgetExceeded("stopped")

    monkeypatch.setattr(cli, "build", stopped)
    monkeypatch.setattr("sys.argv", ["generation", "--model", "haiku-5.5", "--effort", "max", "--budget", "1"])
    with pytest.raises(llm.BudgetExceeded):
        cli.main()
    assert seen == [{"use_batch_api": False}]
    assert capsys.readouterr().out.splitlines()[-1] == "Budget(cap=$1.00, spent=$0.2500)"


def test_dry_run_prices_the_grid_and_calls_nothing(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["generation", "--grid", "--budget", "40", "--dry-run"])
    monkeypatch.setattr(llm, "complete_batch", None)
    cli.main()
    assert capsys.readouterr().out.splitlines()[-1].startswith("14 builds: expected $")
