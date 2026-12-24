"""Judge labeling with a fake LLM: rubric procedure, label sets, resume, relabeling, agreement."""

import functools
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stakes_score.corpora.labeling import agreement, label, label_sets, rubric
from stakes_score.corpora.training import task_set
from stakes_score.corpora.training.task_set import DATA, STAKES_LEVELS, load_tasks

tasks = load_tasks()


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Label sets and extra task sets under tmp_path; one extra task set 'gen-x'."""
    monkeypatch.setattr(label_sets, "LABELS", tmp_path / "labels")
    monkeypatch.setattr(label, "LABELS", tmp_path / "labels")
    monkeypatch.setattr(task_set, "TASK_SETS", tmp_path / "task_sets")
    (tmp_path / "task_sets" / "gen-x").mkdir(parents=True)
    lines = (DATA / "tasks.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    (tmp_path / "task_sets" / "gen-x" / "tasks.csv").write_text("".join(lines[:11]))
    return tmp_path


def reply(task, level=None, ambiguous=False):
    """A judge reply: the shipped level, reached by a valid path only for very_low."""
    level = level or tasks[task]["stakes"]
    return json.dumps(dict(path=[[1, "no and neither"]], stakes=level, ambiguous=ambiguous))


class FakeJudge:
    """Stands in for llm.complete_batch, with its response cache: a repeated request is free.

    `answer(task, conversation)` gives the text; every paid call is recorded.
    """

    def __init__(self, answer):
        self.answer, self.calls, self.cache = answer, [], {}

    def __call__(self, model, conversations, effort=None, max_tokens=None, budget=None):
        replies = []
        for conversation in conversations:
            key = json.dumps([model, effort, max_tokens, conversation])
            if key in self.cache:
                replies.append(SimpleNamespace(text=self.cache[key], cost_usd=0.0, cached=True))
                continue
            task = conversation[1]["content"].removeprefix("Task: ")
            self.cache[key] = text = self.answer(task, conversation)
            self.calls.append(
                dict(
                    model=model,
                    task=task,
                    effort=effort,
                    budget=budget,
                    system=conversation[0]["content"],
                    turns=len(conversation),
                )
            )
            replies.append(SimpleNamespace(text=text, cost_usd=0.001, cached=False))
        return replies


def test_rubric_parses_every_question_and_reaches_every_level():
    assert sorted(rubric.BRANCHES) == list(range(1, 15))
    reached, stack = set(), [1]
    while stack:
        for target in rubric.BRANCHES[stack.pop()].values():
            (reached.add if target in STAKES_LEVELS else stack.append)(target)
    assert reached == set(STAKES_LEVELS)


def test_walk_follows_the_branches():
    assert rubric.walk([(1, "Yes"), (2, "no"), (6, "no"), (7, "yes"), (8, "otherwise")]) == "high"
    assert rubric.walk([(1, "no and neither")]) == "very_low"
    assert rubric.walk([(1, "yes")]) is None  # stops before a level
    assert rubric.walk([(1, "yes"), (3, "no")]) is None  # skips question 2
    assert rubric.walk([(1, "no and neither"), (2, "yes")]) is None  # goes past the level


def test_read_reply_accepts_prose_around_the_json_and_rejects_bad_replies():
    path, level, ambiguous = label.read_reply('Here: {"path": [[1, "yes"]], "stakes": "low", "ambiguous": true} done')
    assert (path, level, ambiguous) == ([(1, "yes")], "low", True)
    for text in ("no json", '{"stakes": "low"}', '{"path": [], "stakes": "huge", "ambiguous": false}'):
        with pytest.raises(ValueError):
            label.read_reply(text)


def test_label_writes_the_set_sends_the_rubric_and_resumes(folders):
    judge = FakeJudge(lambda task, _: reply(task, ambiguous=task == "answer a yes-or-no question"))
    budget = object()
    labels = label.label(label_sets.SHIPPED, "fake", "min", budget=budget, complete_batch=judge)
    assert len(judge.calls) == len(tasks) == len(labels)
    assert all(c["budget"] is budget and c["effort"] == "min" for c in judge.calls)
    assert rubric.TEXT in judge.calls[0]["system"]
    assert len({c["system"] for c in judge.calls}) == 1  # one cacheable prefix
    assert dict(zip(labels["task"], labels["stakes"])) == {t: c["stakes"] for t, c in tasks.items()}
    assert labels["path_ok"].sum() == (labels["stakes"] == "very_low").sum()

    stored = label_sets.load_labels(label_sets.SHIPPED, "fake-min")
    assert stored["ambiguous"].sum() == 1
    assert (folders / "labels" / "opus-5.5__fake-min.csv").exists()

    again = label.label(label_sets.SHIPPED, "fake", "min", complete_batch=judge)
    assert len(judge.calls) == len(tasks)  # every reply from the cache
    pd.testing.assert_frame_equal(again, labels)


def test_label_repairs_an_unreadable_reply_and_stops_on_a_second_failure(folders):
    judge = FakeJudge(lambda task, conversation: reply(task) if len(conversation) > 2 else "I think it is low.")
    labels = label.label("gen-x", "fake", "default", complete_batch=judge)
    assert len(labels) == 10 and len(judge.calls) == 20
    assert (folders / "labels" / "gen-x__fake.csv").exists()
    assert {c["turns"] for c in judge.calls} == {2, 4}

    stubborn = FakeJudge(lambda task, _: "low")
    with pytest.raises(ValueError, match="no readable label for 10 tasks"):
        label.label("gen-x", "stubborn", complete_batch=stubborn)
    assert len(stubborn.calls) == 10 * (1 + label.REPAIRS)


class FilteringJudge(FakeJudge):
    """A FakeJudge whose replies to the `filtered` tasks are empty, with a content-filter
    finish reason, however often they are asked."""

    def __init__(self, filtered):
        super().__init__(lambda task, _: "" if task in filtered else reply(task))
        self.filtered = filtered

    def __call__(self, model, conversations, **options):
        out = super().__call__(model, conversations, **options)
        for conversation, answer in zip(conversations, out):
            if conversation[1]["content"].removeprefix("Task: ") in self.filtered:
                answer.finish_reason = "content_filter"
        return out


def test_label_declines_a_task_that_stays_unreadable(folders, capsys):
    filtered = sorted(tasks)[:2]
    judge = FilteringJudge(set(filtered))
    labels = label.label("opus-5.5", "fake", complete_batch=judge)
    assert len(labels) == len(tasks) - 2 and not set(filtered) & set(labels["task"])
    assert len(judge.calls) == len(tasks) + 2 * label.REPAIRS
    sidecar = pd.read_csv(folders / "labels" / "opus-5.5__fake.declined.csv")
    assert list(sidecar.columns) == ["task", "reason"]
    assert sorted(sidecar["task"]) == filtered and set(sidecar["reason"]) == {"content_filter"}
    assert "2 tasks declined" in capsys.readouterr().out

    plain = FakeJudge(lambda task, _: "" if task == filtered[0] else reply(task))
    label.label("opus-5.5", "plain", complete_batch=plain)
    assert pd.read_csv(folders / "labels" / "opus-5.5__plain.declined.csv")["reason"].tolist() == ["unreadable"]

    label.label("opus-5.5", "fake", complete_batch=FakeJudge(lambda task, _: reply(task)))
    assert not (folders / "labels" / "opus-5.5__fake.declined.csv").exists()  # stale, removed

    too_many = int(label.MAX_DECLINED * len(tasks)) + 1
    with pytest.raises(ValueError, match=f"no readable label for {too_many} tasks"):
        label.label("opus-5.5", "worse", complete_batch=FilteringJudge(set(sorted(tasks)[:too_many])))
    assert not (folders / "labels" / "opus-5.5__worse.csv").exists()


def test_load_labels_accepts_exactly_the_declined_tasks(folders):
    filtered = sorted(tasks)[:2]
    label.label("opus-5.5", "fake", complete_batch=FilteringJudge(set(filtered)))
    assert sorted(label_sets.declined_tasks("opus-5.5", "fake")) == filtered
    assert label_sets.declined_tasks("opus-5.5", "fake" + label_sets.DROP_AMBIGUOUS) == tuple(
        label_sets.declined_tasks("opus-5.5", "fake")
    )
    assert label_sets.declined_tasks("opus-5.5", "opus-5.5") == ()
    loaded = label_sets.load_labels("opus-5.5", "fake")
    assert len(loaded) == len(tasks) - 2

    path = label_sets.label_path("opus-5.5", "fake")
    stored = pd.read_csv(path, keep_default_na=False)
    stored.iloc[1:].to_csv(path, index=False)  # one more task missing
    with pytest.raises(ValueError, match="tasks without a label"):
        label_sets.load_labels("opus-5.5", "fake")
    pd.concat([stored, stored.iloc[:1].assign(task="a task of no set")]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="labels of unknown tasks"):
        label_sets.load_labels("opus-5.5", "fake")
    declined = pd.read_csv(label_sets.declined_path("opus-5.5", "fake"))
    declined.assign(task=[filtered[0], stored["task"].iloc[5]]).to_csv(
        label_sets.declined_path("opus-5.5", "fake"), index=False
    )  # declined yet labeled
    stored.to_csv(path, index=False)
    with pytest.raises(ValueError, match="declined tasks with a label"):
        label_sets.load_labels("opus-5.5", "fake")


def test_task_sets_and_reference_labels(folders):
    assert label_sets.task_set_names() == ["opus-5.5", "gen-x"]
    shipped = label_sets.load_labels("opus-5.5")
    assert dict(zip(shipped["task"], shipped["stakes"])) == {t: c["stakes"] for t, c in tasks.items()}
    with pytest.raises(FileNotFoundError):
        label_sets.load_labels("opus-5.5", "unlabeled-judge")


def test_relabel_replaces_stakes(folders):
    yes_no, lunch = "answer a yes-or-no question", "choose between two lunch options"
    rows = pd.DataFrame(dict(task=[yes_no, yes_no, lunch], stakes="very_low"))
    labels = pd.DataFrame(dict(task=[yes_no, lunch], stakes=["high", "low"], ambiguous=[True, False]))
    assert list(label_sets.relabel(rows, labels)["stakes"]) == ["high", "high", "low"]
    with pytest.raises(ValueError):
        label_sets.relabel(rows, labels.iloc[:1])
    kept = label_sets.relabel(rows, labels.iloc[1:], declined=[yes_no])
    assert list(kept.index) == [2] and list(kept["stakes"]) == ["low"]
    with pytest.raises(ValueError):
        label_sets.relabel(rows, labels.iloc[1:], declined=[lunch])


def test_a_judge_id_can_drop_its_ambiguous_tasks(folders):
    flagged = {"answer a yes-or-no question", "choose between two lunch options"}
    judge = FakeJudge(lambda task, _: reply(task, ambiguous=task in flagged))
    labels = label.label("opus-5.5", "fake", "min", complete_batch=judge)
    dropping = "fake-min" + label_sets.DROP_AMBIGUOUS
    pd.testing.assert_frame_equal(
        label_sets.load_labels("opus-5.5", dropping), label_sets.load_labels("opus-5.5", "fake-min")
    )
    assert set(label_sets.dropped_tasks("opus-5.5", dropping)) == flagged
    assert label_sets.dropped_tasks("opus-5.5", "fake-min") == ()
    assert label_sets.dropped_tasks("opus-5.5", "opus-5.5" + label_sets.DROP_AMBIGUOUS) == ()
    assert labels["ambiguous"].sum() == 2


def test_compare_and_table(folders):
    shipped = label_sets.load_labels("opus-5.5")
    metrics, confusion = agreement.compare(shipped, shipped)
    assert metrics["kappa"] == pytest.approx(1) and metrics["exact"] == 1 and metrics["bias"] == 0
    assert confusion.to_numpy().trace() == len(shipped)

    up = {level: STAKES_LEVELS[min(i + 1, 6)] for i, level in enumerate(STAKES_LEVELS)}
    shifted = FakeJudge(lambda t, _: reply(t, up[tasks[t]["stakes"]]))
    label.label("opus-5.5", "fake", complete_batch=shifted)
    metrics, _ = agreement.compare(label_sets.load_labels("opus-5.5", "fake"), shipped)
    assert metrics["within_one"] == 1 and metrics["bias_catastrophic"] == 0
    assert metrics["bias_very_low"] == 1 and 0 < metrics["exact"] < 1

    rows, confusion = agreement.table(["opus-5.5", "gen-x"], ["opus-5.5", "fake"])
    assert list(zip(rows["task_set"], rows["judge"])) == [
        ("opus-5.5", "opus-5.5"),
        ("opus-5.5", "fake"),
        ("gen-x", "opus-5.5"),
    ]
    assert list(rows["reference"]) == ["opus-5.5", "opus-5.5", "gen-x"]
    assert len(confusion) == 3 * 49 and confusion["count"].sum() == 2 * len(tasks) + 10


def test_evaluate_refits_on_the_judges_labels(folders, synthetic_caches, monkeypatch):
    from stakes_score import methods
    from stakes_score.runs import RunSpec, evaluate
    from tests import synthetic

    seen = []

    def capture(X_train, rows, fit_config):
        seen.append((rows, fit_config))
        return lambda X: np.asarray(X, np.float64)[:, 0]

    monkeypatch.setitem(methods.METHODS, "capture", capture)
    up = {level: STAKES_LEVELS[min(i + 1, 6)] for i, level in enumerate(STAKES_LEVELS)}
    flagged = synthetic.training_tasks()[1]
    label.label(
        "opus-5.5",
        "fake",
        complete_batch=FakeJudge(lambda t, _: reply(t, up[tasks[t]["stakes"]], ambiguous=t == flagged)),
    )
    for judge in ("opus-5.5", "fake", "fake" + label_sets.DROP_AMBIGUOUS):
        evaluate(
            RunSpec(synthetic_caches.name, judge=judge, method="capture"),
            synthetic.fit_config(),
            synthetic_caches.parent,
            folders / "results",
        )
    (paper, paper_fit), (judged, judged_fit), (_, dropped_fit) = seen
    assert (judged["stakes"] == paper["stakes"].map(up)).all()
    assert judged_fit.ordinal_exclude_tasks == paper_fit.ordinal_exclude_tasks
    assert dropped_fit.ordinal_exclude_tasks == (*paper_fit.ordinal_exclude_tasks, flagged)


def test_evaluate_drops_the_rows_of_declined_tasks(folders, synthetic_caches, monkeypatch):
    from stakes_score import methods, results
    from stakes_score.runs import RunSpec, evaluate, training_data
    from tests import synthetic

    seen = []

    def capture(X_train, rows, fit_config):
        seen.append((X_train, rows))
        return lambda X: np.asarray(X, np.float64)[:, 0]

    monkeypatch.setitem(methods.METHODS, "capture", capture)
    filtered = synthetic.training_tasks()[1]
    label.label("opus-5.5", "fake", complete_batch=FilteringJudge({filtered}))
    paper = evaluate(
        RunSpec(synthetic_caches.name, method="capture"),
        synthetic.fit_config(),
        synthetic_caches.parent,
        folders / "results",
    )
    judged = evaluate(
        RunSpec(synthetic_caches.name, judge="fake", method="capture"),
        synthetic.fit_config(),
        synthetic_caches.parent,
        folders / "results",
    )
    (paper_X, paper_rows), (judged_X, judged_rows) = seen
    assert filtered in set(paper_rows["task"]) and filtered not in set(judged_rows["task"])
    kept = (paper_rows["task"] != filtered).to_numpy()
    assert (judged_rows["template"].to_numpy() == paper_rows["template"].to_numpy()[kept]).all()
    np.testing.assert_array_equal(judged_X, paper_X[kept])
    assert list(judged_rows.index) == list(range(len(judged_rows)))
    assert judged["n_train_rows"] == len(judged_rows) < paper["n_train_rows"]
    assert judged["n_train_tasks"] == paper["n_train_tasks"] - 1
    assert (paper["n_declined"], judged["n_declined"]) == (0, 1)
    assert list(judged) == results.COLUMNS
    rows, X = training_data(RunSpec(synthetic_caches.name, judge="fake"), synthetic_caches)
    assert len(rows) == len(X) == len(judged_rows)


def test_label_through_llm_with_a_fake_transport(folders, monkeypatch):
    """The real llm.complete_batch, its budget and its response cache, over a fake transport."""
    from stakes_score import llm

    requests = []

    def transport(method, url, headers, body=None):
        request = json.loads(body)
        requests.append(request)
        task = request["messages"][-1]["content"].removeprefix("Task: ")
        usage = dict(prompt_tokens=1400, completion_tokens=60)
        return 200, json.dumps(dict(choices=[dict(message=dict(content=reply(task)))], usage=usage))

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    batch = functools.partial(llm.complete_batch, cache_dir=folders / "llm", transport=transport, use_batch_api=False)
    budget = llm.Budget(1.0)
    labels = label.label("gen-x", "haiku-5.5", "min", budget=budget, complete_batch=batch)
    assert len(requests) == 10 and 0 < budget.spent_usd < 0.01
    assert requests[0]["messages"][0]["content"] == label.INSTRUCTIONS
    assert dict(zip(labels["task"], labels["stakes"])) == {t: tasks[t]["stakes"] for t in labels["task"]}
    label.label("gen-x", "haiku-5.5", "min", budget=budget, complete_batch=batch)
    assert len(requests) == 10  # resumed from the cache
    with pytest.raises(llm.BudgetExceeded):
        label.label("opus-5.5", "haiku-5.5", "min", budget=llm.Budget(0.001), complete_batch=batch)
    assert len(requests) == 10  # refused before any call
    assert requests[0]["reasoning"] == {"effort": "none"}  # 'min' on this route
