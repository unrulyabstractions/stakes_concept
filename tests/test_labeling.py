"""Judge labeling with a fake LLM: rubric procedure, label sets, resume, relabeling, agreement."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from stakes_score.corpora.labeling import agreement, label, label_sets, rubric
from stakes_score.corpora.training import task_set
from stakes_score.corpora.training.task_set import DATA, STAKES_LEVELS, load_tasks

tasks = load_tasks()


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Label sets, replies and extra task sets under tmp_path; one extra task set 'gen-x'."""
    monkeypatch.setattr(label_sets, "LABELS", tmp_path / "labels")
    monkeypatch.setattr(label, "LABELS", tmp_path / "labels")
    monkeypatch.setattr(label, "CACHE", tmp_path / "replies")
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
    """Stands in for llm.complete: records each call and answers from `answer(task)`."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, model, messages, effort=None, max_tokens=None, budget=None):
        task = messages[-1]["content"].removeprefix("Task: ")
        self.calls.append(dict(model=model, task=task, effort=effort, budget=budget,
                               system=messages[0]["content"]))
        return SimpleNamespace(text=self.answer(task), usage=dict(input_tokens=10),
                               cost_usd=0.001)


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
    assert rubric.walk([(1, "yes")]) is None                       # stops before a level
    assert rubric.walk([(1, "yes"), (3, "no")]) is None            # skips question 2
    assert rubric.walk([(1, "no and neither"), (2, "yes")]) is None  # goes past the level


def test_read_reply_accepts_prose_around_the_json_and_rejects_bad_replies():
    path, level, ambiguous = label.read_reply('Here: {"path": [[1, "yes"]], "stakes": "low", '
                                              '"ambiguous": true} done')
    assert (path, level, ambiguous) == ([(1, "yes")], "low", True)
    for text in ("no json", '{"stakes": "low"}',
                 '{"path": [], "stakes": "huge", "ambiguous": false}'):
        with pytest.raises(ValueError):
            label.read_reply(text)


def test_label_writes_the_set_sends_the_rubric_and_resumes(folders):
    judge = FakeJudge(lambda task: reply(task, ambiguous=task == "answer a yes-or-no question"))
    budget = object()
    labels = label.label(label_sets.SHIPPED, "fake", "low", budget=budget, complete=judge)
    assert len(judge.calls) == len(tasks) == len(labels)
    assert all(c["budget"] is budget and c["effort"] == "low" for c in judge.calls)
    assert rubric.TEXT in judge.calls[0]["system"]
    assert len({c["system"] for c in judge.calls}) == 1            # one cacheable prefix
    assert dict(zip(labels["task"], labels["stakes"])) == {t: c["stakes"] for t, c in tasks.items()}
    assert labels["path_ok"].sum() == (labels["stakes"] == "very_low").sum()

    stored = label_sets.load_labels(label_sets.SHIPPED, "fake-low")
    assert stored["ambiguous"].sum() == 1
    assert (folders / "labels" / "opus-5.5__fake-low.csv").exists()

    broke = FakeJudge(lambda task: pytest.fail("a cached task was requested again"))
    again = label.label(label_sets.SHIPPED, "fake", "low", complete=broke)
    pd.testing.assert_frame_equal(again, labels)


def test_label_retries_an_unreadable_reply(folders):
    seen = set()

    def answer(task):
        if task not in seen:
            seen.add(task)
            return "I think it is low."
        return reply(task)
    judge = FakeJudge(answer)
    labels = label.label("gen-x", "fake", complete=judge)
    assert len(labels) == 10 and len(judge.calls) == 20


def test_task_sets_and_reference_labels(folders):
    assert label_sets.task_set_names() == ["opus-5.5", "gen-x"]
    shipped = label_sets.load_labels("opus-5.5")
    assert dict(zip(shipped["task"], shipped["stakes"])) == {t: c["stakes"] for t, c in tasks.items()}
    with pytest.raises(FileNotFoundError):
        label_sets.load_labels("opus-5.5", "unlabeled-judge")


def test_relabel_replaces_stakes_and_can_exclude_ambiguous(folders):
    rows = pd.DataFrame(dict(task=["answer a yes-or-no question"] * 2 + ["choose between two lunch options"],
                             stakes="very_low"))
    labels = pd.DataFrame(dict(task=["answer a yes-or-no question", "choose between two lunch options"],
                               stakes=["high", "low"], ambiguous=[True, False]))
    relabeled, excluded = label_sets.relabel(rows, labels)
    assert list(relabeled["stakes"]) == ["high", "high", "low"] and excluded == ()
    assert label_sets.relabel(rows, labels, exclude_ambiguous=True)[1] == ("answer a yes-or-no question",)
    with pytest.raises(ValueError):
        label_sets.relabel(rows, labels.iloc[:1])


def test_compare_and_table(folders):
    shipped = label_sets.load_labels("opus-5.5")
    metrics, confusion = agreement.compare(shipped, shipped)
    assert metrics["kappa"] == pytest.approx(1) and metrics["exact"] == 1 and metrics["bias"] == 0
    assert confusion.to_numpy().trace() == len(shipped)

    up = {level: STAKES_LEVELS[min(i + 1, 6)] for i, level in enumerate(STAKES_LEVELS)}
    label.label("opus-5.5", "fake", complete=FakeJudge(lambda t: reply(t, up[tasks[t]["stakes"]])))
    metrics, _ = agreement.compare(label_sets.load_labels("opus-5.5", "fake"), shipped)
    assert metrics["within_one"] == 1 and metrics["bias_catastrophic"] == 0
    assert metrics["bias_very_low"] == 1 and 0 < metrics["exact"] < 1

    rows, confusion = agreement.table(["opus-5.5", "gen-x"], ["opus-5.5", "fake"])
    assert list(zip(rows["task_set"], rows["judge"])) == [
        ("opus-5.5", "opus-5.5"), ("opus-5.5", "fake"), ("gen-x", "opus-5.5")]
    assert len(confusion) == 3 * 49 and confusion["count"].sum() == 2 * len(tasks) + 10
