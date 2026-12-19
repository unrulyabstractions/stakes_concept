"""A task set in any folder loads and renders like the shipped one."""

import shutil

import pytest

from stakes_score.corpora.training import generate_prompts, task_set


def test_default_task_set_is_the_shipped_folder():
    assert task_set.task_set_dir() == task_set.DATA
    assert task_set.task_set_dir("haiku-4.5-low") == task_set.TASK_SETS / "haiku-4.5-low"


def test_copied_task_set_renders_the_same_prompts(tmp_path):
    for name in ("tasks.csv", "templates.json", "reframings.csv", "narrations.csv"):
        shutil.copy(task_set.DATA / name, tmp_path / name)
    for register in ("expert", "reframed", "narrated"):
        assert generate_prompts.generate_task_dataset(register, tmp_path) == generate_prompts.generate_task_dataset(
            register
        )


def test_check_task_rejects_a_bad_label():
    name, row = next(iter(task_set.tasks.items()))
    row = {key: value for key, value in row.items() if key != "stakes_score"}
    task_set.check_task(name, row)
    with pytest.raises(ValueError, match="stakes"):
        task_set.check_task(name, {**row, "stakes": "severe"})
    with pytest.raises(ValueError, match="plausible_experts"):
        task_set.check_task(name, {**row, "plausible_experts": "a nurse"})
