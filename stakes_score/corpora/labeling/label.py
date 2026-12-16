"""One judge's label set for one task set: the rubric applied to each task by a judge LLM.

One task per request, the rubric first as a fixed prefix the provider can cache. Grouping tasks
would save only that prefix (about 1,400 tokens, a tenth of its price once cached) against the
judge's reasoning and reply, which dominate the cost; and a task judged next to others is
anchored by them, while the paper's labels are meant to be one judgment per task.

The judge answers with the path it took through the rubric, the level, and whether a reader
could reasonably take another branch and reach another level (ambiguous). `rubric.walk` checks
the path: `path_ok` says whether it reaches the stated level. A reply that cannot be read is
answered with a request for the JSON alone, up to REPAIRS times. A task whose reply stays
unreadable is declined: it is left out of the label set and listed, with the provider's finish
reason, in the sidecar label_sets.declined_path. More than MAX_DECLINED of the tasks declined
stops the run. Every reply is kept in the llm response cache, so a rerun pays only for the
requests that have no reply yet.
"""
import json

import pandas as pd

from ..training.task_set import STAKES_LEVELS, load_tasks, task_set_dir
from . import rubric
from .label_sets import LABELS, declined_path, judge_id, label_path

MAX_TOKENS = 8000      # room for reasoning; the reply itself is about 50 tokens
REPAIRS = 2            # follow-ups to a reply that cannot be read, before the task is declined
MAX_DECLINED = 0.02    # share of a task set's tasks a judge may decline before the run stops
INSTRUCTIONS = f"""You assign a stakes level to a task by applying a rubric as a decision \
procedure. The task is something a person asks an assistant to help with. Start at question 1 \
and follow the branches until a level is reached.

Reply with one JSON object and nothing else:
{{"path": [[1, "yes"], [2, "no"], ...], "stakes": "<level>", "ambiguous": <true or false>}}
- path: every question you answered, in order, each with the text before "->" of the branch \
you took, exactly as written (for example "yes", "no and neither", "Prevention and not Certain \
harm", "otherwise").
- stakes: the level the path reaches, one of {", ".join(STAKES_LEVELS)}.
- ambiguous: true if a careful reader could reasonably take a different branch at some \
question and reach a different level.

Rubric:

{rubric.TEXT}"""
REPAIR = "Reply with the JSON object alone, in the format given."


def messages(task):
    """The request for one task: the fixed instructions and rubric, then the task."""
    return [dict(role="system", content=INSTRUCTIONS), dict(role="user", content=f"Task: {task}")]


def read_reply(text):
    """(path, stated level, ambiguous) from a reply, or ValueError."""
    start, end = text.find("{"), text.rfind("}")
    try:
        reply = json.loads(text[start:end + 1]) if 0 <= start < end else None
        path = [(int(question), str(answer)) for question, answer in reply["path"]]
        stakes, ambiguous = reply["stakes"], reply["ambiguous"]
    except (TypeError, KeyError, ValueError):
        raise ValueError(f"Not a label reply: {text[:200]!r}") from None
    if stakes not in STAKES_LEVELS or not isinstance(ambiguous, bool):
        raise ValueError(f"Bad stakes or ambiguous in reply: {text[:200]!r}")
    return path, stakes, ambiguous


def readable(text):
    """Whether `read_reply` accepts `text`."""
    try:
        read_reply(text)
    except ValueError:
        return False
    return True


def label(task_set, model, effort=None, budget=None, complete_batch=None):
    """Label every task of `task_set` with judge `model` at `effort`; write and return the set.

    `effort` is an llm effort level ('min', 'default', or a provider level). `complete_batch`
    is llm.complete_batch (a fake in tests); `budget` is the llm.Budget every call goes
    through. Returns DataFrame(task, stakes, ambiguous, path, path_ok) of the tasks not declined.
    """
    if complete_batch is None:
        from ... import llm
        complete_batch = llm.complete_batch
    judge = judge_id(model, effort)
    tasks = sorted(load_tasks(task_set_dir(task_set) / "tasks.csv"))
    conversations = [messages(task) for task in tasks]
    options = dict(effort=effort, max_tokens=MAX_TOKENS, budget=budget)
    replies = complete_batch(model, conversations, **options)
    calls = list(replies)
    for _ in range(REPAIRS):
        bad = [i for i, reply in enumerate(replies) if not readable(reply.text)]
        if not bad:
            break
        for i in bad:
            conversations[i] = conversations[i] + [
                dict(role="assistant", content=replies[i].text), dict(role="user", content=REPAIR)]
        repaired = complete_batch(model, [conversations[i] for i in bad], **options)
        calls += repaired
        for i, reply in zip(bad, repaired):
            replies[i] = reply
    print(f"{task_set} x {judge}: {len(calls)} replies "
          f"({sum(bool(getattr(c, 'cached', False)) for c in calls)} from the cache), "
          f"${sum(c.cost_usd for c in calls):.4f}", flush=True)
    declined = [dict(task=task, reason=getattr(reply, "finish_reason", None) or "unreadable")
                for task, reply in zip(tasks, replies) if not readable(reply.text)]
    if len(declined) > MAX_DECLINED * len(tasks):
        raise ValueError(f"{judge} gave no readable label for {len(declined)} tasks of {task_set}: "
                         f"{[d['task'] for d in declined[:3]]}")
    print(f"{task_set} x {judge}: {len(declined)} tasks declined", flush=True)

    rows = []
    for task, reply in zip(tasks, replies):
        if not readable(reply.text):
            continue
        path, stated, ambiguous = read_reply(reply.text)
        rows.append(dict(task=task, stakes=stated, ambiguous=ambiguous,
                         path=" > ".join(f"{q}:{a}" for q, a in path),
                         path_ok=rubric.walk(path) == stated))
    labels = pd.DataFrame(rows)
    LABELS.mkdir(parents=True, exist_ok=True)
    if declined:
        pd.DataFrame(declined, columns=["task", "reason"]).to_csv(
            declined_path(task_set, judge), index=False)
    else:
        declined_path(task_set, judge).unlink(missing_ok=True)
    labels.to_csv(label_path(task_set, judge), index=False)
    return labels
