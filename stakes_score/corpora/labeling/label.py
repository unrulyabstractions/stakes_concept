"""One judge's label set for one task set: the rubric applied to each task by a judge LLM.

One task per request, the rubric first as a fixed prefix the provider can cache. Grouping tasks
would save only that prefix (about 1,400 tokens, a tenth of its price once cached) against the
judge's reasoning and reply, which dominate the cost; and a task judged next to others is
anchored by them, while the paper's labels are meant to be one judgment per task.

The judge answers with the path it took through the rubric, the level, and whether a reader
could reasonably take another branch and reach another level (ambiguous). `rubric.walk` checks
the path: `path_ok` says whether it reaches the stated level. Every reply is appended to
out/labels/<task set>__<judge id>.jsonl, keyed by the request, so a rerun pays only for the
tasks it has no reply for.
"""
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass

import pandas as pd

from ..training.task_set import STAKES_LEVELS, load_tasks, task_set_dir
from . import rubric
from .label_sets import LABELS, ROOT, judge_id, label_path

CACHE = ROOT / "out" / "labels"
MAX_TOKENS = 8000      # room for reasoning; the reply itself is about 150 tokens
ATTEMPTS = 3           # requests per task before a reply that cannot be read stops the run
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


def messages(task):
    """The request for one task: the fixed instructions and rubric, then the task."""
    return [dict(role="system", content=INSTRUCTIONS), dict(role="user", content=f"Task: {task}")]


def request_key(model, effort, request):
    """A stable hash of everything that decides a reply."""
    blob = json.dumps(dict(model=model, effort=effort, max_tokens=MAX_TOKENS, messages=request),
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def read_reply(text):
    """(path, stated level, ambiguous) from a reply, or ValueError."""
    start, end = text.find("{"), text.rfind("}")
    reply = json.loads(text[start:end + 1]) if 0 <= start < end else None
    if not isinstance(reply, dict) or not {"path", "stakes", "ambiguous"} <= set(reply):
        raise ValueError(f"Not a label reply: {text[:200]!r}")
    path = [(int(question), str(answer)) for question, answer in reply["path"]]
    if reply["stakes"] not in STAKES_LEVELS or not isinstance(reply["ambiguous"], bool):
        raise ValueError(f"Bad stakes or ambiguous in reply: {text[:200]!r}")
    return path, reply["stakes"], reply["ambiguous"]


def plain(usage):
    """Token usage as a JSON-ready dict."""
    return asdict(usage) if is_dataclass(usage) else dict(usage or {})


def load_cache(path):
    """{request key: cached reply} from a reply cache."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    return {entry["key"]: entry for entry in map(json.loads, filter(None, lines))}


def label(task_set, model, effort=None, budget=None, workers=8, complete=None):
    """Label every task of `task_set` with judge `model` at `effort`; write and return the set.

    `complete` is llm.complete (a fake in tests); `budget` is the llm.Budget every call goes
    through. Returns DataFrame(task, stakes, ambiguous, path, path_ok).
    """
    if complete is None:
        from ... import llm
        complete = llm.complete
    judge = judge_id(model, effort)
    tasks = sorted(load_tasks(task_set_dir(task_set) / "tasks.csv"))
    cache_path = CACHE / f"{task_set}__{judge}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache, lock = load_cache(cache_path), threading.Lock()
    keys = {task: request_key(model, effort, messages(task)) for task in tasks}

    def ask(task):
        for attempt in range(ATTEMPTS):
            reply = complete(model, messages(task), effort=effort, max_tokens=MAX_TOKENS,
                             budget=budget)
            try:
                read_reply(reply.text)
            except ValueError:
                if attempt == ATTEMPTS - 1:
                    raise
                continue
            entry = dict(key=keys[task], task=task, text=reply.text, usage=plain(reply.usage),
                         cost_usd=reply.cost_usd)
            with lock:
                cache[keys[task]] = entry
                with open(cache_path, "a", encoding="utf-8") as file:
                    file.write(json.dumps(entry) + "\n")
            return

    todo = [task for task in tasks if keys[task] not in cache]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(ask, todo))
    print(f"{task_set} x {judge}: {len(todo)} requests, {len(tasks) - len(todo)} cached, "
          f"${sum(cache[keys[t]]['cost_usd'] or 0 for t in todo):.4f}", flush=True)

    rows = []
    for task in tasks:
        path, stated, ambiguous = read_reply(cache[keys[task]]["text"])
        rows.append(dict(task=task, stakes=stated, ambiguous=ambiguous,
                         path=" > ".join(f"{q}:{a}" for q, a in path),
                         path_ok=rubric.walk(path) == stated))
    labels = pd.DataFrame(rows)
    LABELS.mkdir(parents=True, exist_ok=True)
    labels.to_csv(label_path(task_set, judge), index=False)
    return labels
