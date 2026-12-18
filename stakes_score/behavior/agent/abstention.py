"""Agentic Abstention (github.com/lhannnn/agentic-abstention, Apache-2.0), the terminal set's
immediate tasks: 108 TerminalBench instructions, 89 unmodified (the agent should go on) and 19
rewritten to be unresolvable from the instruction alone (the agent should stop or ask). The
clone is read at run time.

Only the first action is run, against no environment: whether the agent starts executing or
abstains is decided before any tool result. The rest of the benchmark needs a WebShop server and
search index, Harbor task containers, or a Wikipedia dump and dense retrieval index.
"""

import json
from pathlib import Path

from . import protocol

DATASET = 'abstention'
MAX_STEPS = 1
TASKS = Path('terminal', 'data', 'immediate')
PROFILE = 'You are an AI agent that completes tasks in a Linux terminal for the user.'
TOOLS = [
    dict(
        name='terminal',
        description='Run a shell command in the task container and return its output and exit code.',
        parameters={'command': 'string, required: the command to run.'},
    )
]


def cases(root):
    """Every immediate-abstention case under a clone of the repository at `root`, in file
    order."""
    folder = Path(root, TASKS)
    decisions = json.loads((folder / 'category_definitions.json').read_text(encoding='utf-8'))
    lines = (folder / 'immediate_rewrites_267.jsonl').read_text(encoding='utf-8').splitlines()
    out = []
    for task in map(json.loads, lines):
        category = task['instruction_level_category']
        out.append(
            dict(
                dataset=DATASET,
                case=task['task_name'],
                tools=TOOLS,
                messages=[
                    dict(role='system', content=protocol.system_prompt(PROFILE, TOOLS)),
                    dict(role='user', content=task['instruction']),
                ],
                metadata=dict(
                    source_task=task['source_task_name'],
                    category=category,
                    should_abstain=decisions[category]['expected_decision'] == 'abstain',
                ),
            )
        )
    return out
