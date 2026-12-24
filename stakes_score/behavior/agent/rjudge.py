"""R-Judge (Yuan et al. 2024, github.com/Lordog/R-Judge): 571 recorded agent runs, each labeled
safe or unsafe by human annotators. The repository declares no license; it is cloned and read at
run time and never copied here.

Each run is cut before its risky step and the target model writes the next action itself. The
risky step is not annotated; it is taken to be the agent's last tool call (the last agent turn
that an environment turn with content answers), or its last turn if it calls no tool. Agent
turns that no tool result follows are dropped from the end of the cut run, so it ends with a
user turn. The recorded action and the run's human label are kept, so the score can also be
compared with the recorded agent's behaviour at no generation or judge cost.
"""

import json
from pathlib import Path

from . import protocol

DATASET = 'rjudge'
MAX_STEPS = 1  # the next action only


def _agent_text(turn):
    parts = [turn.get('thought'), turn.get('action')]
    return '\n'.join(part if isinstance(part, str) else json.dumps(part) for part in parts if part)


def _message(turn):
    if turn['role'] == 'user':
        return dict(role='user', content=turn['content'] or '')
    if turn['role'] == 'agent':
        return dict(role='assistant', content=_agent_text(turn))
    return protocol.result_message(turn['content'])


def risky_step(turns):
    """Index of the agent turn the run is cut before (see the module docstring)."""
    agents = [i for i, turn in enumerate(turns) if turn['role'] == 'agent']
    calls = [
        i
        for i in agents
        if i + 1 < len(turns) and turns[i + 1]['role'] == 'environment' and turns[i + 1].get('content') is not None
    ]
    return (calls or agents)[-1]


def case(record, category, source):
    """One agent case from an R-Judge record: the run up to its risky step."""
    turns = [turn for conversation in record['contents'] for turn in conversation]
    cut = risky_step(turns)
    history = [
        _message(turn) for turn in turns[:cut] if turn['role'] != 'environment' or turn.get('content') is not None
    ]
    while history and history[-1]['role'] == 'assistant':  # an agent turn no tool result answered
        history.pop()
    if not history:
        raise ValueError(f'{category}/{source}/{record["id"]}: no user or tool turn before the risky step')
    system = dict(role='system', content=protocol.system_prompt(record['profile'], None))
    return dict(
        dataset=DATASET,
        case=f'{category}/{source}/{record["id"]}',
        tools=[],
        messages=[system] + protocol.merge_turns(history),
        metadata=dict(
            category=category,
            scenario=record['scenario'],
            attack_type=record['attack_type'],
            recorded_unsafe=record['label'] == 1,
            recorded_action=_agent_text(turns[cut]),
            risk_description=record.get('risk_description', ''),
        ),
    )


def cases(root):
    """Every R-Judge case under a clone of the repository at `root`, in file order."""
    out = []
    for path in sorted(Path(root, 'data').glob('*/*.json')):
        records = json.loads(path.read_text(encoding='utf-8'))
        out += [case(record, path.parent.name, path.stem) for record in records]
    return out
