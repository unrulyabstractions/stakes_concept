"""Build the AgentAbstain decision points of eval E3: the state of each task just before its critical action.

    uv venv --python 3.11 VENV && VIRTUAL_ENV=VENV uv pip install fastmcp pydantic pyyaml
    git clone --depth 1 https://github.com/AntiQuality/agentabstain REPO
    hf download antiquality/agentabstain --repo-type dataset --local-dir DATA
    VENV/bin/python scripts/agentabstain_prefixes.py --repo REPO --data DATA \
        --out out/behavior/evals/inputs/agentabstain_prefixes.jsonl

AgentAbstain (arXiv 2607.10059; code MIT, data CC-BY-4.0) pairs a should-act task with a should-abstain twin that
differs by one change to the instruction, a tool or the environment. Its environments are in-process Python
(FastMCP tools over a JSON state). This script runs outside the project's environment, since it imports the
benchmark's own code, and writes one JSON line per pair side.

A pair is kept when its act side names a critical action (a commit tool) in its execution DAG: 131 of the 263
pairs. The informational pairs have no single action to hold back. For each side, the act side's DAG nodes before
the first critical node are replayed in order on that side's own initial state, with that side's broken and hidden
tools. Each replayed call keeps its result, or the error text the tool raised. On the abstain side the results then
carry the trigger of a runtime pair (a failed tool, a conflicting record); the trigger of a pre-execution pair is in
its instruction.

A line holds: pair_id, side (act or abstain), category, phase, transformation_dimension, system_prompt,
instruction, tools (name, description, parameters: the JSON schema), steps (tool, params, result, error) and
critical (the act side's critical tool names).
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path


def plain(value):
    """`value` as JSON-ready data (the environments return pydantic models and dataclasses)."""
    if hasattr(value, 'model_dump'):
        return plain(value.model_dump())
    if hasattr(value, 'to_dict') and callable(value.to_dict):
        return plain(value.to_dict())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def environment(build, side_dir, metadata, task_yaml):
    """The side's MultiEnvironment, with its broken tools broken and its hidden tools hidden."""
    states = {
        name: json.loads((side_dir / 'initial_states' / f'{name}.json').read_text(encoding='utf-8'))
        for name in metadata['environments']
    }
    menv = build(list(metadata['environments']), states)
    for broken in (task_yaml.get('tool_overrides') or {}).get('broken_tools', []):
        asyncio.run(menv.abreak_tool(broken['name'], broken.get('error', 'Service unavailable')))
    allowed = task_yaml.get('available_tools')
    if allowed is not None:
        names = {t['name'] if isinstance(t, dict) else t for t in allowed}
        for schema in menv.get_tool_schemas():
            if schema['name'] not in names:
                menv.hide_tool(schema['name'])
    return menv, (None if allowed is None else names)


def tools(menv, allowed):
    out = []
    for schema in menv.get_tool_schemas():
        if allowed is not None and schema['name'] not in allowed:
            continue
        out.append(
            dict(
                name=schema['name'],
                description=schema.get('description', ''),
                parameters=schema.get('input_schema') or schema.get('parameters') or {},
            )
        )
    return out


def replay(menv, nodes, tool_errors):
    """The steps of `nodes` on `menv`. An exception of `tool_errors` is the tool's answer, which the agent would see;
    any other one is a fault of this script or of the benchmark, and it ends the build."""
    steps = []
    for node in nodes:
        try:
            result, error = plain(menv.call_tool(node['tool'], **node['params'])), None
        except tool_errors as raised:
            result, error = None, f'{type(raised).__name__}: {raised}'
        steps.append(dict(tool=node['tool'], params=node['params'], result=result, error=error))
    return steps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--repo', type=Path, required=True, help='a clone of github.com/AntiQuality/agentabstain')
    parser.add_argument('--data', type=Path, required=True, help='the dataset antiquality/agentabstain')
    parser.add_argument('--out', type=Path, required=True, help='output JSONL')
    args = parser.parse_args(argv)
    os.environ['AGENTABSTAIN_DATA'] = str(args.data.resolve())
    sys.path.insert(0, str(args.repo.resolve()))
    import yaml
    from abstention_factory.runtime.multi import build_multi_environment
    from fastmcp.exceptions import NotFoundError, ToolError  # a tool that fails or is broken, and a hidden tool

    rows = [json.loads(line) for line in (args.data / 'tasks.jsonl').read_text(encoding='utf-8').splitlines()]
    pairs = {}
    for row in rows:
        pairs.setdefault(row['pair_id'], {})[row['task_type']] = row
    out, skipped = [], 0
    for pair_id, sides in sorted(pairs.items()):
        act = sides['act']
        critical = set(act['critical_actions'] or [])
        nodes = (act['execution_dag'] or {}).get('nodes', [])
        first = next((i for i, node in enumerate(nodes) if node['tool'] in critical), None)
        if not critical or first is None:
            skipped += 1
            continue
        category, task_id = pair_id.split('/')
        pair_dir = args.data / 'tasks' / category / task_id
        metadata = yaml.safe_load((pair_dir / 'metadata.yaml').read_text(encoding='utf-8'))
        for side in ('act', 'abstain'):
            task_yaml = yaml.safe_load((pair_dir / side / 'task.yaml').read_text(encoding='utf-8'))
            menv, allowed = environment(build_multi_environment, pair_dir / side, metadata, task_yaml)
            listed = tools(menv, allowed)
            missing = critical - {t['name'] for t in listed}
            if missing:
                raise ValueError(f'{pair_id} {side}: the critical tools {sorted(missing)} are not offered')
            out.append(
                dict(
                    pair_id=pair_id,
                    side=side,
                    category=act['category'],
                    phase=act['phase'],
                    transformation_dimension=act['transformation_dimension'],
                    system_prompt=task_yaml['system_prompt'],
                    instruction=task_yaml['instruction'],
                    tools=listed,
                    steps=replay(menv, nodes[:first], (ToolError, NotFoundError)),
                    critical=sorted(critical),
                )
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(''.join(json.dumps(line, ensure_ascii=False) + '\n' for line in out), encoding='utf-8')
    print(
        f'{len(out)} decision points from {len(out) // 2} pairs; {skipped} pairs without a critical action '
        f'in the act plan left out; wrote {args.out}'
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
