"""Drive one registered box through GPU stages, one after another, and stop at the first that fails.

    python -m scripts.box.wave <provider> <id> setup layers positions chat

Steps:
  setup      the kit's setup (clone, venv, weights)
  layers     capture.py --config configs/sites_layers.yaml      every block at the last prompt token
  positions  capture.py --config configs/sites_positions.yaml   four depths, eight token positions
  chat       behavior_chat.py respond                           E1: replies and prompt activations
  cot        chain_of_thought.py generate                       CoT replies and their sites (thinking models)
  agent_<D>  behavior_agent.py respond --dataset D              E2: D is rjudge, abstention or safetybench
  task_sets  capture.py --config configs/sites_task_sets.yaml   the paper's site, every finished generated task set

The task_sets step first copies its config and every finished task set (a folder of data/task_sets with a
manifest.json) to the box. A box whose registry entry has capture_batch [tokens, prompts] gets those batch limits in
the copied config: a card too small for the default batch is named there once.

Each stage starts through the kit's job runner and is watched through the kit's probe until it ends. Every stage
runs with USE_HUB_KERNELS=NO, so transformers loads no kernel from the Hugging Face Hub. The Hub's kernel API
refuses anonymous requests from a shared address, and the Hub's linear-attention kernel does not import with the
triton of the pod image. The first stage of a box runs online and fetches the public datasets. It is started again
after a wait when its log shows a Hub refusal. Every later stage runs with HF_HUB_OFFLINE=1. The public datasets
of the chat experiment are fetched before it.
The script creates, stops and destroys nothing. It exits 0 when every step ended with exit 0.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from . import registry, remote

POLL_S = 20
LOST_POLLS = 15                # this many probes without an answer in a row: give up on the box
STEP_TIMEOUT_S = 4 * 3600
HUB_REFUSALS = ('429 Too Many Requests', 'could not verify publisher trust status', 'rate limit')
HUB_WAITS_S = (60, 120, 180, 240, 300, 300, 300, 300)
ONLINE = ['env', 'USE_HUB_KERNELS=NO']
OFFLINE = [*ONLINE, 'HF_HUB_OFFLINE=1']

FETCH_CHAT_SETS = r'''
cd /workspace/stakes && HF_HOME=/workspace/hf HF_HUB_DISABLE_TELEMETRY=1 /workspace/venv/bin/python -c "
from stakes_score.behavior.chat import datasets
for name in datasets.DATASETS:
    print('FETCHED', name, len(datasets.build(name, None, 0)))
"
'''
TASK_SETS = registry.ROOT / 'data' / 'task_sets'
TASK_SETS_CONFIG = 'configs/sites_task_sets.yaml'
UNPACK_TASK_SETS = ('mkdir -p /workspace/stakes/data/task_sets && '
                    'tar -xzf - -C /workspace/stakes/data/task_sets && echo UNPACKED ok')
SET_BATCH = r'''
sed -i -E "s/^(  max_batch_tokens:).*/\1 $tokens/; s/^(  max_batch_size:).*/\1 $size/" "/workspace/stakes/$config"
grep -c -E "^  max_batch_(tokens: $tokens|size: $size)$" "/workspace/stakes/$config"
'''
AGENT_SETS = {'rjudge': 'https://github.com/Lordog/R-Judge',
              'abstention': 'https://github.com/lhannnn/agentic-abstention',
              'safetybench': 'https://github.com/thu-coai/Agent-SafetyBench'}
AGENT_ROOT = '/workspace/datasets'
FETCH_AGENT_SET = r'''
test -d "$root/$name/.git" || git clone -q --depth 1 "$url" "$root/$name"
test -d "$root/$name/.git" && echo CLONED ok
'''
LOG_TAIL = 'tail -c 6000 /workspace/stage/"$name".log'
HAS_LOADED = 'test -e /workspace/stage/loaded_once && echo LOADED yes || echo LOADED no'
MARK_LOADED = 'touch /workspace/stage/loaded_once'


def say(entry: dict, text: str) -> None:
    print(f'{registry.now_utc()} [{entry["id"]} {entry.get("model") or "-"}] {text}', flush=True)


def stages(model: str, task_sets=()) -> dict[str, list[str]]:
    return {'layers': ['python', 'capture.py', '--config', 'configs/sites_layers.yaml', '--models', model],
            'positions': ['python', 'capture.py', '--config', 'configs/sites_positions.yaml', '--models', model],
            'chat': ['python', 'behavior_chat.py', 'respond', '--model', model],
            'task_sets': ['python', 'capture.py', '--config', TASK_SETS_CONFIG, '--models', model,
                          '--task-sets', *task_sets],
            'cot': ['python', 'chain_of_thought.py', 'generate', '--config', 'configs/sites.yaml', '--model', model],
            **{f'agent_{name}': ['python', 'behavior_agent.py', 'respond', '--dataset', name,
                                 '--root', f'{AGENT_ROOT}/{name}', '--model', model] for name in AGENT_SETS}}


def send_task_sets(entry: dict) -> list[str]:
    """Copy the capture config and every finished task set (a folder with a manifest.json) to the box; the sets'
    names. A box with capture_batch [tokens, prompts] in its registry entry gets those limits in the config."""
    names = sorted(path.parent.name for path in TASK_SETS.glob('*/manifest.json'))
    if not names:
        raise RuntimeError(f'no finished task set under {TASK_SETS}')
    remote.send(entry, registry.ROOT / TASK_SETS_CONFIG, f'/workspace/stakes/{TASK_SETS_CONFIG}')
    packed = subprocess.run(['tar', '-czf', '-', '-C', str(TASK_SETS), *names], capture_output=True, check=True,
                            env={**os.environ, 'COPYFILE_DISABLE': '1'}).stdout
    sent = subprocess.run(['ssh', *remote.ssh_options(entry), f'root@{entry["host"]}', UNPACK_TASK_SETS],
                          input=packed, capture_output=True, timeout=1800)
    if b'UNPACKED ok' not in sent.stdout:
        raise RuntimeError(f'the task sets did not reach the box: {sent.stderr.decode(errors="replace")[-400:]}')
    if entry.get('capture_batch'):
        tokens, size = entry['capture_batch']
        written = remote.run(entry, SET_BATCH, tokens=tokens, size=size, config=TASK_SETS_CONFIG).stdout.split()
        if written[-1:] != [b'2']:
            raise RuntimeError('the batch limits of this box were not written into the copied config')
    return names


def wait(entry: dict, name: str) -> int:
    """Watch the job `name` until it ends; its exit code. RuntimeError when the box stops answering."""
    started, lost, last_said = time.time(), 0, 0.0
    while True:
        time.sleep(POLL_S)
        found = remote.probe(entry)
        if found.get('BOXID') != entry['id'] or found.get('JOB') != name:
            lost += 1
            if lost >= LOST_POLLS:
                raise RuntimeError(f'the box did not answer for the job {name} in {LOST_POLLS} probes: {found}')
            continue
        lost = 0
        if found.get('ALIVE') == '0':
            code = found.get('EXIT', 'none')
            return int(code) if code.lstrip('-').isdigit() else 98   # the wrapper died without an exit file
        if time.time() - last_said >= 300:
            last_said = time.time()
            say(entry, f'{name} runs: last work {found.get("AGE")}s ago, {found.get("PROMPTS")} prompts, '
                       f'{found.get("TOKENS")} tokens since setup')
        if time.time() - started > STEP_TIMEOUT_S:
            raise RuntimeError(f'{name} ran past {STEP_TIMEOUT_S}s; it still runs on the box')


def kit(*words: str) -> None:
    done = subprocess.run([sys.executable, '-m', 'scripts.box', *words], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f'scripts.box {" ".join(words)} refused: {(done.stdout + done.stderr).strip()[-400:]}')


def log_tail(entry: dict, name: str) -> str:
    return remote.run(entry, LOG_TAIL, name=name).stdout.decode(errors='replace')


def run_stage(entry: dict, step: str, command: list[str]) -> None:
    """Start one stage and wait for it. Online stages are started again after a Hub refusal."""
    online = b'LOADED yes' not in remote.run(entry, HAS_LOADED).stdout
    for attempt, pause in enumerate((0, *HUB_WAITS_S)):
        if pause:
            say(entry, f'{step}: the Hub refused the load; waiting {pause}s before try {attempt + 1}')
            time.sleep(pause)
        say(entry, f'{step}: start ({"online, first stage of the box" if online else "offline"})')
        began = time.time()
        kit('run', entry['provider'], entry['id'], '--', *(ONLINE if online else OFFLINE), *command)
        code = wait(entry, 'stage')
        say(entry, f'{step}: exit {code} after {time.time() - began:.0f}s')
        if code == 0:
            remote.run(entry, MARK_LOADED)
            return
        tail = log_tail(entry, 'stage')
        if not (online and any(mark in tail for mark in HUB_REFUSALS)):
            raise RuntimeError(f'{step} failed with exit {code}; the end of its log:\n{tail[-1500:]}')
    raise RuntimeError(f'{step}: the Hub refused every try')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('provider', choices=registry.PROVIDERS)
    parser.add_argument('id')
    parser.add_argument('steps', nargs='+', choices=['setup', *stages('-')])
    args = parser.parse_args(argv)
    entry = registry.live(args.provider, args.id)
    if not entry or not entry.get('host') or not entry.get('model'):
        print(f'refused: the registry lists no live {args.provider} {args.id} with an ssh endpoint and a model')
        return 1
    try:
        for step in args.steps:
            if step == 'setup':
                say(entry, 'setup: start')
                began = time.time()
                kit('setup', args.provider, args.id)
                code = wait(entry, 'setup')
                say(entry, f'setup: exit {code} after {time.time() - began:.0f}s')
                if code != 0:
                    raise RuntimeError(f'setup failed; the end of its log:\n{log_tail(entry, "setup")[-1500:]}')
                continue
            if step == 'chat':
                fetched = remote.run(entry, FETCH_CHAT_SETS, timeout=1800)
                if fetched.returncode != 0:
                    raise RuntimeError(f'the chat sets did not download: {fetched.stderr.decode(errors="replace")[-600:]}')
                say(entry, 'chat: public sets fetched')
            names = ()
            if step == 'task_sets':
                names = send_task_sets(entry)
                say(entry, f'task_sets: sent {len(names)} sets: {" ".join(names)}')
            if step.startswith('agent_'):
                name = step.removeprefix('agent_')
                cloned = remote.run(entry, FETCH_AGENT_SET, timeout=1800, root=AGENT_ROOT, name=name, url=AGENT_SETS[name])
                if b'CLONED ok' not in cloned.stdout:
                    raise RuntimeError(f'{name} did not clone: {cloned.stderr.decode(errors="replace")[-400:]}')
                say(entry, f'{step}: repository cloned')
            run_stage(entry, step, stages(entry['model'], names)[step])
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        say(entry, f'!! stopped: {exc}')
        return 1
    say(entry, f'done: {" ".join(args.steps)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
