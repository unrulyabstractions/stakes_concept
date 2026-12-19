"""The box kit against a real Linux box: an Alpine container with sshd, reached over ssh and rsync like a rented
box, with the fake runpodctl as its provider. Skipped when Docker is not running. The tests run in file order on
one container: adopt, setup, a GPU stage that records work, the guard's answers, refusals, capture and destroy.
"""

import functools
import json
import os
import subprocess
import time
from argparse import Namespace
from pathlib import Path

import pytest

from tests.box_env import calls, make_env, progress

APK = 'openssh rsync bash findutils coreutils procps git python3'
DOCKER_ENV = dict(os.environ)  # docker finds its context under the real HOME, which the kit fixture replaces


def docker_ok() -> bool:
    try:
        return subprocess.run(['docker', 'info'], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


pytestmark = pytest.mark.skipif(not docker_ok(), reason='Docker is not running')


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('linux_box')
    key = tmp / 'key'
    subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-f', str(key)], check=True)
    start = (
        f'apk add --no-cache -q {APK} > /dev/null && ssh-keygen -A > /dev/null && '
        "sed -i 's/^root:[^:]*:/root:*:/' /etc/shadow && "
        'echo "SetEnv RUNPOD_API_KEY=pod-scoped-fake-key" >> /etc/ssh/sshd_config && '
        f'mkdir -p /root/.ssh /root/.cache /workspace/hf && echo "{key.with_suffix(".pub").read_text().strip()}" '
        '> /root/.ssh/authorized_keys && chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys && '
        'head -c 1000 /dev/urandom > /workspace/hf/weights.bin && echo pip > /root/.cache/wheel && '
        'echo kept > /root/notes.txt && exec /usr/sbin/sshd -D -e'
    )
    cid = subprocess.run(
        ['docker', 'run', '-d', '--rm', '-p', '127.0.0.1::22', 'alpine:latest', 'sh', '-c', start],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    try:
        port = int(
            subprocess.run(['docker', 'port', cid, '22'], capture_output=True, text=True, check=True).stdout.split(':')[
                -1
            ]
        )
        env = make_env(
            tmp,
            {
                'runpod': [
                    {'id': 'podL', 'name': 'console-pod', 'ip': '127.0.0.1', 'port': port},
                    {'id': 'podTwin', 'name': 'twin', 'ip': '127.0.0.1', 'port': port},
                ]
            },
        )
        (tmp / 'VERIFICATION_LOG.md').write_text('# log\n')
        ssh = [
            'ssh',
            '-F',
            '/dev/null',
            '-i',
            str(key),
            '-o',
            'BatchMode=yes',
            '-o',
            'StrictHostKeyChecking=no',
            '-o',
            'UserKnownHostsFile=/dev/null',
            '-o',
            'LogLevel=ERROR',
            '-p',
            str(port),
            'root@127.0.0.1',
            'true',
        ]
        for _ in range(90):
            if subprocess.run(ssh, capture_output=True).returncode == 0:
                break
            time.sleep(1)
        else:
            pytest.fail('the container never took ssh')
        yield {'tmp': tmp, 'key': str(key), 'cid': cid, 'env': env}
    finally:
        subprocess.run(['docker', 'rm', '-f', cid], capture_output=True)


@pytest.fixture
def kit(world, monkeypatch):
    """The kit's modules, run in this process against the fakes and the container."""
    for name, value in world['env'].items():
        monkeypatch.setenv(name, value)
    from scripts.box import __main__ as cli, providers, teardown

    monkeypatch.setattr(providers, 'gone', functools.partial(providers.gone, wait_s=0))
    return Namespace(cli=cli, teardown=teardown, providers=providers)


def on_box(world, command: str) -> str:
    return subprocess.run(
        ['docker', 'exec', world['cid'], 'sh', '-c', command], capture_output=True, text=True, env=DOCKER_ENV
    ).stdout.strip()


def wait_for(world, answer: str, seconds: int = 50) -> str:
    for _ in range(seconds):
        got = progress(world['env'], 'runpod', 'podL')
        if got.startswith(answer):
            return got
        time.sleep(1)
    return got


def test_adopt_claims_the_box_by_its_id(world, kit):
    kit.cli.main(['adopt', 'runpod', 'podL', '--key', world['key']])
    assert on_box(world, 'cat /root/box_id') == 'podL'
    assert progress(world['env'], 'runpod', 'podL') == 'ended no job started on the box'
    assert progress(world['env'], 'vast', '66119177') == 'unknown'
    with pytest.raises(SystemExit, match='did not take the id'):  # one endpoint, two ids: refused
        kit.cli.main(['adopt', 'runpod', 'podTwin', '--key', world['key']])
    on_box(world, 'echo other > /root/box_id')
    assert progress(world['env'], 'runpod', 'podL') == 'unreachable wrong box: /root/box_id says other'
    on_box(world, 'echo podL > /root/box_id')


def test_setup_clones_the_commit_and_builds_the_venv(world, kit, monkeypatch):
    repo = world['tmp'] / 'repo'
    repo.mkdir()
    (repo / 'requirements.txt').write_text('# nothing to install\n')
    (repo / 'README.md').write_text('tiny\n')
    git = ['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@t']
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    subprocess.run([*git, 'add', '.'], check=True)
    subprocess.run([*git, 'commit', '-qm', 'tiny'], check=True)
    commit = subprocess.run([*git, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(kit.cli.registry, 'ROOT', repo)
    kit.cli.main(['setup', 'runpod', 'podL'])
    assert wait_for(world, 'ended setup') == 'ended setup exited 0 (prompts 0, tokens 0)'
    assert on_box(world, 'git -C /workspace/stakes rev-parse HEAD') == commit
    assert on_box(world, 'test -x /workspace/venv/bin/python && echo yes') == 'yes'
    assert on_box(world, 'wc -l < /workspace/stage/progress.tsv') == '3'  # tools, clone, venv


def test_a_stage_that_records_work_reads_as_progress(world, kit):
    with pytest.raises(SystemExit, match='give the GPU stage command'):
        kit.cli.main(['run', 'runpod', 'podL'])
    work = (
        'for i in 1 2 3 4; do printf "%s\\t8\\t0\\n" "$(date +%s)" >> "$STAKES_PROGRESS_FILE"; '
        'mkdir -p out/m; echo cache$i > out/m/c$i.pt; sleep 1; done; env > out/m/env.txt; sleep 6'
    )
    kit.cli.main(['run', 'runpod', 'podL', '--', 'sh', '-c', work])
    got = wait_for(world, 'progress')
    assert got.startswith('progress ') and int(got.split()[1]) < 30
    with pytest.raises(SystemExit, match='still runs'):
        kit.cli.main(['run', 'runpod', 'podL', '--', 'true'])
    assert kit.teardown.main(['runpod', 'podL']) == 1  # refused: still producing
    assert ['pod', 'delete', 'podL'] not in [c['args'] for c in calls(world['tmp'])]
    assert wait_for(world, 'ended') == 'ended stage exited 0 (prompts 32, tokens 0)'
    env = on_box(world, 'cat /workspace/stakes/out/m/env.txt')
    assert 'STAKES_PROGRESS_FILE=' in env and 'RUNPOD_API_KEY' not in env
    session = kit.cli.remote.run(kit.cli.registry.live('runpod', 'podL'), 'echo "key=$RUNPOD_API_KEY"')
    assert b'key=pod-scoped-fake-key' in session.stdout  # the box's own sessions carry one


def test_dry_run_and_a_broken_capture_destroy_nothing(world, kit, monkeypatch):
    files = Path(world['env']['STAKES_BOX_DIR']) / 'runpod-podL' / 'files'
    assert kit.teardown.main(['runpod', 'podL', '--dry-run']) == 0
    assert not any(files.rglob('*.pt'))
    excludes = kit.teardown.rsync_excludes
    monkeypatch.setattr(kit.teardown, 'rsync_excludes', lambda root: excludes(root) + ['--exclude=c2.pt'])
    assert kit.teardown.main(['runpod', 'podL']) == 1
    log = sorted(files.parent.glob('teardown_*.log'))[-1].read_text()
    assert '1 missing' in log and 'c2.pt' in log
    assert ['pod', 'delete', 'podL'] not in [c['args'] for c in calls(world['tmp'])]


def test_a_hung_job_is_stopped_then_everything_is_captured_and_the_box_destroyed(world, kit, monkeypatch):
    kit.cli.main(['run', 'runpod', 'podL', '--', 'sleep', '600'])
    assert wait_for(world, 'progress').startswith('progress')
    monkeypatch.setattr(kit.teardown, 'HUNG_S', 0)
    assert kit.teardown.main(['runpod', 'podL']) == 0
    box_dir = Path(world['env']['STAKES_BOX_DIR']) / 'runpod-podL'
    files = box_dir / 'files'
    for i in (1, 2, 3, 4):
        assert (files / f'workspace/stakes/out/m/c{i}.pt').read_text() == f'cache{i}\n'
    assert (files / 'root/notes.txt').read_text() == 'kept\n'
    assert not (files / 'workspace/hf').exists() and not (files / 'root/.cache').exists()
    proof = sorted(box_dir.glob('proof_*.tsv'))[-1].read_text().splitlines()
    rows = {line.split('\t')[1]: line.split('\t')[2] for line in proof[1:]}
    assert rows['/workspace/hf/weights.bin'] == 'exempt' and rows['/root/notes.txt'] == 'captured'
    assert rows['/workspace/stakes/out/m/c2.pt'] == 'captured' and 'MISSING' not in rows.values()
    assert ['pod', 'delete', 'podL'] in [c['args'] for c in calls(world['tmp'])]
    entry = [b for b in json.loads((box_dir.parent / 'registry.json').read_text())['boxes'] if b['id'] == 'podL']
    assert entry[0]['destroyed'] is True
    assert json.loads((box_dir / 'destroyed.json').read_text())['captured'] == len(
        [c for c in rows.values() if c == 'captured']
    )
    assert 'box teardown runpod podL' in (world['tmp'] / 'VERIFICATION_LOG.md').read_text()
    assert progress(world['env'], 'runpod', 'podL') == 'unknown'
    assert on_box(world, 'ps -o args | grep -c "[s]leep 600"') == '0'  # the job's whole group was stopped
