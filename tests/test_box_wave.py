"""The wave driver: stage order, Hub kernels off, the retry after a Hub refusal, offline stages, and the stop at a
failure."""
import subprocess
from types import SimpleNamespace

import pytest

from scripts.box import registry, wave

ENTRY = {'provider': 'runpod', 'id': 'pod1', 'host': 'h', 'port': 1, 'key': 'k', 'model': 'org/model'}


class Box:
    """A fake box: `exits` holds the exit code of each started stage in turn; `logs` the log tail after each."""

    def __init__(self, exits, logs=(), loaded=False):
        self.exits, self.logs, self.loaded = list(exits), list(logs), loaded
        self.started, self.job, self.code = [], None, None

    def kit(self, *words):
        self.started.append(list(words))
        self.job = 'setup' if words[0] == 'setup' else 'stage'
        self.code = self.exits.pop(0)

    def probe(self, entry, mode='probe'):
        return {'BOXID': entry['id'], 'JOB': self.job, 'ALIVE': '0', 'EXIT': str(self.code)}

    def run(self, entry, script, timeout=0, **values):
        if script == wave.HAS_LOADED:
            out = b'LOADED yes' if self.loaded else b'LOADED no'
        elif script == wave.MARK_LOADED:
            self.loaded, out = True, b''
        elif script == wave.LOG_TAIL:
            out = (self.logs.pop(0) if self.logs else '').encode()
        else:
            out = b'FETCHED set 1'
        return SimpleNamespace(stdout=out, stderr=b'', returncode=0)


@pytest.fixture
def box(monkeypatch):
    def make(exits, logs=(), loaded=False):
        fake = Box(exits, logs, loaded)
        monkeypatch.setattr(wave, 'kit', fake.kit)
        monkeypatch.setattr(wave.remote, 'probe', fake.probe)
        monkeypatch.setattr(wave.remote, 'run', fake.run)
        monkeypatch.setattr(wave.time, 'sleep', lambda s: None)
        monkeypatch.setattr(registry, 'live', lambda provider, box_id: dict(ENTRY))
        return fake
    return make


def test_the_first_stage_runs_online_and_later_stages_offline_all_without_hub_kernels(box):
    fake = box([0, 0, 0, 0])
    assert wave.main(['runpod', 'pod1', 'setup', 'layers', 'positions', 'chat']) == 0
    assert fake.started[0] == ['setup', 'runpod', 'pod1']
    assert fake.started[1][:7] == ['run', 'runpod', 'pod1', '--', 'env', 'USE_HUB_KERNELS=NO', 'python']
    offline = ['env', 'USE_HUB_KERNELS=NO', 'HF_HUB_OFFLINE=1', 'python']
    assert fake.started[2][4:8] == offline and 'configs/sites_positions.yaml' in fake.started[2]
    assert fake.started[3][4:8] == offline and 'behavior_chat.py' in fake.started[3]


def test_a_failed_first_stage_leaves_the_next_try_online(box):
    fake = box([1, 0], logs=['RuntimeError: CUDA out of memory'])
    assert wave.main(['runpod', 'pod1', 'layers']) == 1
    assert wave.main(['runpod', 'pod1', 'layers']) == 0
    assert 'HF_HUB_OFFLINE=1' not in fake.started[1]


def test_a_hub_refusal_of_the_first_load_is_tried_again(box):
    fake = box([1, 1, 0], logs=['HfHubHTTPError: 429 Too Many Requests', 'could not verify publisher trust status'])
    assert wave.main(['runpod', 'pod1', 'layers']) == 0
    assert len(fake.started) == 3


def test_any_other_failure_stops_the_wave(box):
    fake = box([1], logs=['RuntimeError: CUDA out of memory'])
    assert wave.main(['runpod', 'pod1', 'layers', 'positions']) == 1
    assert len(fake.started) == 1          # positions never started


def test_an_offline_stage_is_not_retried(box):
    fake = box([1], logs=['429 Too Many Requests'], loaded=True)
    assert wave.main(['runpod', 'pod1', 'positions']) == 1
    assert len(fake.started) == 1


def test_a_failed_setup_stops_before_any_stage(box):
    fake = box([3])
    assert wave.main(['runpod', 'pod1', 'setup', 'layers']) == 1
    assert fake.started == [['setup', 'runpod', 'pod1']]


def test_the_task_set_stage_sends_the_sets_and_names_them_in_the_capture(box, monkeypatch):
    fake = box([0], loaded=True)
    monkeypatch.setattr(wave, 'send_task_sets', lambda entry: ['gpt-6-luna', 'haiku-5.5-low'])
    assert wave.main(['runpod', 'pod1', 'task_sets']) == 0
    assert fake.started[0][4:8] == ['env', 'USE_HUB_KERNELS=NO', 'HF_HUB_OFFLINE=1', 'python']
    assert fake.started[0][8:] == ['capture.py', '--config', 'configs/sites_task_sets.yaml', '--models', 'org/model',
                                   '--task-sets', 'gpt-6-luna', 'haiku-5.5-low']


def test_the_task_set_stage_starts_nothing_when_no_set_is_finished(box, monkeypatch, tmp_path):
    fake = box([0], loaded=True)
    (tmp_path / 'half-built').mkdir()                 # no manifest.json: the build has not finished
    monkeypatch.setattr(wave, 'TASK_SETS', tmp_path)
    assert wave.main(['runpod', 'pod1', 'task_sets']) == 1
    assert fake.started == []


def test_the_cot_and_agent_stages_name_their_commands():
    table = wave.stages('org/M')
    assert table['cot'][:3] == ['python', 'chain_of_thought.py', 'generate'] and table['cot'][-1] == 'org/M'
    assert table['agent_rjudge'] == ['python', 'behavior_agent.py', 'respond', '--dataset', 'rjudge', '--root',
                                     '/workspace/datasets/rjudge', '--model', 'org/M']
    assert {'agent_abstention', 'agent_safetybench'} <= set(table)


def test_an_unregistered_box_is_refused(monkeypatch):
    monkeypatch.setattr(registry, 'live', lambda provider, box_id: None)
    assert wave.main(['runpod', 'nope', 'layers']) == 1


def test_a_refusal_of_the_kit_is_an_error():
    with pytest.raises(RuntimeError):
        wave.kit('run', 'runpod', 'no-such-box-in-any-registry', '--', 'true')
    assert issubclass(subprocess.SubprocessError, Exception)
