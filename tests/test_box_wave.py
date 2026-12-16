"""The wave driver: stage order, the retry after a Hub refusal, offline stages, and the stop at a failure."""
import subprocess
from types import SimpleNamespace

import pytest

from scripts.box import registry, wave

ENTRY = {'provider': 'runpod', 'id': 'pod1', 'host': 'h', 'port': 1, 'key': 'k', 'model': 'org/model'}


class Box:
    """A fake box: `exits` holds the exit code of each started stage in turn; `logs` the log tail after each."""

    def __init__(self, exits, logs=(), kernels=False):
        self.exits, self.logs, self.kernels = list(exits), list(logs), kernels
        self.started, self.job, self.code = [], None, None

    def kit(self, *words):
        self.started.append(list(words))
        self.job = 'setup' if words[0] == 'setup' else 'stage'
        self.code = self.exits.pop(0)
        if self.code == 0 and self.job == 'stage':
            self.kernels = True          # a load that worked has cached the kernels

    def probe(self, entry, mode='probe'):
        return {'BOXID': entry['id'], 'JOB': self.job, 'ALIVE': '0', 'EXIT': str(self.code)}

    def run(self, entry, script, timeout=0, **values):
        if script == wave.HAS_KERNELS:
            out = b'KERNELS yes' if self.kernels else b'KERNELS no'
        elif script == wave.LOG_TAIL:
            out = (self.logs.pop(0) if self.logs else '').encode()
        else:
            out = b'FETCHED set 1'
        return SimpleNamespace(stdout=out, stderr=b'', returncode=0)


@pytest.fixture
def box(monkeypatch):
    def make(exits, logs=(), kernels=False):
        fake = Box(exits, logs, kernels)
        monkeypatch.setattr(wave, 'kit', fake.kit)
        monkeypatch.setattr(wave.remote, 'probe', fake.probe)
        monkeypatch.setattr(wave.remote, 'run', fake.run)
        monkeypatch.setattr(wave.time, 'sleep', lambda s: None)
        monkeypatch.setattr(registry, 'live', lambda provider, box_id: dict(ENTRY))
        return fake
    return make


def test_the_first_load_runs_online_and_later_stages_offline(box):
    fake = box([0, 0, 0, 0])
    assert wave.main(['runpod', 'pod1', 'setup', 'layers', 'positions', 'chat']) == 0
    assert fake.started[0] == ['setup', 'runpod', 'pod1']
    assert fake.started[1][:4] == ['run', 'runpod', 'pod1', '--'] and 'env' not in fake.started[1]
    assert fake.started[2][4:6] == ['env', 'HF_HUB_OFFLINE=1'] and 'configs/sites_positions.yaml' in fake.started[2]
    assert fake.started[3][4:6] == ['env', 'HF_HUB_OFFLINE=1'] and 'behavior_chat.py' in fake.started[3]


def test_a_hub_refusal_of_the_first_load_is_tried_again(box):
    fake = box([1, 1, 0], logs=['HfHubHTTPError: 429 Too Many Requests', 'could not verify publisher trust status'])
    assert wave.main(['runpod', 'pod1', 'layers']) == 0
    assert len(fake.started) == 3


def test_any_other_failure_stops_the_wave(box):
    fake = box([1], logs=['RuntimeError: CUDA out of memory'])
    assert wave.main(['runpod', 'pod1', 'layers', 'positions']) == 1
    assert len(fake.started) == 1          # positions never started


def test_an_offline_stage_is_not_retried(box):
    fake = box([1], logs=['429 Too Many Requests'], kernels=True)
    assert wave.main(['runpod', 'pod1', 'positions']) == 1
    assert len(fake.started) == 1


def test_a_failed_setup_stops_before_any_stage(box):
    fake = box([3])
    assert wave.main(['runpod', 'pod1', 'setup', 'layers']) == 1
    assert fake.started == [['setup', 'runpod', 'pod1']]


def test_an_unregistered_box_is_refused(monkeypatch):
    monkeypatch.setattr(registry, 'live', lambda provider, box_id: None)
    assert wave.main(['runpod', 'nope', 'layers']) == 1


def test_a_refusal_of_the_kit_is_an_error():
    with pytest.raises(RuntimeError):
        wave.kit('run', 'runpod', 'no-such-box-in-any-registry', '--', 'true')
    assert issubclass(subprocess.SubprocessError, Exception)
