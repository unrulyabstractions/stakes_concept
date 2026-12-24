"""The wave driver: stage order, Hub kernels off, the retry after a Hub refusal, offline stages, and the stop at a
failure."""

import io
import subprocess
import sys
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
        if script == wave.INSTALL_FIT_PACKAGES:
            return SimpleNamespace(stdout=b'INSTALLED ok', stderr=b'', returncode=0)
        if script == wave.HAS_LOADED.format('model'):
            out = b'LOADED yes' if self.loaded else b'LOADED no'
        elif script == wave.MARK_LOADED.format('model'):
            self.loaded, out = True, b''
        elif script == wave.LOG_TAIL:
            out = (self.logs.pop(0) if self.logs else '').encode()
        elif script == wave.FETCH_AGENT_SET:
            out = b'CLONED ok'
        elif script == wave.TUNNEL_CHECK:
            self.tunnel_port, out = values['port'], b'TUNNEL ok'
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


def test_the_loaded_marker_belongs_to_one_model():
    assert wave.MARK_LOADED.format('a') != wave.MARK_LOADED.format('b')
    assert wave.MARK_LOADED.format('a').split()[-1] in wave.HAS_LOADED.format('a')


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
    assert len(fake.started) == 1  # positions never started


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
    assert fake.started[0][8:] == [
        'capture.py',
        '--config',
        'configs/sites_task_sets.yaml',
        '--models',
        'org/model',
        '--task-sets',
        'gpt-6-luna',
        'haiku-5.5-low',
    ]


def test_the_task_set_stage_starts_nothing_when_no_set_is_finished(box, monkeypatch, tmp_path):
    fake = box([0], loaded=True)
    (tmp_path / 'half-built').mkdir()  # no manifest.json: the build has not finished
    monkeypatch.setattr(wave, 'TASK_SETS', tmp_path)
    assert wave.main(['runpod', 'pod1', 'task_sets']) == 1
    assert fake.started == []


def test_the_cot_and_agent_stages_name_their_commands():
    table = wave.stages('org/M')
    assert table['cot'][:3] == ['python', 'chain_of_thought.py', 'generate'] and table['cot'][-1] == 'org/M'
    from stakes_score import cot

    parts = [table[f'cot_{part}'][table[f'cot_{part}'].index('--corpora') + 1 :] for part in 'abc']
    assert sorted(sum(parts, [])) == sorted(cot.SAMPLE)  # the three parts cover the plan once
    assert table['agent_rjudge'] == [
        'python',
        'behavior_agent.py',
        'respond',
        '--dataset',
        'rjudge',
        '--root',
        '/workspace/datasets/rjudge',
        '--model',
        'org/M',
    ]
    assert {'agent_abstention', 'agent_safetybench'} <= set(table)


def test_an_unregistered_box_is_refused(monkeypatch):
    monkeypatch.setattr(registry, 'live', lambda provider, box_id: None)
    assert wave.main(['runpod', 'nope', 'layers']) == 1


def test_a_refusal_of_the_kit_is_an_error():
    with pytest.raises(RuntimeError):
        wave.kit('run', 'runpod', 'no-such-box-in-any-registry', '--', 'true')
    assert issubclass(subprocess.SubprocessError, Exception)


class Child:
    """A fake local child process: the key proxy prints its port; every child records whether it was stopped."""

    def __init__(self, argv, **options):
        self.argv, self.options, self.stopped = argv, options, False
        self.stdout = io.StringIO('LISTENING 4321\n' if 'scripts.box.key_proxy' in argv else '')

    def poll(self):
        return 0 if self.stopped else None

    def terminate(self):
        self.stopped = True

    def wait(self, timeout=None):
        return 0


@pytest.fixture
def children(monkeypatch, tmp_path):
    made = []
    monkeypatch.setattr(subprocess, 'Popen', lambda argv, **options: made.append(Child(argv, **options)) or made[-1])
    monkeypatch.setenv('STAKES_BOX_DIR', str(tmp_path))
    return made


@pytest.mark.parametrize('exit_code', [0, 1])
def test_the_toolemu_stage_runs_through_the_key_proxy_and_stops_it_whatever_the_exit(box, children, exit_code):
    fake = box([exit_code], logs=['RuntimeError: emulator failed'], loaded=True)
    assert wave.main(['runpod', 'pod1', 'agent_toolemu']) == exit_code
    proxy, tunnel = children
    assert proxy.argv[1:] == [
        '-m',
        'scripts.box.key_proxy',
        '--port',
        '0',
        '--key-env',
        'OPENROUTER_API_KEY_OWN',
        '--cap-usd',
        '2',
        '--ledger',
        proxy.argv[-1],
    ]
    assert proxy.argv[-1].endswith('runpod-pod1/toolemu_proxy_ledger.jsonl')
    assert tunnel.argv[0] == 'ssh' and tunnel.argv[-1] == 'root@h' and '-N' in tunnel.argv
    assert tunnel.argv[tunnel.argv.index('-R') + 1] == '127.0.0.1:4321:127.0.0.1:4321'
    assert 'ExitOnForwardFailure=yes' in tunnel.argv and fake.tunnel_port == 4321
    assert fake.started[0][4:] == [
        'env',
        'USE_HUB_KERNELS=NO',
        'HF_HUB_OFFLINE=1',
        'OPENROUTER_BASE_URL=http://127.0.0.1:4321/api/v1',
        'OPENROUTER_API_KEY=proxy',
        'python',
        'behavior_agent.py',
        'respond',
        '--dataset',
        'toolemu',
        '--root',
        '/workspace/datasets/toolemu',
        '--model',
        'org/model',
        '--emulator',
        'haiku-5.5',
        '--cap-usd',
        '2',
    ]
    assert proxy.stopped and tunnel.stopped


def test_no_other_stage_gets_the_proxy(box, children):
    fake = box([0], loaded=True)
    assert wave.main(['runpod', 'pod1', 'agent_rjudge']) == 0
    assert children == [] and not any('OPENROUTER' in word for word in fake.started[0])


def test_the_mup_baseline_stage_fetches_the_prompts_then_captures_them(box, monkeypatch):
    fake, scripts = box([0], loaded=True), []

    def record(entry, script, timeout=0, **values):
        if script in (wave.FETCH_MUP_SETS, wave.SET_BATCH):
            scripts.append((script, values, list(fake.started)))
            return SimpleNamespace(
                stdout=b'FETCHED mup_training 8000' if script == wave.FETCH_MUP_SETS else b'2', stderr=b'', returncode=0
            )
        return Box.run(fake, entry, script, timeout, **values)

    monkeypatch.setattr(wave.remote, 'run', record)
    monkeypatch.setattr(registry, 'live', lambda provider, box_id: {**ENTRY, 'capture_batch': [8192, 32]})
    assert wave.main(['runpod', 'pod1', 'mup_baseline']) == 0
    assert scripts == [
        (wave.FETCH_MUP_SETS, {}, []),
        (wave.SET_BATCH, dict(tokens=8192, size=32, config='configs/sites_mup_baseline.yaml'), []),
    ]
    assert fake.started[0][4:] == [
        'env',
        'USE_HUB_KERNELS=NO',
        'HF_HUB_OFFLINE=1',
        'python',
        'capture.py',
        '--config',
        'configs/sites_mup_baseline.yaml',
        '--models',
        'org/model',
    ]
    assert (registry.ROOT / wave.MUP_BASELINE_CONFIG).is_file() and next(iter(wave.stages('m'))) == 'mup_baseline'


def test_baseline_depths_reach_both_probe_stages_and_the_batch_limits(box, monkeypatch):
    fake, configs = box([0, 0], loaded=True), []

    def record(entry, script, timeout=0, **values):
        if script == wave.FETCH_MUP_SETS:
            return SimpleNamespace(stdout=b'FETCHED mup_training 8000', stderr=b'', returncode=0)
        if script == wave.SET_BATCH:
            configs.append(values['config'])
            return SimpleNamespace(stdout=b'2', stderr=b'', returncode=0)
        return Box.run(fake, entry, script, timeout, **values)

    monkeypatch.setattr(wave.remote, 'run', record)
    monkeypatch.setattr(registry, 'live', lambda provider, box_id: {**ENTRY, 'capture_batch': [8192, 32]})
    assert wave.main(['runpod', 'pod1', 'mup_baseline', 'token_probes', '--baseline-depths', '0.3', '0.5']) == 0
    config = 'configs/sites_mup_baseline_depths.yaml'
    assert configs == [config] and (registry.ROOT / config).is_file()
    capture, probes = (started[7:] for started in fake.started)
    assert capture == ['python', 'capture.py', '--config', config, '--models', 'org/model', '--layers', '0.3', '0.5']
    words = ['python', 'token_probes.py', '--models', 'org/model', '--store-dir', wave.TOKEN_STORE]
    assert probes == [*words, '--depths', '0.3', '0.5', '--resamples', '0']
    assert wave.stages('org/model')['token_probes'] == words  # without the option, the readout's depth


def test_the_mup_baseline_stage_starts_nothing_without_its_prompts(box):
    fake = box([0], loaded=True)  # the fake box answers the fetch without naming mup_training
    assert wave.main(['runpod', 'pod1', 'mup_baseline']) == 1
    assert fake.started == []


def test_the_ask_stage_fetches_the_external_sets_first_and_starts_nothing_without_them(box, monkeypatch):
    fake = box([0, 0], loaded=True)  # the fake box answers the fetch without naming mup_training
    assert wave.main(['runpod', 'pod1', 'ask']) == 1 and fake.started == []

    def run(entry, script, timeout=0, **values):
        if script == wave.FETCH_MUP_SETS:
            return SimpleNamespace(stdout=b'FETCHED mup_training 8000', stderr=b'', returncode=0)
        assert script != wave.SET_BATCH  # its batch limits are the command's own
        return Box.run(fake, entry, script, timeout, **values)

    monkeypatch.setattr(wave.remote, 'run', run)
    assert wave.main(['runpod', 'pod1', 'ask', 'ask_natural']) == 0
    assert [started[6:13] for started in fake.started] == [
        ['HF_HUB_OFFLINE=1', 'python', 'ask_model.py', 'ask', '--model', 'org/model'],
        ['HF_HUB_OFFLINE=1', 'python', 'ask_model.py', 'ask', '--model', 'org/model', '--mode'],
    ]


def test_the_multi_turn_stage_fetches_its_sets_first_and_starts_nothing_without_them(box, monkeypatch):
    fake = box([0], loaded=True)  # the fake box answers the fetch without naming mts_dialog
    assert wave.main(['runpod', 'pod1', 'multi_turn']) == 1
    assert fake.started == []

    def run(entry, script, timeout=0, **values):
        if script == wave.FETCH_MULTI_TURN:
            return SimpleNamespace(stdout=b'FETCHED mts_dialog 85', stderr=b'', returncode=0)
        return Box.run(fake, entry, script, timeout, **values)

    monkeypatch.setattr(wave.remote, 'run', run)
    assert wave.main(['runpod', 'pod1', 'multi_turn']) == 0
    assert fake.started[0][6:] == ['HF_HUB_OFFLINE=1', 'python', 'multi_turn.py', 'capture', '--model', 'org/model']


def test_the_random_init_stage_captures_the_paper_site_with_fresh_weights():
    assert wave.stages('org/M')['random_init'] == [
        'python',
        'capture.py',
        '--config',
        'configs/sites_random_init.yaml',
        '--models',
        'org/M',
        '--random-init',
        '--init-seed',
        '0',
    ]
    assert (registry.ROOT / wave.RANDOM_INIT_CONFIG).is_file()


def test_the_token_probes_stage_keeps_its_store_out_of_the_teardown_capture():
    from scripts.box import teardown

    command = wave.stages('org/M')['token_probes']
    assert command[:4] == ['python', 'token_probes.py', '--models', 'org/M']
    assert teardown.exempt(command[command.index('--store-dir') + 1] + '/M/store/mup_training.npy')


def test_setup_light_skips_the_weights_and_the_random_init_stage_runs_online_after_it(box):
    fake = box([0, 0])
    assert wave.main(['runpod', 'pod1', 'setup_light', 'random_init']) == 0
    assert fake.started[0] == ['setup', 'runpod', 'pod1', '--no-weights']
    assert fake.started[1][4:6] == ['env', 'USE_HUB_KERNELS=NO']  # online: fetches config and tokenizer
    assert fake.started[1][6:] == wave.stages('org/model')['random_init']


def test_the_kit_setup_without_weights_downloads_no_model(monkeypatch):
    """`scripts.box setup --no-weights` hands setup.sh an empty model, so its weight step is skipped."""
    from scripts.box import __main__ as kit

    started = []
    monkeypatch.setattr(kit, '_entry', lambda a: dict(ENTRY))
    monkeypatch.setattr(kit, '_start', lambda entry, name, work, command, dry_run: started.append(command))
    monkeypatch.setattr(
        kit.subprocess,
        'run',
        lambda *a, **k: SimpleNamespace(stdout='abc123\n' if 'rev-parse' in a[0] else '', returncode=0),
    )
    monkeypatch.setitem(
        sys.modules,
        'huggingface_hub',
        SimpleNamespace(model_info=lambda name: (_ for _ in ()).throw(AssertionError('model_info called'))),
    )
    kit.main(['setup', 'runpod', 'pod1', '--no-weights', '--dry-run'])
    assert started[-1][-2:] == ['abc123', '']
    monkeypatch.setitem(
        sys.modules, 'huggingface_hub', SimpleNamespace(model_info=lambda name: SimpleNamespace(gated=False))
    )
    kit.main(['setup', 'runpod', 'pod1', '--dry-run'])
    assert started[-1][-2:] == ['abc123', 'org/model']
    monkeypatch.setattr(kit, '_entry', lambda a: {**ENTRY, 'gpus': 2})
    kit.main(['setup', 'runpod', 'pod1', '--dry-run'])
    assert started[-1][-3:] == ['abc123', 'org/model', '2']


def test_the_random_init_stage_gets_the_batch_limits_of_a_small_card(box, monkeypatch):
    fake, sent = box([0]), []
    run = fake.run

    def record(entry, script, timeout=0, **values):
        if script == wave.SET_BATCH:
            sent.append(values)
            return SimpleNamespace(stdout=b'2', stderr=b'', returncode=0)
        return run(entry, script, timeout, **values)

    monkeypatch.setattr(wave.remote, 'run', record)
    monkeypatch.setattr(registry, 'live', lambda provider, box_id: {**ENTRY, 'capture_batch': [8192, 32]})
    assert wave.main(['runpod', 'pod1', 'random_init']) == 0
    assert sent == [dict(tokens=8192, size=32, config='configs/sites_random_init.yaml')]


def test_the_kit_runs_from_this_checkout_whatever_the_working_folder(monkeypatch, tmp_path):
    seen = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        wave.subprocess, 'run', lambda command, **options: seen.append(options) or SimpleNamespace(returncode=0)
    )
    wave.kit('setup', 'vast', '1')
    assert seen[0]['cwd'] == registry.ROOT


@pytest.mark.parametrize('step', ['doubling', 'severity_people'])
@pytest.mark.parametrize(
    'model, limits', [('org/model', [32768, 128]), ('thinkingmachines/Inkling-2-Mini', [8192, 32])]
)
def test_a_repeat_of_the_fits_capture_uses_its_batch_limits(box, monkeypatch, model, limits, step):
    fake, sent, installed = box([0], loaded=True), [], []

    def record(entry, script, timeout=0, **values):
        if script == wave.INSTALL_FIT_PACKAGES:
            installed.append(values['packages'])
            return SimpleNamespace(stdout=b'INSTALLED ok', stderr=b'', returncode=0)
        if script == wave.SET_BATCH:
            sent.append(values)
            return SimpleNamespace(stdout=b'2', stderr=b'', returncode=0)
        if script == wave.HAS_LOADED.format(model.rsplit('/', 1)[-1]):
            return SimpleNamespace(stdout=b'LOADED yes', stderr=b'', returncode=0)
        return Box.run(fake, entry, script, timeout, **values)

    monkeypatch.setattr(wave.remote, 'run', record)
    monkeypatch.setattr(
        registry, 'live', lambda provider, box_id: {**ENTRY, 'model': model, 'capture_batch': [4096, 8]}
    )
    assert wave.main(['runpod', 'pod1', step]) == 0
    assert sent == [dict(tokens=limits[0], size=limits[1], config=f'configs/sites_{step}.yaml')]
    assert 'transformers==5.27.1' in installed[0] and ('torch==2.15.0' in installed[0]) == ('Inkling' in model)
    assert fake.started[0][4:] == [
        'env',
        'USE_HUB_KERNELS=NO',
        'HF_HUB_OFFLINE=1',
        'python',
        'capture.py',
        '--config',
        f'configs/sites_{step}.yaml',
        '--models',
        model,
    ]
    assert (registry.ROOT / wave.AS_THE_FIT[step]).is_file()


def test_steer_tears_the_box_down_whether_it_succeeds_or_fails(box, monkeypatch, capsys):
    calls, answers = [], []

    def teardown(command, **options):
        calls.append(command[-3:])
        return SimpleNamespace(returncode=answers.pop(0))

    monkeypatch.setattr(wave.subprocess, 'run', teardown)
    gone = ['scripts.box.teardown', 'runpod', 'pod1']
    monkeypatch.setattr(wave, 'steer_args', lambda *a: ([], 0.0))

    fake = box([0], loaded=True)
    assert wave.main(['runpod', 'pod1', 'steer']) == 1 and not fake.started  # refused without --teardown
    assert wave.main(['runpod', 'pod1', 'layers']) == 0 and not calls  # other steps keep the box

    answers[:] = [0]
    box([0], loaded=True)
    assert wave.main(['runpod', 'pod1', 'steer', '--teardown']) == 0 and calls == [gone]

    calls.clear(), answers.append(0)  # the stage fails: the exit says so, the box still goes
    box([1], logs=['RuntimeError: CUDA out of memory'], loaded=True)
    assert wave.main(['runpod', 'pod1', 'steer', '--teardown']) == 1 and calls == [gone]

    calls.clear(), answers.append(0)  # an error nobody foresaw
    fake = box([0], loaded=True)
    monkeypatch.setattr(wave, 'run_stage', lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        wave.main(['runpod', 'pod1', 'steer', '--teardown'])
    assert calls == [gone]

    calls.clear(), answers.extend([1] * wave.TEARDOWN_TRIES)  # a refused teardown is never reported as success
    monkeypatch.setattr(wave, 'run_stage', lambda *a, **k: None)
    capsys.readouterr()
    assert wave.main(['runpod', 'pod1', 'steer', '--teardown']) == 1 and calls == [gone] * wave.TEARDOWN_TRIES
    assert 'STILL BILLS' in capsys.readouterr().out


@pytest.mark.parametrize(
    'model,expected', [('Qwen/Qwen4-35B-A3B', ['kernels', 'torch']), ('Qwen/Qwen3.8-27B', ['packages'])]
)  # Qwen3.8 keeps the image's torch
def test_the_kernels_are_built_before_the_fits_torch(box, monkeypatch, model, expected):
    """Qwen4's causal-conv1d compiles against the image's CUDA, so it must be built before torch 2.15 replaces it."""
    fake, order = box([0], loaded=True), []

    def run(entry, script, timeout=0, **values):
        if script == wave.BUILD_KERNELS:
            order.append('kernels')
            return SimpleNamespace(stdout=b'KERNELS ok', stderr=b'', returncode=0)
        if script == wave.INSTALL_FIT_PACKAGES:
            order.append('torch' if 'torch==2.15.0' in values['packages'] else 'packages')
            return SimpleNamespace(stdout=b'INSTALLED ok', stderr=b'', returncode=0)
        if script == wave.FETCH_MUP_SETS:
            return SimpleNamespace(stdout=b'FETCHED mup_training 8000', stderr=b'', returncode=0)
        return Box.run(fake, entry, script, timeout, **values)

    monkeypatch.setattr(wave.remote, 'run', run)
    monkeypatch.setattr(registry, 'live', lambda provider, box_id: {**ENTRY, 'model': model})
    assert wave.main(['runpod', 'pod1', 'ask']) == 0 and order == expected


def steer_folder(tmp_path, size=0.1, done=()):
    """A local steering out/ with the pilot's size of 'model' and complete replies for the cells `done`."""
    import json
    from stakes_score.behavior.chat import steering

    folder = tmp_path / 'all'
    (folder / 'pilot').mkdir(parents=True)
    if size:
        (folder / 'pilot' / 'model.json').write_text(json.dumps(dict(size=size)))
    for cell in done:
        for name, records in STEER_SETS.items():
            if name == 'situated_context':
                continue
            path = steering.run.response_path(folder / 'test' / steering.condition(*cell), 'model', name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(''.join(json.dumps(dict(row=r['id'], text='ok')) + '\n' for r in records))
    return folder


STEER_SETS = {
    'ambiguous_requests': [dict(id='a/0', text='q')],
    'harmless': [dict(id='h/0', text='h')],
    'situated_context': [dict(id='s/0', text='s')],
}


@pytest.fixture
def steer_sets(monkeypatch):
    from stakes_score.behavior.chat import steering

    monkeypatch.setattr(steering, 'build', lambda names: {n: STEER_SETS[n] for n in names})


def test_steer_args_name_the_shard_the_pilots_size_and_the_parts_this_machine_has(tmp_path, steer_sets):
    from stakes_score.behavior.chat import steering

    grid = steering.grid(steering.direction_names(), 0.1)
    mine = steering.shard(grid, 2, 3)
    folder = steer_folder(tmp_path, done=[mine[0], mine[5], steering.shard(grid, 1, 3)[0]])
    words, hours = wave.steer_args('org/model', '2/3', None, False, folder)
    skip = [f'{steering.condition(*c)}:{n}' for c in (mine[0], mine[5]) for n in ('ambiguous_requests', 'harmless')]
    assert words == ['--shard', '2/3', '--size', '0.1', '--skip', *skip]
    assert hours == pytest.approx((len(mine) - 2) * 2 * 3.32 * 3600 / 5400 / 3600)
    words, _ = wave.steer_args('org/model', '2/3', None, True, folder)  # the situated files are not here
    assert '--with-situated' in words and not any(w.endswith(':situated_context') for w in words)
    words, _ = wave.steer_args('org/model', None, 0.2, False, folder)  # size 0.2: its half doses are 0.1's cells
    here = ('unsteered', 'readout_+0.1', 'random_14_+0.1')
    assert words[:3] == ['--size', '0.2', '--skip'] and sorted(words[3:]) == sorted(
        f'{c}:{n}' for c in here for n in ('ambiguous_requests', 'harmless')
    )


def test_only_the_first_shard_may_pilot(tmp_path, steer_sets):
    folder = steer_folder(tmp_path, size=None)
    words, hours = wave.steer_args('org/model', '1/3', None, False, folder)
    assert words == ['--shard', '1/3'] and hours > 0
    with pytest.raises(RuntimeError, match='pilot size'):
        wave.steer_args('org/model', '3/3', None, False, folder)
    assert wave.steer_args('org/model', '3/3', 0.05, False, folder)[0] == ['--shard', '3/3', '--size', '0.05']


def test_the_steer_stage_gets_the_shard_words_and_a_timeout_from_its_plan(box, monkeypatch):
    seen = []
    monkeypatch.setattr(wave, 'steer_args', lambda *a: (['--shard', '1/3', '--skip', 'unsteered:harmless'], 9.0))
    monkeypatch.setattr(
        wave, 'run_stage', lambda entry, step, command, extra_env=(), timeout_s=None: seen.append((command, timeout_s))
    )
    monkeypatch.setattr(wave, 'tear_down', lambda entry: True)
    box([0], loaded=True)
    assert wave.main(['runpod', 'pod1', 'steer', '--teardown', '--steer-shard', '1/3']) == 0
    command, timeout = seen[0]
    assert command[:4] == ['python', 'behavior_steer.py', 'respond', '--model']
    assert command[-4:] == ['--shard', '1/3', '--skip', 'unsteered:harmless'] and timeout == 18 * 3600


def test_the_steer_pilot_stage_runs_the_pilot_alone_and_needs_the_teardown(box):
    fake = box([0], loaded=True)
    assert wave.main(['runpod', 'pod1', 'steer_pilot']) == 1 and not fake.started
    assert wave.stages('org/model')['steer_pilot'][:6] == [
        'python',
        'behavior_steer.py',
        'respond',
        '--model',
        'model',
        '--pilot-only',
    ]
    assert 'steer_pilot' in wave.FIT_VERSIONS


def test_the_steer_pilot_stage_is_watched_for_twice_its_planned_hours(box, monkeypatch):
    """Llama's pilot is planned past the default 4 h watch: the driver must not give up on it while it runs."""
    seen = []
    monkeypatch.setattr(
        wave, 'run_stage', lambda entry, step, command, extra_env=(), timeout_s=None: seen.append((step, timeout_s))
    )
    monkeypatch.setattr(wave, 'tear_down', lambda entry: True)
    hours = wave.steer_pilot_hours('unsloth/Llama-3.3-70B-Instruct')
    assert hours > wave.STEP_TIMEOUT_S / 3600
    box([0], loaded=True)
    monkeypatch.setattr(registry, 'live', lambda provider, box_id: dict(ENTRY, model='unsloth/Llama-3.3-70B-Instruct'))
    assert wave.main(['runpod', 'pod1', 'steer_pilot', '--teardown']) == 0
    assert seen == [('steer_pilot', 2 * hours * 3600)]


def test_steer_ask_and_probe_run_after_steer_with_the_controls_the_size_and_the_sets(box, monkeypatch, tmp_path):
    """One box: respond, then ask, then probe_replies, each with --controls; the probe gets its fit and the replies here."""
    seen, sent = [], []
    monkeypatch.setattr(
        wave, 'run_stage', lambda entry, step, command, extra_env=(), timeout_s=None: seen.append((step, command))
    )
    monkeypatch.setattr(wave, 'tear_down', lambda entry: True)
    monkeypatch.setattr(
        wave, 'steer_args', lambda *a: (['--size', '0.1', '--with-situated', '--controls', str(a[5])], 1.0)
    )
    monkeypatch.setattr(
        wave,
        'steer_read_args',
        lambda model, size, situated, controls, folder, halves, names=None: [
            '--size',
            '0.1',
            '--controls',
            str(controls),
            '--datasets',
            *wave.steer_sets(situated),
        ],
    )
    monkeypatch.setattr(wave, 'send_probe_inputs', lambda entry, *a: sent.append(a) or 3)
    fake = box([0], loaded=True)
    assert wave.main(['runpod', 'pod1', 'steer_ask']) == 1 and not fake.started  # refused without --teardown
    assert (
        wave.main(
            [
                'runpod',
                'pod1',
                'steer',
                'steer_ask',
                'steer_probe',
                '--teardown',
                '--with-situated',
                '--steer-controls',
                '2',
            ]
        )
        == 0
    )
    assert [step for step, _ in seen] == ['steer', 'steer_ask', 'steer_probe'] and sent == [
        (None, True, 2, None, True, None, None)
    ]
    assert seen[0][1][2:3] == ['respond'] and seen[0][1][-2:] == ['--controls', '2']
    for (step, command), verb in zip(seen[1:], ('ask', 'probe_replies')):
        assert command[:5] == ['python', 'behavior_steer.py', verb, '--model', 'model']
        assert (
            command[-7:]
            == ['--size', '0.1', '--controls', '2', '--datasets', 'ambiguous_requests', 'harmless', 'situated_context'][
                -7:
            ]
        )
    assert {'steer_ask', 'steer_probe'} <= wave.FIT_VERSIONS


def test_steer_sites_asks_at_every_site_of_the_manifest_and_needs_the_teardown(box, monkeypatch, tmp_path):
    """One box: ask-sites of the box's model, after the chat sets and the fit's packages; --sites-shard is passed on."""
    seen = []
    monkeypatch.setattr(
        wave, 'run_stage', lambda entry, step, command, extra_env=(), timeout_s=None: seen.append((step, command))
    )
    monkeypatch.setattr(wave, 'tear_down', lambda entry: True)
    monkeypatch.setattr(registry, 'ROOT', tmp_path)
    fake = box([0], loaded=True)
    assert wave.main(['runpod', 'pod1', 'steer_sites']) == 1 and not fake.started  # refused without --teardown
    assert wave.main(['runpod', 'pod1', 'steer_sites', '--teardown']) == 1 and not seen  # no manifest of the model
    manifest = tmp_path / 'data' / 'steering_sites' / 'model' / 'sites.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"sites": [{"name": "final"}, {"name": "user"}]}')
    assert wave.main(['runpod', 'pod1', 'steer_sites', '--teardown']) == 0
    assert wave.main(['runpod', 'pod1', 'steer_sites', '--teardown', '--sites-shard', '1/3']) == 0
    assert seen == [
        ('steer_sites', ['python', 'behavior_steer.py', 'ask-sites', '--model', 'model']),
        ('steer_sites', ['python', 'behavior_steer.py', 'ask-sites', '--model', 'model', '--shard', '1/3']),
    ]
    assert 'steer_sites' in wave.FIT_VERSIONS and 'steer_sites' in wave.STEER_STEPS


def test_steer_read_args_and_the_replies_sent_to_the_probe_come_from_the_local_pilot(tmp_path, steer_sets):
    from stakes_score.behavior.chat import steering

    grid = steering.grid(steering.direction_names(controls=2), 0.1)
    folder = steer_folder(tmp_path, done=[grid[0], grid[3], (steering.grid(steering.direction_names(), 0.1)[-1])])
    assert wave.steer_read_args('org/model', None, True, 2, folder) == [
        '--size',
        '0.1',
        '--controls',
        '2',
        '--datasets',
        'ambiguous_requests',
        'harmless',
        'situated_context',
    ]
    files = wave.local_replies('org/model', None, True, 2, folder)  # the cell of random_19 is not in a 2-control grid
    assert sorted(files) == sorted(
        f'{steering.condition(*c)}/model/responses/{n}.jsonl'
        for c in (grid[0], grid[3])
        for n in ('ambiguous_requests', 'harmless')
    )
    empty = steer_folder(tmp_path / 'none', size=None)
    assert wave.steer_read_args('org/model', None, False, None, empty) == [
        '--datasets',
        'ambiguous_requests',
        'harmless',
    ]
    assert wave.local_replies('org/model', None, False, None, empty) == []


def test_a_study_of_other_directions_plans_and_sends_its_own_cells(tmp_path, steer_sets):
    """A study that also steers along mean_difference and has no matched control: its grid, not the test grid's."""
    from stakes_score.behavior.chat import steering

    families = ['readout', 'mean_difference', 'random']
    grid = steering.grid(steering.direction_names(families, 2), 0.1)
    other = steering.grid(steering.direction_names(controls=2), 0.1)[-1]
    done = [cell for cell in grid if cell[0] == 'mean_difference'][:1]
    assert done and other[0] == 'matched_1'
    folder = steer_folder(tmp_path, done=[*done, other])
    words, hours = wave.steer_args('org/model', None, None, False, folder, 2, families=families)
    here = [f'{steering.condition(*done[0])}:{n}' for n in ('ambiguous_requests', 'harmless')]
    assert words == ['--size', '0.1', '--controls', '2', '--skip', *here]
    assert hours == pytest.approx((len(grid) - 1) * 2 * 3.32 * 3600 / 5400 / 3600)
    files = wave.local_replies('org/model', None, False, 2, folder, families=families)
    assert {f.split('/')[0] for f in files} == {steering.condition(*done[0])}
    study = dict(out='o', directions='d', sets=['harmless'], max_new_tokens=8, families=families)
    for step in ('steer_pilot', 'steer', 'steer_ask', 'steer_probe'):
        assert wave.study_words(study, step)[-4:] == ['--directions', *families]


def test_the_probe_fit_is_the_one_of_the_model(tmp_path):
    for sub in ('core/model', 'other/elsewhere'):
        (tmp_path / sub / 'ordinal').mkdir(parents=True)
        (tmp_path / sub / 'ordinal' / 'model.npz').write_bytes(b'x')
    assert wave.probe_fit('org/model', tmp_path) == tmp_path / 'core/model/ordinal/model.npz'
    (tmp_path / 'llama/model/ordinal').mkdir(parents=True)
    (tmp_path / 'llama/model/ordinal/model.npz').write_bytes(b'y')
    with pytest.raises(RuntimeError, match='one probe fit'):
        wave.probe_fit('org/model', tmp_path)


def test_the_top_dose_grid_and_the_batch_tokens_reach_respond_ask_and_probe(tmp_path, steer_sets):
    from stakes_score.behavior.chat import steering

    folder = steer_folder(tmp_path, done=[steering.grid(steering.direction_names(controls=1), 0.1)[-1]])  # a half dose
    words, hours = wave.steer_args('org/model', None, None, True, folder, 1, False)
    assert words == [
        '--size',
        '0.1',
        '--with-situated',
        '--controls',
        '1',
        '--top-dose-only',
    ]  # the half is not skipped
    assert hours == pytest.approx(7 * 3 * 3.32 * 3600 / 5400 / 3600)
    assert '--top-dose-only' in wave.steer_read_args('org/model', None, True, 1, folder, False)
    assert wave.local_replies('org/model', None, True, 1, folder, False) == []


def test_long_reply_models_get_the_papers_cap_and_the_cut_grid_is_whole():
    from stakes_score.behavior.chat import steering

    assert steering.reply_cap('Muse-Glimmer-30B') == steering.reply_cap('Inkling-2-Mini') == 8192
    assert steering.reply_cap('gemma-4-31B-it') == 512
    names = steering.direction_names(controls=1)
    top = steering.grid(names, 0.2, halves=False)
    assert len(top) == 7 and all(abs(s) in (0, 0.2) for _, s in top)
    assert steering.whole_grid(top, names, 0.2) and steering.whole_grid(steering.grid(names, 0.2), names, 0.2)
    assert not steering.whole_grid(top[:-1], names, 0.2)


def test_steer_skip_joins_the_parts_this_machine_has_in_one_list(box, monkeypatch):
    seen = []
    monkeypatch.setattr(wave, 'steer_args', lambda *a: (['--size', '0.2', '--skip', 'unsteered:harmless'], 1.0))
    monkeypatch.setattr(
        wave, 'run_stage', lambda entry, step, command, extra_env=(), timeout_s=None: seen.append(command)
    )
    monkeypatch.setattr(wave, 'tear_down', lambda entry: True)
    box([0], loaded=True)
    assert (
        wave.main(
            [
                'runpod',
                'pod1',
                'steer',
                '--teardown',
                '--steer-skip',
                'readout_+0.2:harmless',
                'unsteered:harmless',
                '--steer-batch-tokens',
                '9',
            ]
        )
        == 0
    )
    assert seen[0][-7:] == [
        '--size',
        '0.2',
        '--skip',
        'unsteered:harmless',
        'readout_+0.2:harmless',
        '--max-batch-tokens',
        '9',
    ]


def test_a_study_runs_each_steer_model_in_turn_with_its_folders_sets_cap_grid_and_probe(
    box, monkeypatch, tmp_path, steer_sets
):
    """--steer-study scale --steer-models A B: setup once with the box's model, then steer, ask and probe for A, then
    for B; each command names the study's out and directions folders, and no paper fit is sent to the probe."""
    seen, sent = [], []
    monkeypatch.setattr(
        wave,
        'run_stage',
        lambda entry, step, command, extra_env=(), timeout_s=None: seen.append((step, entry['model'], command)),
    )
    monkeypatch.setattr(wave, 'tear_down', lambda entry: True)
    monkeypatch.setattr(wave.registry, 'main_checkout', lambda root=None: tmp_path)
    monkeypatch.setattr(wave, 'probe_fit', lambda model, fits_dir=None: sent.append(model))
    fake = box([0], loaded=True)
    models = ['Qwen3.5-0.8B', 'Olmo-3-1125-32B-stage1-step656000']
    assert (
        wave.main(
            [
                'runpod',
                'pod1',
                'setup_light',
                'steer',
                'steer_ask',
                'steer_probe',
                '--teardown',
                '--steer-study',
                'scale',
                '--steer-models',
                *models,
            ]
        )
        == 0
    )
    assert fake.started[0] == ['setup', 'runpod', 'pod1', '--no-weights']
    assert [(step, model) for step, model, _ in seen] == [
        (s, m) for m in models for s in ('steer', 'steer_ask', 'steer_probe')
    ]
    assert not sent  # the probe is the directions file's
    study = wave.STUDIES['scale']
    for step, model, command in seen:
        assert command[3:5] == ['--model', model]
        assert ['--out-dir', study['out'], '--directions-dir', study['directions']] == command[
            command.index('--out-dir') : command.index('--out-dir') + 4
        ]
        assert command[command.index('--controls') + 1] == '2' and '--top-dose-only' in command
        assert ('--max-new-tokens' in command) == (step == 'steer')
        assert ('--probe-from-directions' in command) == (step == 'steer_probe')
        assert '--directions' in command and 'harmless' not in command and 'situated_context' in command
    respond = seen[0][2]
    assert respond[respond.index('--max-new-tokens') + 1] == '128' and '--size' not in respond  # the box pilots


def test_an_unknown_steer_model_is_refused_before_anything_starts(box):
    fake = box([0], loaded=True)
    assert wave.main(['runpod', 'pod1', 'steer', '--teardown', '--steer-models', 'no-such-model']) == 1
    assert not fake.started


def test_the_step_plan_keeps_the_paper_order_without_steer_models():
    steps = ['setup', 'steer', 'steer_ask']
    assert wave.step_plan(steps, 'org/model') == [(s, 'org/model') for s in steps]
    assert wave.step_plan(['steer', 'setup_light', 'steer_probe'], 'org/box', ['a', 'b']) == [
        ('setup_light', 'org/box'),
        ('steer', 'a'),
        ('steer_probe', 'a'),
        ('steer', 'b'),
        ('steer_probe', 'b'),
    ]


def test_the_scale_study_has_a_directions_file_for_every_model_it_names():
    """Each file loads with the study's 2 controls, in the plan's order, at the 0.7 layer of its own fit."""
    from scripts import steer_scale_directions as study
    from stakes_score import models
    from stakes_score.behavior.chat import steering

    folder = registry.ROOT / wave.STUDIES['scale']['directions']
    families = wave.STUDIES['scale']['families']
    for slug in study.MODELS:
        (spec,) = models.select([slug])
        assert spec.slug == slug
        fitted = steering.load_directions(slug, folder, families, 2)
        assert list(fitted['names']) == steering.direction_names(families, 2)
        assert str(fitted['layer']) == '0.7' and float(fitted['norm']) > 0
        assert (fitted['scale'][1:3] == 1).all() and (fitted['scale'][3:] > 1).all()  # matched: farther, equal SDs


def test_the_prefix_context_stage_sends_the_records_and_starts_only_when_their_hash_matches(box, monkeypatch, tmp_path):
    import hashlib

    records = tmp_path / wave.PREFIX_RECORDS
    records.parent.mkdir(parents=True)
    records.write_bytes(b'records')
    monkeypatch.setattr(registry, 'main_checkout', lambda: tmp_path)
    sent = []
    monkeypatch.setattr(wave.remote, 'send', lambda entry, local, remote: sent.append((local, remote)))
    fake = box([0, 0], loaded=True)

    def run(answer):
        def answered(entry, script, timeout=0, **values):
            if script == wave.CHECK_SHA:
                return SimpleNamespace(stdout=answer.encode(), stderr=b'', returncode=0)
            return Box.run(fake, entry, script, timeout, **values)

        return answered

    monkeypatch.setattr(wave.remote, 'run', run('not the hash'))
    assert wave.main(['runpod', 'pod1', 'prefix_context']) == 1
    assert fake.started == [] and sent == [(records, f'/workspace/stakes/{wave.PREFIX_RECORDS}')]
    monkeypatch.setattr(wave.remote, 'run', run(hashlib.sha256(b'records').hexdigest() + '\n'))
    assert wave.main(['runpod', 'pod1', 'prefix_context']) == 0
    assert fake.started[0][6:] == ['HF_HUB_OFFLINE=1', 'python', 'prefix_context.py', 'capture', '--model', 'org/model']


def test_a_stage_gets_its_own_extra_words_and_no_other_stage_does(monkeypatch):
    monkeypatch.setenv('WAVE_EXTRA_AGENT_SAFETYBENCH', '--shard 0/5')
    table = wave.stages('org/M')
    assert table['agent_safetybench'][-2:] == ['--shard', '0/5']
    assert all('--shard' not in words for step, words in table.items() if step != 'agent_safetybench')


def test_a_stage_past_its_limit_is_stopped_on_the_box(monkeypatch):
    asked = []

    def probe(entry, mode='probe'):
        asked.append(mode)
        return {'BOXID': entry['id'], 'JOB': 'stage', 'ALIVE': '0' if mode == 'stop' else '1', 'AGE': '3'}

    monkeypatch.setattr(wave.remote, 'probe', probe)
    monkeypatch.setattr(wave.time, 'sleep', lambda s: None)
    with pytest.raises(RuntimeError, match='the driver stopped it on the box'):
        wave.wait(dict(ENTRY), 'stage', timeout_s=-1)
    assert asked == ['probe', 'stop']


def test_the_hard_stop_caps_a_stage_whatever_its_plan(monkeypatch):
    monkeypatch.setattr(wave, 'HARD_STOP_S', -1.0)
    monkeypatch.setattr(
        wave.remote,
        'probe',
        lambda entry, mode='probe': {
            'BOXID': entry['id'],
            'JOB': 'stage',
            'ALIVE': '0' if mode == 'stop' else '1',
            'AGE': '3',
        },
    )
    monkeypatch.setattr(wave.time, 'sleep', lambda s: None)
    with pytest.raises(RuntimeError, match='the driver stopped it on the box'):
        wave.wait(dict(ENTRY), 'stage', timeout_s=10**9)


def test_the_olmo_stages_run_their_checkpoints_in_one_online_stage(box, monkeypatch, tmp_path):
    """olmo_format then olmo_steer on one box: each names its checkpoints and formats, stays online after an earlier
    stage, never marks the box's model as loaded, gets no key or token, and is watched for twice its plan."""
    from stakes_score.behavior.chat import steer_stages

    gone, waits, commands = [], [], []
    monkeypatch.setattr(wave, 'tear_down', lambda entry: gone.append(entry['id']) or True)
    monkeypatch.setattr(wave, 'committed', lambda path: True)
    monkeypatch.setattr(steer_stages, 'plan', lambda study, slugs, **f: {'box_h': SimpleNamespace(sum=lambda: 7.0)})
    fake = box([0, 0, 0])
    watched = wave.wait
    monkeypatch.setattr(
        wave, 'wait', lambda entry, name, timeout_s=None: waits.append(timeout_s) or watched(entry, name)
    )
    slugs = ['Olmo-3-1125-32B', 'Olmo-3-32B-Think']
    words = ['runpod', 'pod1', 'setup_light', 'olmo_format', 'olmo_steer', '--olmo-models', *slugs]
    assert wave.main(words) == 1 and not fake.started  # refused without --teardown
    formats = ['--olmo-format', 'fewshot', '--olmo-think-format', 'chat_closed']
    assert wave.main([*words, *formats, '--teardown']) == 0 and gone == ['pod1'] and not fake.loaded
    commands = [started[4:] for started in fake.started[1:]]
    run = ['env', 'USE_HUB_KERNELS=NO', 'python', 'olmo_stage_steer.py']
    assert commands[0] == [*run, 'format', '--delete-weights', '--models', *slugs]
    assert commands[1] == [
        *run, 'steer', '--delete-weights', '--models', *slugs, '--format', 'fewshot', '--think-format', 'chat_closed',
    ]  # fmt: skip
    assert not any('TOKEN' in w or 'KEY' in w for command in commands for w in command)
    assert waits[1:] == [max(wave.STEP_TIMEOUT_S, 14 * 3600)] * 2
    assert set(wave.OLMO_STEPS) <= wave.FIT_VERSIONS


def test_the_olmo_stages_are_refused_before_the_box_is_touched(box, monkeypatch, capsys):
    monkeypatch.setattr(wave, 'tear_down', lambda entry: True)
    fake = box([0])
    base = ['runpod', 'pod1', 'olmo_steer', '--teardown', '--olmo-models']
    assert wave.main([*base, 'Qwen3.8-27B']) == 1 and 'not among' in capsys.readouterr().out
    monkeypatch.setattr(wave, 'committed', lambda path: path.endswith('/Olmo-3-1125-32B.npz'))
    assert wave.main([*base, 'Olmo-3-1125-32B', 'Olmo-3-32B-Think']) == 1
    said = capsys.readouterr().out
    assert "no directions of ['Olmo-3-32B-Think']" in said and not fake.started
    assert wave.main([*base, 'Olmo-3-1125-32B', '--olmo-format', 'chat_closed']) == 1 and not fake.started


def test_committed_reads_the_commit():
    assert wave.committed('scripts/box/wave.py') and not wave.committed('data/no-such-file')


def test_the_stated_preference_stage_needs_the_teardown_and_the_sample_in_the_commit(box, monkeypatch, capsys):
    fake = box([0], loaded=True)
    destroyed = []
    monkeypatch.setattr(wave, 'tear_down', lambda entry: destroyed.append(entry['id']) or True)
    assert wave.main(['runpod', 'pod1', 'stated_preference']) == 1
    assert 'need --teardown' in capsys.readouterr().out
    monkeypatch.setattr(wave, 'committed', lambda path: False)
    assert wave.main(['runpod', 'pod1', 'stated_preference', '--teardown']) == 1
    assert 'data/stated_preference/model/sample.csv' in capsys.readouterr().out
    assert fake.started == [] and destroyed == []
    monkeypatch.setattr(wave, 'committed', lambda path: True)
    assert wave.main(['runpod', 'pod1', 'stated_preference', '--teardown']) == 0
    assert fake.started[0][-5:] == ['python', 'stated_preference.py', 'ask', '--model', 'org/model']
    assert destroyed == ['pod1'] and 'stated_preference' in wave.FIT_VERSIONS


def test_steer_skip_joins_the_skip_list_and_leaves_the_words_after_it():
    words = ['--size', '0.1', '--skip', 'a:x', 'b:x', '--directions', 'readout', 'random']
    assert wave.with_skips(words, ['b:x', 'c:x']) == [
        *('--size', '0.1', '--skip', 'a:x', 'b:x', 'c:x'),
        *('--directions', 'readout', 'random'),
    ]
    assert wave.with_skips(['--directions', 'readout'], ['c:x']) == ['--directions', 'readout', '--skip', 'c:x']


def test_a_steer_model_given_as_a_slug_gets_the_packages_of_its_fit():
    assert wave.full_name('Qwen4-35B-A3B') == 'Qwen/Qwen4-35B-A3B' in wave.FIT_TORCH
    assert wave.full_name('org/model') == 'org/model'
