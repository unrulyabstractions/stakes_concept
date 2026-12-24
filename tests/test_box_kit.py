"""The box kit without a box: the registry, the guard's progress answer, the providers' fakes, the dry runs."""

import functools
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.box_env import FAKES, ROOT, VAST_KEY, box, calls, make_env, progress, register


@pytest.fixture
def env(tmp_path):
    vast = [
        {
            'id': 66000000 + i,
            'label': f'other-{i}',
            'public_ipaddr': '10.0.0.1',
            'ports': {'22/tcp': [{'HostPort': '40000'}]},
        }
        for i in range(60)
    ]
    return make_env(
        tmp_path,
        {
            'runpod': [{'id': 'podA', 'name': 'console-pod', 'ip': '10.0.0.2', 'port': 41000}],
            'vast': vast,
            'offers': [{'id': 777, 'gpu_name': 'H100', 'gpu_ram': 81559, 'dph_total': 2.1}],
        },
    )


@pytest.fixture
def in_env(env, monkeypatch):
    """The fakes for calls made in this process."""
    from scripts.box import providers

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(providers, 'VAST_ACCOUNTS', Path(env['HOME']) / '.config/vastai/accounts.json')
    monkeypatch.setattr(providers, 'gone', functools.partial(providers.gone, wait_s=0))
    return providers


def test_every_box_outside_the_registry_is_unknown(env):
    assert progress(env, 'vast', '66119177') == 'unknown'  # no registry at all
    register(env, provider='runpod', id='podA', label='console-pod', host='127.0.0.1', port=1)
    assert progress(env, 'vast', '66000003') == 'unknown'  # another project's box on the same account
    assert progress(env, 'runpod', 'podB') == 'unknown'
    assert progress(env, 'vast', 'podA') == 'unknown'  # same id, other provider
    assert progress(env, 'gcp', '1') == 'unknown'
    assert progress(env, 'runpod', '') == 'unknown'


def test_our_box_is_claimed_even_when_it_cannot_be_reached(env):
    register(env, provider='runpod', id='podA', label='console-pod', host='127.0.0.1', port=1)
    register(env, provider='vast', id='90001', label='stakes-x', host=None, port=None)
    assert progress(env, 'runpod', 'podA') == 'unreachable ssh to 127.0.0.1:1'
    assert progress(env, 'vast', '90001') == 'unreachable no ssh endpoint recorded yet'


def test_a_destroyed_entry_is_no_longer_claimed(env):
    register(env, provider='runpod', id='podA', label='console-pod', host='127.0.0.1', port=1, destroyed=True)
    assert progress(env, 'runpod', 'podA') == 'unknown'


def test_a_broken_registry_claims_only_the_ids_it_names(env):
    path = Path(env['STAKES_BOX_DIR']) / 'registry.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"boxes": [{"provider": "runpod", "id": "podA"}')  # truncated
    assert progress(env, 'runpod', 'podA').startswith('unreachable registry:')
    assert progress(env, 'vast', '66000003') == 'unknown'


def test_the_vast_listing_reads_every_page_with_the_spar_key(in_env, tmp_path):
    rows = in_env.listing('vast')
    assert len(rows) == 60 and '66000059' in rows
    made = calls(tmp_path)
    assert len(made) == 3 and all(c['key_set'] for c in made)
    assert not any(VAST_KEY in arg for c in made for arg in c['args'])  # the key never goes on a command line
    with pytest.raises(in_env.ProviderError, match="account 'personal'"):
        in_env.listing('vast', account='personal')  # its key file is missing


def test_a_short_listing_is_never_complete(in_env, env, tmp_path, monkeypatch):
    fake = (FAKES / 'vastai').read_text().replace("'total_instances': len(rows)", "'total_instances': len(rows) + 1")
    (tmp_path / 'bin').mkdir()
    (tmp_path / 'bin' / 'vastai').write_text(fake)
    (tmp_path / 'bin' / 'vastai').chmod(0o755)
    monkeypatch.setenv('PATH', f'{tmp_path / "bin"}:{env["PATH"]}')
    with pytest.raises(in_env.ProviderError, match='60 of 61'):
        in_env.listing('vast')
    assert not in_env.gone('vast', '1', polls=4)  # a failed listing never reads as gone


def test_destroy_sends_yes_and_gone_needs_two_listings(in_env, tmp_path):
    in_env.destroy('vast', '66000007')
    assert ['destroy', 'instance', '66000007', '-y'] in [c['args'] for c in calls(tmp_path)]
    assert in_env.gone('vast', '66000007', polls=3)
    assert not in_env.gone('vast', '66000008', polls=3)
    in_env.destroy('runpod', 'podA')
    assert in_env.gone('runpod', 'podA', polls=3)


def test_the_fake_vastai_aborts_a_destroy_without_yes(env):
    """The trap the kit encodes: without -y, vastai aborts and still exits 0."""
    out = subprocess.run(
        ['vastai', 'destroy', 'instance', '66000001'], env={**env, 'VAST_API_KEY': 'k'}, capture_output=True, text=True
    )
    assert out.returncode == 0 and 'aborted' in out.stdout
    assert '66000001' in [str(r['id']) for r in json.loads(Path(env['FAKE_CLOUD']).read_text())['vast']]


def test_create_dry_run_sends_nothing_and_passes_no_key(env, tmp_path):
    key = str(Path(env['HOME']) / 'id')
    args = [
        'create',
        'runpod',
        'allenai/Olmo-3.1-32B-Instruct',
        '--gpu',
        'NVIDIA H100 80GB HBM3',
        '--dry-run',
        '--key',
        key,
    ]
    out = box(env, *args)
    assert out.returncode != 0 and 'id.pub' in out.stderr  # no public key: nothing to send
    Path(key + '.pub').write_text('ssh-ed25519 AAAAtest test\n')
    out = box(env, *args)
    assert out.returncode == 0, out.stderr
    assert 'runpodctl pod create --name stakes-olmo-3-1-32b-instruct-' in out.stdout
    assert '--ports 22/tcp' in out.stdout and 'PUBLIC_KEY' in out.stdout and 'HF_HOME' in out.stdout
    for word in ('API_KEY', 'TOKEN', 'SECRET'):
        assert word not in out.stdout
    out = box(env, 'create', 'vast', 'allenai/Olmo-3.1-32B-Instruct', '--dry-run', '--key', key)
    assert out.returncode == 0, out.stderr
    assert 'vastai create instance 777' in out.stdout and '--direct' in out.stdout
    assert [c['args'][:2] for c in calls(tmp_path)] == [['search', 'offers']]  # only the read ran
    out = box(env, 'create', 'vast', 'allenai/Olmo-3.1-32B-Instruct', '--offer', '777', '--dry-run', '--key', key)
    assert out.returncode == 0 and 'vastai create instance 777' in out.stdout
    out = box(env, 'create', 'vast', 'allenai/Olmo-3.1-32B-Instruct', '--offer', '778', '--dry-run', '--key', key)
    assert out.returncode != 0 and 'offer 778 is gone' in out.stderr
    assert not (Path(env['STAKES_BOX_DIR']) / 'registry.json').exists()


def test_create_refuses_while_the_guard_is_not_ready(env, tmp_path):
    key = str(Path(env['HOME']) / 'id')
    Path(key + '.pub').write_text('ssh-ed25519 AAAAtest test\n')
    env['FAKE_GUARD'] = 'the guard does not watch this checkout'
    out = box(env, 'create', 'runpod', 'm/x', '--gpu', 'g', '--key', key)
    assert out.returncode != 0 and 'does not watch' in out.stderr
    assert calls(tmp_path) == []


def test_create_registers_the_id_before_waiting(env, tmp_path):
    """A box whose ssh never comes up stays registered, so the guard sees it."""
    key = str(Path(env['HOME']) / 'id')
    Path(key + '.pub').write_text('ssh-ed25519 AAAAtest test\n')
    state = json.loads((tmp_path / 'cloud.json').read_text())
    state['new_pod'] = {'ip': '127.0.0.1', 'port': None}
    (tmp_path / 'cloud.json').write_text(json.dumps(state))
    code = 'import sys; from scripts.box import __main__ as k; k.SSH_WAIT_S = 0; k.main(sys.argv[1:])'
    out = subprocess.run(
        [sys.executable, '-c', code, 'create', 'runpod', 'm/x', '--gpu', 'g', '--key', key],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0 and 'registered but took no ssh' in out.stderr
    boxes = json.loads((Path(env['STAKES_BOX_DIR']) / 'registry.json').read_text())['boxes']
    assert [(b['provider'], b['id'], b['destroyed']) for b in boxes] == [('runpod', 'pod2', False)]
    assert progress(env, 'runpod', 'pod2') == 'unreachable no ssh endpoint recorded yet'


def test_teardown_refuses_a_box_that_is_not_ours(env, tmp_path):
    out = box(env, 'vast', '66000003', module='scripts.box.teardown')
    assert out.returncode == 1 and 'not ours' in out.stdout
    assert calls(tmp_path) == [] and not (Path(env['STAKES_BOX_DIR']) / 'vast-66000003').exists()
    out = subprocess.run(
        [str(ROOT / '.claude' / 'box_teardown.sh'), 'vast', '66000003'],
        env=env,
        cwd='/',
        capture_output=True,
        text=True,
    )
    assert out.returncode == 1 and calls(tmp_path) == []


def test_the_teardown_sees_only_copies_into_its_own_capture():
    from pathlib import Path

    from scripts.box.teardown import copies_into

    listing = (
        '  11 rsync -a -e ssh root@h:/workspace/ /o/vast-1/files/workspace/\n'
        '  12 /usr/bin/rsync -a root@h:/root/ /o/vast-1/files/root/\n'
        '  13 rsync -a root@h:/workspace/ /o/vast-12/files/workspace/\n'
        '  14 ssh root@h /o/vast-1/files/workspace/\n'
    )
    assert copies_into(Path('/o/vast-1/files'), listing) == [11, 12]
    assert copies_into(Path('/o/vast-2/files'), listing) == []


def test_the_exemptions_and_the_rsync_excludes_agree():
    from scripts.box.teardown import exempt, rsync_excludes

    assert exempt('/workspace/hf/hub/models--x/blobs/abc')
    assert exempt('/workspace/venv/bin/python') and exempt('/root/.cache/pip/x')
    assert exempt('/workspace/vllm/lib/python3.12/site-packages/vllm/a.py')
    assert exempt('/workspace/.cache/uv/archive-v0/x/a.py') and exempt('/workspace/.cache/pip/http-v2/0/a')
    assert exempt('/workspace/stakes/.git/objects/ab') and exempt('/workspace/stakes/x/__pycache__/a.pyc')
    assert exempt('/workspace/stage/repo.bundle') and exempt('/root/ports.log')
    for kept in (
        '/workspace/stakes/out/qwen/activations/training/tasks.pt',
        '/workspace/stage/stage.log',
        '/root/box_id',
        '/workspace/hfx/a',
        '/workspace/stage/repo.bundle.txt',
        '/root/.cache2/a',
        '/workspace/.cache/other/a',
        '/workspace/stakes/out/vllm/a',
        '/workspace/vllm.log',
        '/root/ports.log.1',
        '/workspace/ports.log',
        '/root/x/ports.log',
    ):
        assert not exempt(kept), kept
    assert rsync_excludes('/workspace') == [
        '--exclude=/hf/',
        '--exclude=/venv/',
        '--exclude=/vllm/',
        '--exclude=/.cache/uv/',
        '--exclude=/.cache/pip/',
        '--exclude=/stage/repo.bundle',
        '--exclude=.git',
        '--exclude=__pycache__',
    ]
    assert rsync_excludes('/root') == [
        '--exclude=/.cache/',
        '--exclude=/ports.log',
        '--exclude=.git',
        '--exclude=__pycache__',
    ]


def test_the_adapters_are_executable_and_list_both_providers():
    assert os.access(ROOT / '.claude' / 'box_progress.sh', os.X_OK)
    assert os.access(ROOT / '.claude' / 'box_teardown.sh', os.X_OK)
    assert (ROOT / '.claude' / 'box_providers').read_text().split() == ['runpod', 'vast']


def test_no_key_variable_is_named_in_what_goes_to_a_box():
    for script in (ROOT / 'scripts' / 'box' / 'remote').glob('*.sh'):
        text = script.read_text()
        for word in ('HF_TOKEN', 'OPENROUTER', 'ANTHROPIC', 'OPENAI', 'VAST_API_KEY'):
            assert word not in text, (script.name, word)
    assert 'env -i' in (ROOT / 'scripts' / 'box' / 'remote' / 'job.sh').read_text()


def test_progress_lines_are_written_only_when_asked(tmp_path, monkeypatch):
    from stakes_score import progress as recorder

    monkeypatch.delenv('STAKES_PROGRESS_FILE', raising=False)
    recorder.record(prompts=8)
    path = tmp_path / 'progress.tsv'
    monkeypatch.setenv('STAKES_PROGRESS_FILE', str(path))
    recorder.record(prompts=8)
    recorder.record(tokens=120)
    lines = [line.split('\t') for line in path.read_text().splitlines()]
    assert not (tmp_path / 'unset').exists()
    assert [(p, t) for _, p, t in lines] == [('8', '0'), ('0', '120')]


def test_runpod_create_command_takes_the_cloud_type():
    """The RunPod create call rents on Community Cloud unless told SECURE."""
    from scripts.box import providers

    for cloud, want in ((None, 'COMMUNITY'), ('SECURE', 'SECURE')):
        extra = {} if cloud is None else {'cloud': cloud}
        args = providers.create_command('runpod', 'label', 'image', 250, 'ssh-ed25519 AAAA', 'gpu', **extra)
        assert args[args.index('--cloud-type') + 1] == want


def test_create_rents_the_asked_number_of_gpus(env, tmp_path):
    key = str(Path(env['HOME']) / 'id')
    Path(key + '.pub').write_text('ssh-ed25519 AAAAtest test\n')
    model = 'google/gemma-4-31B-it'  # Llama 3.3 70B is refused one GPU: see the test below
    for extra, gpus in (([], 1), (['--gpus', '2'], 2)):
        out = box(env, 'create', 'vast', model, '--dry-run', '--key', key, *extra)
        assert out.returncode == 0, out.stderr
        query = calls(tmp_path)[-1]['args'][2]
        assert query.startswith(f'num_gpus={gpus} gpu_ram>=80 disk_space>=400 ') and '--disk 400' in out.stdout
        out = box(env, 'create', 'runpod', model, '--gpu', 'g', '--dry-run', '--key', key, *extra)
        assert f'--gpu-count {gpus} ' in out.stdout


def test_setup_checks_the_gpus_of_a_multi_gpu_box(env, tmp_path):
    """The registry entry's GPU count reaches setup.sh, which stops on a box that shows fewer."""
    key = str(Path(env['HOME']) / 'id')
    out = box(env, 'adopt', 'runpod', 'podA', '--gpus', '2', '--key', key, '--dry-run')
    assert "'gpus': 2" in out.stdout, out.stderr
    tools = tmp_path / 'tools'
    tools.mkdir()
    (tools / 'nvidia-smi').write_text('#!/bin/sh\necho "GPU 0: x"\n')
    (tools / 'nvidia-smi').chmod(0o755)
    out = subprocess.run(
        ['bash', str(ROOT / 'scripts/box/remote/setup.sh'), 'abc', '', '2'],
        capture_output=True,
        text=True,
        env={**env, 'PATH': f'{tools}:{env["PATH"]}', 'STAKES_PROGRESS_FILE': str(tmp_path / 'p.tsv')},
    )
    assert out.returncode == 1 and 'not 2' in out.stdout and not (tmp_path / 'p.tsv').exists()


def test_gpu_copies_fails_when_one_direction_corrupts(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location('gpu_copies', ROOT / 'scripts/box/remote/gpu_copies.py')
    gpu_copies = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu_copies)
    monkeypatch.setattr(gpu_copies.torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(gpu_copies, 'wrong', lambda a, b, size, dtype: 0)
    assert gpu_copies.main() == 0
    monkeypatch.setattr(gpu_copies, 'wrong', lambda a, b, size, dtype: size if a == 'cuda:1' else 0)
    assert gpu_copies.main() == 1
    assert 'from cuda:1 to cuda:0' in capsys.readouterr().out


def test_place_links_a_proven_capture_and_refuses_a_clash(env, tmp_path):
    box_dir = Path(env['STAKES_BOX_DIR']) / 'runpod-podA'
    src = box_dir / 'files' / 'workspace' / 'stakes' / 'out' / 'sites' / 'olmo' / 'activations'
    src.mkdir(parents=True)
    (src / 'tasks.pt').write_bytes(b'cache')
    to = tmp_path / 'here_out'
    out = box(env, 'place', 'runpod', 'podA', '--to', str(to))
    assert out.returncode != 0 and 'no proven capture' in out.stderr  # no proof file yet
    (box_dir / 'proof_1.tsv').write_text('remote_bytes\n')
    out = box(env, 'place', 'runpod', 'podA', '--to', str(to))
    assert out.returncode == 0, out.stderr
    placed = to / 'sites' / 'olmo' / 'activations' / 'tasks.pt'
    assert placed.read_bytes() == b'cache' and os.path.samefile(placed, src / 'tasks.pt')
    assert box(env, 'place', 'runpod', 'podA', '--to', str(to)).returncode == 0  # again: nothing to do
    placed.unlink()
    placed.write_bytes(b'other')
    (src / 'new.pt').write_bytes(b'n')
    out = box(env, 'place', 'runpod', 'podA', '--to', str(to))
    assert out.returncode != 0 and '1 files differ' in out.stderr
    assert placed.read_bytes() == b'other' and not (placed.parent / 'new.pt').exists()


def test_create_moves_past_an_offer_that_is_gone(tmp_path, monkeypatch):
    """vast.ai answers no_such_ask when a listed offer went before the create: nothing was rented, so take the next."""
    from types import SimpleNamespace

    from scripts.box import __main__ as kit, providers, registry

    key = tmp_path / 'id'
    key.with_suffix('.pub').write_text('ssh-ed25519 AAAAtest test\n')
    offers, sent, added = ['1', '2', '3'], [], []
    monkeypatch.setattr(kit, 'guard_refusal', lambda provider: None)
    monkeypatch.setattr(
        providers, 'vast_offer', lambda *a: {'id': next(o for o in offers if o not in a[-1]), 'dph_total': 1}
    )

    def cli(provider, args, account=None):
        sent.append(args[2])
        if args[2] == '1':
            raise providers.ProviderError('vastai create printed nothing: no_such_ask  Instance type by id 1')
        return json.dumps({'new_contract': 99})

    monkeypatch.setattr(providers, 'cli', cli)
    monkeypatch.setattr(registry, 'add', lambda entry: added.append(entry) or entry)
    monkeypatch.setattr(kit, 'wait_for_ssh', lambda entry: {**entry, 'host': 'h', 'port': 1})
    a = SimpleNamespace(
        provider='vast',
        model='m/x',
        key=str(key),
        disk_gb=400,
        min_gpu_gb=80,
        account='spar',
        gpus=1,
        offer=None,
        gpu=None,
        image='i',
        cloud='COMMUNITY',
        dry_run=False,
    )
    kit.create(a)
    assert sent == ['1', '2'] and [e['id'] for e in added] == ['99']

    def fails(provider, args, account=None):
        raise providers.ProviderError('quota exceeded')

    monkeypatch.setattr(providers, 'cli', fails)  # any other error stops at once
    with pytest.raises(providers.ProviderError):
        kit.create(a)


@pytest.mark.parametrize(
    'provider,gpus,min_gpu_gb,gpu,refused',
    [
        ('vast', 1, 80, None, True),
        ('vast', 1, 141, None, True),
        ('vast', 2, 80, None, False),
        ('runpod', 1, 80, 'NVIDIA A100-SXM4-80GB', True),
        ('runpod', 2, 80, 'NVIDIA A100-SXM4-80GB', False),
        ('runpod', 2, 80, 'NVIDIA H100 80GB HBM3', False),
        ('runpod', 1, 80, 'NVIDIA H200', True),
        ('runpod', 2, 80, 'NVIDIA H200', False),
        ('runpod', 2, 80, 'NVIDIA RTX A6000', True),
        ('runpod', 4, 80, 'NVIDIA GeForce RTX 4090', True),
    ],
)
def test_llama_70b_gets_no_box_with_too_little_gpu_memory(monkeypatch, provider, gpus, min_gpu_gb, gpu, refused):
    """141 GB of bf16 weights: one card of 80 or 141 GB, or a RunPod GPU of unknown memory, is refused before anything
    is asked of the provider."""
    from types import SimpleNamespace

    from scripts.box import __main__ as kit

    asked = []
    monkeypatch.setattr(kit, 'guard_refusal', lambda provider: asked.append(provider) or 'stop here')
    a = SimpleNamespace(
        provider=provider,
        model='unsloth/Llama-3.3-70B-Instruct',
        gpus=gpus,
        min_gpu_gb=min_gpu_gb,
        gpu=gpu,
        dry_run=False,
    )
    with pytest.raises(SystemExit, match='160 GB' if refused else 'stop here'):
        kit.create(a)
    assert asked == ([] if refused else [provider])


def test_place_refuses_a_proof_that_lists_missing_files(env, tmp_path):
    box_dir = Path(env['STAKES_BOX_DIR']) / 'runpod-podA'
    out_dir = box_dir / 'files' / 'workspace' / 'stakes' / 'out'
    out_dir.mkdir(parents=True)
    (out_dir / 'a.csv').write_text('x')
    head = 'remote_bytes\tremote_path\tclass\tlocal_bytes\n'
    (box_dir / 'proof_1.tsv').write_text(head + '1\t/workspace/stakes/out/b.csv\tMISSING\t\n')
    got = box(env, 'place', 'runpod', 'podA', '--to', str(tmp_path / 'to'))
    assert got.returncode != 0 and 'no proven capture' in got.stderr
    (box_dir / 'proof_2.tsv').write_text(head + '1\t/workspace/stakes/out/a.csv\tcaptured\t1\n')
    assert box(env, 'place', 'runpod', 'podA', '--to', str(tmp_path / 'to')).returncode == 0


def test_a_failed_sweep_leaves_no_proof_file(tmp_path, monkeypatch):
    from scripts.box import teardown

    down = teardown.Teardown.__new__(teardown.Teardown)
    down.entry, down.files, down.box_dir, down.stamp = {}, tmp_path / 'files', tmp_path, 's'
    down.say = lambda text: None
    down.files.mkdir()
    (down.files / 'a').write_text('1')
    monkeypatch.setattr(teardown, 'exempt', lambda path: False)
    monkeypatch.setattr(teardown.remote, 'sweep', lambda entry: [(1, '/a'), (1, '/b')])
    with pytest.raises(teardown.Refused, match='1 files lack'):
        down.prove()
    assert not list(tmp_path.glob('proof_*')) and (tmp_path / 'unproven_s.tsv').is_file()
    (down.files / 'b').write_text('2')
    assert down.prove() == tmp_path / 'proof_s.tsv'


def test_a_box_that_names_another_id_ends_the_wait_at_once(monkeypatch):
    from scripts.box import __main__ as kit

    reply = subprocess.CompletedProcess([], 0, b'BOXCLAIM other pod9\n', b'')
    monkeypatch.setattr(kit.remote, 'run', lambda *a, **k: reply)
    monkeypatch.setattr(kit.providers, 'endpoint', lambda *a: ('h', 1))
    monkeypatch.setattr(kit.registry, 'update', lambda *a, **k: {'id': 'pod1', 'host': 'h', 'port': 1})
    monkeypatch.setattr(kit.time, 'sleep', lambda s: pytest.fail('it must not wait'))
    with pytest.raises(kit.OtherBox, match='pod9'):
        kit.wait_for_ssh({'provider': 'runpod', 'id': 'pod1'})
