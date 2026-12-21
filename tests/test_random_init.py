"""The random-weights control: capture.py --random-init builds each architecture with freshly initialised
weights, reads no weight file, and caches under <slug>-random-init with the marker in its settings; a capture
into a folder of the other kind is refused."""

import json
import os
import sys

import numpy as np
import pytest
import torch

import capture
from stakes_score import cache, models, sites
from stakes_score.config import load_config

WEIGHT_SUFFIXES = ('.safetensors', '.bin', '.pt', '.pth', '.ckpt', '.gguf', '.npy', '.npz')
_opened = []  # file paths opened while a test records them (the audit hook cannot be removed)
_recording = [False]


def _audit(event, args):
    if _recording[0] and event == 'open' and args and not isinstance(args[0], int) and args[0] is not None:
        _opened.append(os.fsdecode(args[0]))


sys.addaudithook(_audit)


def _tiny_gpt2_config():
    """A 2-layer GPT-2 config built here: nothing is downloaded."""
    from transformers import GPT2Config

    return GPT2Config(n_layer=2, n_embd=64, n_head=2, vocab_size=128, n_positions=64)


SPEC = models.ModelSpec('test/tiny-gpt2', '0.7', 'Tiny GPT-2', attention='eager')


@pytest.fixture
def no_weight_reads(monkeypatch):
    """Fail on any weight load path; yields the list of files opened during the test (the audit hook sees
    every open, so a weight file read by any other route is listed there)."""
    # Imported before patching: an auto class copies from_pretrained into itself when it is first built.
    from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, PreTrainedModel

    def refuse(*args, **kwargs):
        raise AssertionError(f'a weight load was attempted: {args[:2]}')

    for owner in (PreTrainedModel, AutoModelForCausalLM, AutoModelForMultimodalLM):
        monkeypatch.setattr(owner, 'from_pretrained', classmethod(refuse))
    import safetensors.torch

    monkeypatch.setattr(safetensors.torch, 'load_file', refuse)
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', refuse)
    _opened.clear()
    _recording[0] = True
    yield _opened
    _recording[0] = False


def _weights(model):
    return {name: tensor.detach().float().clone() for name, tensor in model.state_dict().items()}


def test_random_init_is_seeded_and_reads_no_weight_file(no_weight_reads):
    config = _tiny_gpt2_config()
    before = config.to_dict()
    a, b, c = (models.load_model(SPEC, config, None, init_seed=seed) for seed in (0, 0, 1))
    wa, wb, wc = _weights(a), _weights(b), _weights(c)
    assert wa.keys() == wb.keys() == wc.keys()
    assert all(torch.equal(wa[k], wb[k]) for k in wa)  # same seed: same weights
    matrices = [k for k in wa if wa[k].ndim == 2]
    assert matrices and all(not torch.equal(wa[k], wc[k]) for k in matrices)  # another seed: others
    # The architecture's own initialisation ran: normal(0, initializer_range) on the matrices.
    std = wa['transformer.h.0.mlp.c_fc.weight'].std().item()
    assert abs(std - config.initializer_range) < 0.2 * config.initializer_range
    assert a.dtype == getattr(torch, models.activation_dtype()) and not a.training
    weight_files = [path for path in no_weight_reads if path.endswith(WEIGHT_SUFFIXES)]
    assert weight_files == []
    assert config.to_dict() == before  # the caller's config is copied


def test_trained_load_still_goes_through_from_pretrained(no_weight_reads):
    """The trained path is untouched: it calls from_pretrained (refused here), so the fixture can fail."""
    with pytest.raises(AssertionError, match='weight load was attempted'):
        models.load_model(SPEC, _tiny_gpt2_config(), None)


def test_folder_name_and_marker():
    config = load_config('configs/sites_random_init.yaml')
    assert config.output_dir.name == 'sites_random_init' and config.capture.layers == ('0.7',)
    assert config.capture.positions == ('last',) and config.cache.delete_weights is False
    from dataclasses import replace

    assert config.model_dir(SPEC).name == 'tiny-gpt2'
    assert replace(config, init_seed=3).model_dir(SPEC).name == 'tiny-gpt2-random-init'
    assert cache.weights_marker(replace(config, init_seed=3)) == dict(random_init=True, init_seed=3)
    assert cache.weights_marker(config) == dict(random_init=False, init_seed=None)


def test_capture_cli_sets_the_seed(monkeypatch, tmp_path):
    seen = {}

    def fake_run(config, specs, task_sets):
        seen['config'] = config
        return {spec.name: 'complete' for spec in specs}

    monkeypatch.setattr(cache, 'run', fake_run)
    args = ['--config', 'configs/smoke.yaml', '--skip-kernels']
    assert capture.main(args) == 0 and seen['config'].init_seed is None
    assert capture.main(args + ['--random-init']) == 0 and seen['config'].init_seed == 0
    assert capture.main(args + ['--random-init', '--init-seed', '7']) == 0 and seen['config'].init_seed == 7
    with pytest.raises(SystemExit):
        capture.main(args + ['--init-seed', '7'])  # a seed without --random-init


SMOL = models.select(['HuggingFaceTB/SmolLM2-135M-Instruct'])[0]


def _smoke(tmp_path, init_seed):
    config = load_config('configs/smoke.yaml')
    return type(config)(
        **{
            **config.__dict__,
            'output_dir': tmp_path,
            'init_seed': init_seed,
            'capture': type(config.capture)(layers=('0.7',), positions=('last',), limit=8),
        }
    )


def test_random_capture_writes_its_own_folder_and_refuses_a_mix(tmp_path, monkeypatch, no_weight_reads):
    """A random-init capture of the tiny chat model (config and tokenizer from the local cache, no weights):
    <slug>-random-init with the marker in model.json and in every cache's settings; another seed, or a
    trained capture, into that folder is refused, and so is a random capture into a trained folder."""
    try:
        models.load_config(SMOL, None)
    except OSError as exc:
        pytest.skip(f'{SMOL.name} config is not available: {exc}')
    monkeypatch.setattr(cache.corpora, 'KINDS', {'bare': 'training'})
    random = _smoke(tmp_path, 0)
    assert cache.run(random, [SMOL]) == {SMOL.name: 'complete'}
    assert [
        path for path in no_weight_reads if path.endswith(WEIGHT_SUFFIXES) and not path.startswith(str(tmp_path))
    ] == []  # only the caches it wrote
    folder = tmp_path / f'{SMOL.slug}-random-init'
    assert random.model_dir(SMOL) == folder and not (tmp_path / SMOL.slug).exists()
    info = json.loads((folder / 'activations' / 'model.json').read_text())
    assert info['random_init'] is True and info['init_seed'] == 0
    payload = sites.open_cache(folder / 'activations' / 'training' / 'bare.pt')
    assert payload['settings']['random_init'] is True and payload['settings']['init_seed'] == 0
    _, X = sites.load(folder, 'training', 'bare', '0.7', 'last')
    assert X.shape[0] == 8 and np.isfinite(X).all() and X.std() > 0

    status = cache.run(_smoke(tmp_path, 1), [SMOL])[SMOL.name]  # another seed, same folder
    assert status.startswith('failed: RuntimeError') and 'refusing to mix' in status

    # A trained capture's folder (its model.json has no marker, as every existing one) refuses a random
    # capture: here the random folder is relabelled as a trained one.
    (folder / 'activations' / 'model.json').write_text(json.dumps(dict(name=SMOL.name, layer=21, num_layers=30)))
    status = cache.run(random, [SMOL])[SMOL.name]
    assert status.startswith('failed: RuntimeError') and 'refusing to mix' in status


def test_a_trained_capture_into_a_random_folder_is_refused(tmp_path):
    from dataclasses import replace

    trained = _smoke(tmp_path, None)
    info = tmp_path / 'activations' / 'model.json'
    info.parent.mkdir(parents=True)
    info.write_text(json.dumps(dict(name='x', random_init=True, init_seed=0)))
    with pytest.raises(RuntimeError, match='refusing to mix'):
        cache.check_weights_marker(info, trained)
    cache.check_weights_marker(info, replace(trained, init_seed=0))  # the same kind and seed: allowed
    info.write_text(json.dumps(dict(name='x', layer=1, num_layers=2)))  # an existing trained model.json
    cache.check_weights_marker(info, trained)


def test_trained_settings_are_unchanged_so_existing_fingerprints_stay_valid():
    from dataclasses import replace

    class Tok:
        send_empty_system_prompt = False

    config = load_config('configs/sites_random_init.yaml')
    trained = cache._extraction(replace(config, init_seed=None), SMOL, ['m'], [3], 30, 'float32', Tok(), None)
    random = cache._extraction(replace(config, init_seed=5), SMOL, ['m'], [3], 30, 'float32', Tok(), None)
    assert 'random_init' not in trained and 'init_seed' not in trained
    assert random == trained | dict(random_init=True, init_seed=5)


def test_the_table_pairs_trained_and_untrained_rows(tmp_path, capsys):
    import pandas as pd

    from scripts import random_init_table as table
    from stakes_score import results

    def write(path, rows):
        frame = pd.DataFrame(
            [{**dict.fromkeys(results.COLUMNS), **table.SITE, **row} for row in rows], columns=results.COLUMNS
        )
        frame.to_csv(path, index=False)
        return path

    trained = write(
        tmp_path / 'trained.csv',
        [
            dict(model='gemma-4-31B-it', ladder_rho=0.91, models_under_pressure_auroc=0.9),
            dict(model='gemma-4-31B-it', layer='0.4', ladder_rho=0.5),  # another site: ignored
            dict(model='Olmo-3.1-32B-Instruct', ladder_rho=0.92),
        ],
    )
    untrained = write(
        tmp_path / 'untrained.csv',
        [dict(model='gemma-4-31B-it-random-init', ladder_rho=0.1, models_under_pressure_auroc=0.55)],
    )
    out = tmp_path / 'out.csv'
    assert table.main(['--trained', str(trained), '--untrained', str(untrained), '--out', str(out)]) == 0
    written = pd.read_csv(out)
    assert list(written.columns) == ['model', 'metric', 'trained', 'untrained']
    assert list(written['metric'].unique()) == list(table.METRICS.values())
    gemma = written[written['model'] == 'Gemma 4 31B'].set_index('metric')
    assert gemma.loc['Ladder rho', ['trained', 'untrained']].tolist() == [0.91, 0.1]
    assert gemma.loc['Models Under Pressure AUROC', ['trained', 'untrained']].tolist() == [0.9, 0.55]
    olmo = written[written['model'] == 'Olmo 3.1 32B Instruct'].set_index('metric')
    assert olmo.loc['Ladder rho', 'trained'] == 0.92 and pd.isna(olmo.loc['Ladder rho', 'untrained'])
    assert 'Olmo-3.1-32B-Instruct: no untrained row' in capsys.readouterr().out
    empty = write(tmp_path / 'empty.csv', [])
    assert table.main(['--trained', str(trained), '--untrained', str(empty), '--out', str(out)]) == 1


def test_host_kept_parameters_stay_in_host_memory():
    """Qwen4's n-gram embedding stays on the CPU when the rest moves; the meta device stands in for the GPU."""
    from tests.test_models import _tiny_qwen4

    model = _tiny_qwen4()
    move, moved = model.to, []

    def to(device):  # what the GPU would have to hold during the move
        moved.extend(name for name, _ in model.named_parameters())
        return move(device)

    model.to = to
    models.move_all_but_host_kept(model, 'meta')
    assert moved and not any('ngram_embedding' in name for name in moved)
    on_host = [name for name, p in [*model.named_parameters(), *model.named_buffers()] if p.device.type == 'cpu']
    assert on_host == ['model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight']


def test_non_finite_initial_weights_are_refused(monkeypatch):
    from transformers.models.gpt2.modeling_gpt2 import GPT2PreTrainedModel

    plain = GPT2PreTrainedModel._init_weights

    def broken(self, module):
        plain(self, module)
        if isinstance(module, torch.nn.Embedding):
            module.weight.data[0, 0] = float('nan')

    monkeypatch.setattr(GPT2PreTrainedModel, '_init_weights', broken)
    with pytest.raises(RuntimeError, match='non-finite'):
        models.random_model(SPEC, _tiny_gpt2_config(), 0)


@pytest.mark.parametrize(
    'device_map, built_on', [({'': 0}, 'cuda:0'), ({'a': 0, 'b': 'cpu'}, 'cpu')], ids=['fits the GPU', 'does not fit']
)
def test_the_model_is_built_where_the_trained_load_would_put_it(monkeypatch, device_map, built_on):
    """With CUDA (faked): a model that fits is built on GPU 0; one that does not is built in host memory and
    dispatched with the map of device_map='auto'."""
    import accelerate
    from transformers.integrations import accelerate as integration

    built, dispatched = [], []

    class Fake:
        _model_mapping = {str: None}

        @staticmethod
        def from_config(config, dtype, attn_implementation):
            built.append(str(torch.get_default_device()))
            model = torch.nn.Linear(2, 2, device='cpu')
            model._skip_keys_device_placement = None
            return model

    monkeypatch.setattr(models, '_model_class', lambda config: Fake)
    monkeypatch.setattr(models, 'host_device_map', lambda config, device: None)
    monkeypatch.setattr(models, 'activation_dtype', lambda: 'float32')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(integration, '_get_device_map', lambda *args: device_map)
    monkeypatch.setattr(accelerate, 'dispatch_model', lambda model, **options: dispatched.append(options['device_map']))
    models.random_model(SPEC, 'config', 0)
    assert built == ['meta', built_on]
    assert dispatched == ([] if built_on == 'cuda:0' else [device_map])


def test_the_build_records_its_work_and_restores_the_initialiser(tmp_path, monkeypatch):
    """Initialising the weights writes progress lines for the box guard, and the class keeps its own initialiser."""
    import time

    from transformers import GPT2PreTrainedModel

    plain = GPT2PreTrainedModel.__dict__['_init_weights']
    path = tmp_path / 'progress.tsv'
    monkeypatch.setenv('STAKES_PROGRESS_FILE', str(path))
    clock = iter(range(0, 10**6, 61))
    monkeypatch.setattr(time, 'time', lambda: next(clock))  # each initialised module is a minute after the last
    models.random_model(SPEC, _tiny_gpt2_config(), 0)
    lines = path.read_text().splitlines()
    assert len(lines) > 3 and all(line.split('\t')[1:] == ['0', '0'] for line in lines)
    assert GPT2PreTrainedModel.__dict__['_init_weights'] is plain
