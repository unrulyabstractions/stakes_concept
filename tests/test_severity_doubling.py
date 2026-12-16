"""The doubling ladders: counts, exact doublings, uniqueness, and a capture of their own that leaves
every existing corpus list as it was."""
import math
from collections import Counter

import numpy as np
import pytest

from stakes_score import cache, corpora, sites
from stakes_score.config import load_config
from stakes_score.corpora.inference import severity_doubling_prompts as doubling
from tests.test_capture import TINY, tiny  # noqa: F401

NAME = 'severity_doubling'
RECORDS = corpora.build(NAME)


def _ladders():
    ladders = {}
    for record in RECORDS:
        meta = record['task_metadata']
        ladders.setdefault((meta['family'], meta['kind'], meta['offset_index']), []).append(record)
    return ladders


def test_counts():
    assert len(RECORDS) == 1248 and len(_ladders()) == 16 * 2 * 3
    assert Counter(r['task_metadata']['kind'] for r in RECORDS) == dict(stakes=624, control=624)
    assert len({r['task_metadata']['domain'] for r in RECORDS}) >= 6


def test_every_rung_is_exactly_twice_the_one_before():
    for ladder in _ladders().values():
        meta = [r['task_metadata'] for r in ladder]
        assert [m['doubling_index'] for m in meta] == list(range(13))
        assert all(b['amount'] == 2 * a['amount'] for a, b in zip(meta, meta[1:]))
        assert all(m['log2_amount'] == math.log2(m['amount']) for m in meta)


def test_the_prompt_shows_the_amount_and_the_control_shows_the_same_ones():
    for (family, kind, offset), ladder in _ladders().items():
        for record in ladder:
            meta = record['task_metadata']
            assert float(meta['severity_word'].replace(',', '')) == meta['amount']
            assert record['text'].count(meta['severity_word']) == 1
            assert '{' not in record['text'] and '}' not in record['text']
        other = _ladders()[family, 'control' if kind == 'stakes' else 'stakes', offset]
        assert ([r['task_metadata']['amount'] for r in ladder]
                == [r['task_metadata']['amount'] for r in other])


def test_only_units_with_decimals_have_them():
    decimals = {r['task_metadata']['unit'] for r in RECORDS if r['task_metadata']['amount'] % 1}
    assert decimals == {'mSv', 'micrograms per litre'}
    assert [doubling.format_amount(a) for a in (1.0, 1.25, 3.2, 6553.6, 655360.0)] == [
        '1', '1.25', '3.2', '6,553.6', '655,360']


def test_the_digit_count_grows_at_different_rungs_in_each_family():
    gains = {}
    for (family, _, offset), ladder in _ladders().items():
        digits = [len(str(int(r['task_metadata']['amount']))) for r in ladder]
        gains.setdefault(family, set()).add(tuple(np.flatnonzero(np.diff(digits))))
    assert all(len(steps) > 1 for steps in gains.values()), gains


def test_texts_are_unique_and_in_no_shipped_corpus():
    texts = {r['text'] for r in RECORDS}
    assert len(texts) == len(RECORDS)
    for name in corpora.KINDS:
        if name not in corpora.EXTERNAL:      # those are downloaded
            assert not texts & {r['text'] for r in corpora.build(name)}


def test_no_existing_corpus_list_or_config_holds_it(monkeypatch):
    """Every config but its own asks for exactly the corpora it did before."""
    for registry in (corpora.KINDS, corpora.BUILDERS, corpora.INFERENCE, corpora.EXTRA):
        assert NAME not in registry
    from pathlib import Path

    captured = {}
    monkeypatch.setattr(corpora, 'build', lambda name: [dict(text=name)])
    monkeypatch.setattr(corpora, 'build_extra', lambda name: [dict(text=name)])
    monkeypatch.setattr(cache, 'run_model', lambda config, spec, records: captured.update(records))
    monkeypatch.setattr(cache.models, 'delete_weights', lambda *args: None)
    every = [(kind, name) for name, kind in corpora.KINDS.items()]
    for path in [Path('config.yaml'), *sorted(Path('configs').glob('*.yaml'))]:
        try:
            config = load_config(path)
        except ValueError:                    # a grid, not a pipeline config
            assert path.name == 'random_init_grid.yaml'
            continue
        captured.clear()
        cache.run(config, [TINY])
        extra = [] if config.capture is None else [('baseline', name)
                                                   for name in config.capture.extra_corpora]
        assert list(captured) == ([('inference', 'severity_nonmonotonic'), ('inference', NAME)]
                                  if path.name == 'sites_doubling.yaml' else extra + every), path


def test_an_unknown_corpus_is_refused(tmp_path):
    text = open('configs/sites_doubling.yaml', encoding='utf-8').read()
    path = tmp_path / 'config.yaml'
    path.write_text(text.replace('severity_doubling]', 'severity_tripling]'), encoding='utf-8')
    with pytest.raises(ValueError, match='capture.corpora'):
        load_config(path)


def test_the_capture_settings_are_those_of_the_fits_capture():
    ours, fits = (load_config(f'configs/{name}.yaml') for name in ('sites_doubling', 'sites_layers'))
    assert ours.cache == fits.cache
    assert ours.capture.positions == fits.capture.positions and ours.capture.limit is None
    assert ours.capture.layers == ('0.7',)


def test_a_capture_holds_only_the_two_corpora(tiny, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(corpora, 'build_all', lambda: pytest.fail('built every corpus'))
    config = load_config('configs/sites_doubling.yaml')
    config = type(config)(**{**config.__dict__, 'output_dir': tmp_path})
    assert cache.run(config, [TINY]) == {TINY.name: 'complete'}
    model_dir = config.model_dir(TINY)
    assert sorted(p.relative_to(model_dir).as_posix() for p in model_dir.rglob('*') if p.is_file()) == [
        'activations/inference/severity_doubling.npy', 'activations/inference/severity_doubling.pt',
        'activations/inference/severity_nonmonotonic.npy',
        'activations/inference/severity_nonmonotonic.pt', 'activations/model.json']
    records, X = sites.load(model_dir, 'inference', NAME, '0.7', 'last')
    assert records == RECORDS and X.shape[0] == 1248 and np.isfinite(X).all()
