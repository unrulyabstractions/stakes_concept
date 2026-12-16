"""Layer and position names, sites.load on legacy and multi-site caches, the capture section of
a config, and model selection; no model is loaded."""
import json

import numpy as np
import pytest
import torch

from stakes_score import models, sites
from stakes_score.config import load_config
from tests import synthetic


def test_layer_names():
    assert [sites.layer_index('0.7', n) for n in (40, 60, 64, 52, 30)] == [28, 42, 44, 36, 21]
    assert [spec.layer_index(n) for spec, n in zip(models.MODELS, (40, 60, 64, 52))] == \
        [spec.layer for spec in models.MODELS]
    assert sites.layer_index('L12', 40) == 12 and sites.layer_index(3, None) == 3
    for bad, n in (('L40', 40), ('1.0', 40), ('0.7', None), ('seven', 40), (-1, 40)):
        with pytest.raises(ValueError):
            sites.layer_index(bad, n)


def test_position_names():
    hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    batch = dict(attention_mask=torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]]),
                 content_mask=torch.tensor([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], dtype=torch.bool))
    assert torch.equal(sites.reader('last')(hidden, batch), hidden[:, 4])
    assert torch.equal(sites.reader('end-0')(hidden, batch), hidden[:, 4])
    assert torch.equal(sites.reader('end-2')(hidden, batch), hidden[:, 2])
    assert torch.equal(sites.reader('mean')(hidden, batch),
                       torch.stack([hidden[0, 1:3].mean(0), hidden[1, 2:4].mean(0)]))
    assert torch.equal(sites.reader('max')(hidden, batch), torch.stack([hidden[0, 2], hidden[1, 3]]))
    with pytest.raises(ValueError, match='padding'):
        sites.reader('end-4')(hidden, batch)
    with pytest.raises(ValueError, match='Unknown position'):
        sites.reader('first')


def test_load_legacy_cache(synthetic_caches, tmp_path):
    path = synthetic_caches / 'activations' / 'inference' / 'severity_null.pt'
    payload = torch.load(path, weights_only=True)
    records, X = sites.load(synthetic_caches, 'inference', 'severity_null', '0.7', 'last')
    assert records == payload['records'] and X.dtype == np.float32
    assert np.array_equal(X, payload['activations'].float().numpy())
    with pytest.raises(KeyError):
        sites.load(synthetic_caches, 'inference', 'severity_null', '0.7', 'mean')
    # The paper's caches have no num_layers in their settings: it comes from model.json.
    settings = {k: v for k, v in payload['settings'].items() if k != 'num_layers'}
    copy = tmp_path / 'activations' / 'inference' / 'severity_null.pt'
    copy.parent.mkdir(parents=True)
    torch.save(payload | dict(settings=settings), copy)
    with pytest.raises(ValueError, match='block count is unknown'):
        sites.load(tmp_path, 'inference', 'severity_null', '0.7', 'last')
    assert np.array_equal(sites.load(tmp_path, 'inference', 'severity_null',
                                     f"L{settings['layer']}", 'last')[1], X)
    (tmp_path / 'activations' / 'model.json').write_text(
        json.dumps(dict(num_layers=payload['settings']['num_layers'])))
    assert np.array_equal(sites.load(tmp_path, 'inference', 'severity_null', '0.7', 'last')[1], X)


def test_load_multi_site_cache_in_one_file(tmp_path):
    """Small caches may hold their activations in the .pt itself (tests/synthetic.py)."""
    synthetic.write_caches(tmp_path, layers=[2, 5], positions=['last', 'mean'], per_class=1)
    payload = torch.load(tmp_path / 'activations' / 'training' / 'bare.pt', weights_only=True)
    records, X = sites.load(tmp_path, 'training', 'bare', 'L5', 'mean')
    assert np.array_equal(X, payload['activations'][:, 1, 1].float().numpy())
    with pytest.raises(KeyError):
        sites.load(tmp_path, 'training', 'bare', 'L3', 'mean')


def test_capture_config():
    paper = load_config('config.yaml')
    assert paper.capture is None and paper.models == ()
    assert models.select(paper.models) == models.MODELS
    smoke = load_config('configs/smoke.yaml')
    assert smoke.capture.layers == 'all' and smoke.capture.limit == 40
    assert models.select(smoke.models)[0].name == 'HuggingFaceTB/SmolLM2-135M-Instruct'
    assert load_config('configs/sites.yaml').capture.positions == (
        'last', 'end-1', 'end-2', 'end-3', 'mean', 'max')


@pytest.mark.parametrize('capture', ["{layers: all, positions: [first], limit: null}",
                                     "{layers: [seven], positions: [last], limit: null}",
                                     "{layers: all, positions: [], limit: null}",
                                     "{layers: all, positions: [last]}"])
def test_bad_capture_config(tmp_path, capture):
    text = open('configs/smoke.yaml', encoding='utf-8').read()
    start = text.index('capture:')
    end = text.index('\n\n', start)
    path = tmp_path / 'bad.yaml'
    path.write_text(text[:start] + f'capture: {capture}' + text[end:], encoding='utf-8')
    with pytest.raises(ValueError):
        load_config(path)


def test_select_models():
    gemma = models.MODELS[1]
    assert models.select([gemma.label, gemma.slug, gemma.name]) == (gemma, gemma, gemma)
    with pytest.raises(ValueError, match='Unknown models'):
        models.select(['gpt-2'])


def test_limit_cuts_only_row_independent_corpora():
    from stakes_score import cache, corpora

    records = {name: [dict(i=i) for i in range(100)] for name in corpora.KINDS}
    kept = cache.limited(records, 7)
    assert [r['i'] for r in kept['bare']] == [0, 14, 28, 42, 57, 71, 85]
    assert len(kept['mup_mental_health']) == 7 and len(kept['severity_null']) == 100
    assert cache.limited(records, None) == records
