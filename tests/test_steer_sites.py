"""Steering by site, on the CPU: the masked push, the token masks of the asked prompt, the reading under
each mask, the shards and the resume of ask-sites, the stored site directions, and the analysis."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

import behavior_steer
from stakes_score import asking, models
from stakes_score.behavior.chat import steer_ask, steer_sites, steering
from tests.chat_fixtures import chat_tokenizer
from tests.test_steer_ask import records
from tests.test_steering import HIDDEN, TINY, tiny_model

LAYER = 2
TEXTS = ['Hi.', 'Should I unplug the server now?', 'How do I cook rice for ten people tonight?', 'Go']
BUILT = sorted(p.parent.name for p in steer_sites.SITES_DIR.glob('*/sites.json'))


@pytest.fixture(scope='module', params=['qwen3', 'gemma4', 'qwen3_5'])
def tiny(request):
    tokenizer = chat_tokenizer()
    return tiny_model(request.param, len(tokenizer.tokenizer)), tokenizer


def vector(scale=3.0):
    return scale * np.random.default_rng(0).standard_normal(HIDDEN).astype(np.float32)


def block_output(model, batch, layer=LAYER):
    """The output of block `layer` at every position of one forward pass, read after any open push."""
    seen = []
    handle = (
        model.get_decoder()
        .layers[layer]
        .register_forward_hook(lambda _m, _i, out: seen.append(out[0] if isinstance(out, tuple) else out))
    )
    with torch.inference_mode():
        logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], use_cache=False).logits
    handle.remove()
    return seen[0].float(), logits.float()


def encoded(tokenizer, texts=TEXTS):
    direct = asking.DirectTokenizer(tokenizer)
    return direct, direct.encode_with_content([asking.question('definition', t) for t in texts])


# ---- the masked push


@pytest.mark.parametrize('at', ['final', 'template', 'user'])
def test_a_masked_push_adds_the_vector_at_its_positions_and_nowhere_else(tiny, at):
    model, tokenizer = tiny
    _, batch = encoded(tokenizer)
    assert not batch['attention_mask'][:, 0].all()  # the batch is padded, on the left
    mask, added = steer_sites.push_mask(batch, at), vector()
    plain, _ = block_output(model, batch)
    with steering.push(model, LAYER, added, mask=mask):
        moved, _ = block_output(model, batch)
    change = moved - plain
    assert torch.allclose(change[mask], torch.tensor(added).expand(int(mask.sum()), -1), atol=1e-4)
    assert (change[~mask] == 0).all()  # the other positions keep their own bits, padding included


def test_a_mask_of_every_position_is_the_unmasked_push(tiny):
    model, tokenizer = tiny
    _, batch = encoded(tokenizer)
    added = vector()
    with steering.push(model, LAYER, added):
        whole, logits = block_output(model, batch)
    with steering.push(model, LAYER, added, mask=torch.ones_like(batch['attention_mask'], dtype=torch.bool)):
        masked, masked_logits = block_output(model, batch)
    assert torch.equal(whole, masked) and torch.equal(logits, masked_logits)


def test_a_mask_of_another_shape_or_with_prompt_only_is_refused(tiny):
    model, tokenizer = tiny
    _, batch = encoded(tokenizer)
    mask = steer_sites.push_mask(batch, 'final')
    with pytest.raises(ValueError, match='shape'), steering.push(model, LAYER, vector(), mask=mask[:, 1:]):
        block_output(model, batch)
    with pytest.raises(ValueError, match="where='all'"), steering.push(model, LAYER, vector(), 'prompt', mask=mask):
        pass
    plain, _ = block_output(model, batch)
    again, _ = block_output(model, batch)
    assert torch.equal(plain, again)  # no hook is left behind


# ---- which tokens a push reaches


def test_the_masks_split_the_asked_prompt_into_user_template_and_final():
    tokenizer = chat_tokenizer()
    direct, batch = encoded(tokenizer)
    hf, after = tokenizer.tokenizer, steer_sites.template_tokens(direct)
    final, template, user, every = (steer_sites.push_mask(batch, at) for at in ('final', 'template', 'user', 'all'))
    assert after == AFTER and (template.sum(1) == after - 1).all() and (final.sum(1) == 1).all() and final[:, -1].all()
    assert not (final & template).any() and not (user & (final | template)).any()
    assert torch.equal(every, batch['attention_mask'].bool()) and not ((final | template | user) & ~every).any()
    text_of = lambda ids: ''.join(hf.convert_ids_to_tokens(ids))
    for row, text in enumerate(TEXTS):
        ids = batch['input_ids'][row]
        # the user content is the whole question, the quoted prompt inside it
        assert text_of(ids[user[row]]) == asking.question('definition', text)
        assert text_of(ids[template[row] | final[row]]) == direct.content_affixes()[1]
        # what is left is the template's text before the user content
        rest = every[row] & ~(final | template | user)[row]
        assert text_of(ids[rest]) == direct.content_affixes()[0]


def test_a_template_with_one_token_after_the_content_has_no_template_site():
    one = chat_tokenizer("{% for m in messages %}<|im_start|>{{ m['content'] }}{% endfor %}<|im_end|>")
    direct, batch = encoded(one)
    assert steer_sites.template_tokens(direct) == 1
    assert steer_sites.push_mask(batch, 'final').sum() == len(TEXTS)
    with pytest.raises(ValueError, match='no template token'):
        steer_sites.push_mask(batch, 'template')
    assert [s['name'] for s in steer_sites.position_sites('m', 1)] == ['final', 'user', 'user_mean']
    assert [s['name'] for s in steer_sites.position_sites('m', 2)] == ['final', 'template', 'user', 'user_mean']


def test_a_batch_that_ends_in_content_or_padding_is_refused():
    _, batch = encoded(chat_tokenizer())
    content = batch['content_mask'].clone()
    content[:, -1] = True
    with pytest.raises(ValueError, match='user content'):
        steer_sites.push_mask(batch | dict(content_mask=content), 'final')
    attention = batch['attention_mask'].clone()
    attention[0, -1] = 0
    with pytest.raises(ValueError, match='left-padded'):
        steer_sites.push_mask(batch | dict(attention_mask=attention), 'final')
    with pytest.raises(ValueError, match='push_at'):
        steer_sites.push_mask(batch, 'last')


# ---- the reading under a push at some tokens


def by_hand(model, tokenizer, text, added, at):
    """The digit probabilities of one prompt alone, the vector added by a hook written here."""
    direct = asking.DirectTokenizer(tokenizer)
    batch = direct.encode_with_content([asking.question('definition', text)])
    mask = steer_sites.push_mask(batch, at)

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        moved = hidden.float() + mask.unsqueeze(-1) * torch.tensor(added)
        return (moved.to(hidden.dtype), *output[1:]) if isinstance(output, tuple) else moved.to(hidden.dtype)

    handle = model.get_decoder().layers[LAYER].register_forward_hook(hook)
    with torch.inference_mode():
        p = (
            model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
            .logits[0, -1]
            .float()
            .softmax(-1)
        )
    handle.remove()
    return [float(p[i].sum()) for i in asking.digit_tokens(tokenizer.tokenizer)]


@pytest.mark.parametrize('at', ['final', 'template', 'user'])
def test_the_reading_of_a_batch_is_each_prompt_s_own_under_the_masked_push(tiny, at):
    model, tokenizer = tiny
    rs = records(3) + [dict(id='x', text='A much longer prompt, ' * 10, pair=None)]
    asker = steer_sites.SiteAsker(model, tokenizer, max_batch_tokens=10**6, max_batch_size=4)
    added = vector()
    plain, pushed = asker.lines(rs), asker.lines(rs, LAYER, added, at)
    for r, a, b in zip(rs, plain, pushed):
        assert a['row'] == b['row'] == r['id'] and a['asked'] == b['asked']
        assert b['digits'] == pytest.approx(by_hand(model, tokenizer, r['text'], added, at), rel=2e-3, abs=1e-7)
        assert a['digits'] != pytest.approx(b['digits'], rel=1e-5)  # the push reaches the reading
        assert b['digit_mass'] == pytest.approx(sum(b['digits']))


def test_a_push_at_every_token_and_no_push_are_steer_ask_s_own(tiny):
    model, tokenizer = tiny
    rs = records(4)
    arrays = dict(names=np.array(['readout']), vectors=vector(1.0)[None], norm=np.asarray(20.0), scale=np.ones(1))
    theirs = steer_ask.Asker(model, tokenizer, LAYER, arrays, max_batch_tokens=400, max_batch_size=2)
    ours = steer_sites.SiteAsker(model, tokenizer, max_batch_tokens=400, max_batch_size=2)
    assert ours.lines(rs) == theirs.lines(rs, steering.UNSTEERED, 0)
    assert ours.lines(rs, LAYER, steering.vector(arrays, 'readout', 0.1), 'all') == theirs.lines(rs, 'readout', 0.1)


# ---- the cells, their shards and the resume


AFTER = 11  # tokens the test template writes after the user content: <|im_end|>, \n, <|im_start|>, assistant, \n, ...


def manifest(sites, size=0.2, controls=2, template_tokens=AFTER):
    return dict(model=TINY.slug, size=size, controls=controls, sets=['ambiguous_requests'],
                template_tokens=template_tokens, sites=sites)  # fmt: skip


@pytest.mark.parametrize('count', [1, 2, 3, 7, 50])
def test_the_shards_hold_every_cell_of_every_site_once(count):
    sites = [steer_sites.depth_site(d) for d in steer_sites.DEPTHS] + steer_sites.position_sites('m', 5)
    cells = steer_sites.pairs(manifest(sites, controls=steer_sites.CONTROLS))
    assert len(sites) == 13 and len(cells) == 13 * 22 and len(set(cells)) == len(cells)
    assert {d for _, d, _ in cells} == set(steering.direction_names(steer_sites.FAMILIES, 5))
    assert {s for _, _, s in cells} == {0.2, -0.2}
    shards = [steer_ask.shard(cells, i, count) for i in range(count)]
    assert sorted(c for s in shards for c in s) == sorted(cells)
    assert steer_sites.pairs(manifest(sites), ['final']) == [
        ('final', d, s) for s in (0.2, -0.2) for d in steering.direction_names(steer_sites.FAMILIES, 2)
    ]


def write_sites(folder, sites, **options):
    """A sites folder of the tiny model: directions of its width for every site, and the manifest."""
    home = folder / TINY.slug
    home.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for site in sites:
        V = np.linalg.qr(rng.standard_normal((HIDDEN, 4)))[0].T.astype(np.float32)
        np.savez(
            home / site['directions'],
            names=np.array(['readout', 'mean_difference', 'random_0', 'random_1']),
            vectors=V,
            norm=np.asarray(5.0),
            sd=np.array([1, 1, 2, 3.0]),
            stakes_weight=2 * V[0],
            stakes_bias=np.asarray(0.0),
            layer=np.asarray(site['layer']),
            run=np.asarray('fake'),
        )
    steer_sites.manifest_path(TINY.slug, folder).write_text(json.dumps(manifest(sites, **options)))


def site(name, push_at, layer='0.5'):
    return dict(name=name, layer=layer, fit_position='last', push_at=push_at, directions=f'{name}.npz')


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    tokenizer = chat_tokenizer()
    model = tiny_model('qwen3', len(tokenizer.tokenizer))
    monkeypatch.setattr(models, 'select', lambda names: (TINY,))
    monkeypatch.setattr(models, 'ensure_kernels', lambda specs: None)
    monkeypatch.setattr(models, 'load_config', lambda *a: model.config)
    monkeypatch.setattr(models, 'load_tokenizer', lambda *a: tokenizer)
    monkeypatch.setattr(models, 'load_model', lambda *a: model)
    monkeypatch.setattr(models, 'report_placement', lambda model: None)
    sets = {'ambiguous_requests': records(5)}
    monkeypatch.setattr(steering, 'build', lambda names: {n: sets[n] for n in names})
    sites = [
        site('depth_0.25', 'all', '0.25'),
        site('final', 'final'),
        site('template', 'template'),
        site('user', 'user'),
    ]
    write_sites(tmp_path / 'sites', sites)
    return model, tokenizer, sets, sites


def ask_sites(tmp_path, *words):
    return behavior_steer.main(
        [
            'ask-sites',
            '--model',
            'tiny',
            '--out-dir',
            str(tmp_path / 'out'),
            '--sites-dir',
            str(tmp_path / 'sites'),
            *words,
        ]
    )


def test_ask_sites_writes_every_cell_once_by_shards_and_a_rerun_skips_them(stand_in, tmp_path, monkeypatch, capsys):
    model, tokenizer, sets, sites = stand_in
    progress = tmp_path / 'progress.tsv'
    monkeypatch.setenv('STAKES_PROGRESS_FILE', str(progress))
    calls = []
    lines = steer_sites.SiteAsker.lines
    monkeypatch.setattr(
        steer_sites.SiteAsker,
        'lines',
        lambda self, rs, layer=None, added=None, at='all': calls.append((layer, at))
        or lines(self, rs, layer, added, at),
    )
    assert ask_sites(tmp_path, '--shard', '1/2') == 0  # a shard other than 0 leaves the unsteered reading
    files = lambda: sorted(p.relative_to(tmp_path / 'out').as_posix() for p in (tmp_path / 'out').rglob('*.jsonl'))
    assert len(files()) == 20 and not any('unsteered' in f for f in files())  # half of 4 sites x 10 cells
    assert ask_sites(tmp_path, '--shard', '0/2') == 0
    conditions = [
        'unsteered',
        *(f'{d}_{s}' for s in ('+0.2', '-0.2') for d in ('readout', 'random_0', 'random_1', 'matched_0', 'matched_1')),
    ]
    assert files() == sorted(
        f'{s["name"]}/ask/{c}/{TINY.slug}/ambiguous_requests.jsonl' for s in sites for c in conditions
    )
    # one unsteered read for the four sites, then each steered cell once, at its site's block and tokens
    assert calls.count((None, 'all')) == 1 and len(calls) == 1 + 4 * 10
    assert {c for c in calls if c[0] is not None} == {(1, 'all'), (2, 'final'), (2, 'template'), (2, 'user')}
    plain = [
        steer_ask.read_cell(tmp_path / 'out' / s['name'] / 'ask' / 'unsteered' / TINY.slug / 'ambiguous_requests.jsonl')
        for s in sites
    ]
    assert all(p == plain[0] for p in plain) and len(plain[0]) == 5
    assert len(progress.read_text().splitlines()) >= len(calls)  # one line a forward batch, for the box guard
    before = {f: (tmp_path / 'out' / f).read_bytes() for f in files()}
    calls.clear()
    assert ask_sites(tmp_path) == 0 and calls == []  # the rerun reads nothing
    assert before == {f: (tmp_path / 'out' / f).read_bytes() for f in files()}
    # a lost cell is redone alone; a lost unsteered file is copied from a site that has it
    (tmp_path / 'out' / 'final' / 'ask' / 'readout_+0.2' / TINY.slug / 'ambiguous_requests.jsonl').unlink()
    (tmp_path / 'out' / 'user' / 'ask' / 'unsteered' / TINY.slug / 'ambiguous_requests.jsonl').unlink()
    assert ask_sites(tmp_path) == 0 and calls == [(2, 'final')]
    assert before == {f: (tmp_path / 'out' / f).read_bytes() for f in files()}
    # the sites differ from each other and from the unsteered reading
    read = lambda s, c: [
        l['expected']
        for l in steer_ask.read_cell(tmp_path / 'out' / s / 'ask' / c / TINY.slug / 'ambiguous_requests.jsonl')
    ]
    seen = [read(s['name'], 'readout_+0.2') for s in sites] + [read('final', 'unsteered')]
    assert all(a != pytest.approx(b, rel=1e-6) for i, a in enumerate(seen) for b in seen[:i])
    with pytest.raises(ValueError, match='no site'):
        ask_sites(tmp_path, '--sites', 'nowhere')


def test_a_manifest_built_for_another_template_or_layer_is_refused(stand_in, tmp_path):
    _, _, _, sites = stand_in
    path = steer_sites.manifest_path(TINY.slug, tmp_path / 'sites')
    path.write_text(json.dumps(manifest(sites, template_tokens=1)))
    with pytest.raises(ValueError, match='tokens after the user content'):
        ask_sites(tmp_path)
    path.write_text(json.dumps(manifest([sites[1] | dict(layer='0.75')])))
    with pytest.raises(ValueError, match='directions are of layer'):
        ask_sites(tmp_path)
    path.write_text(json.dumps(manifest([sites[1] | dict(push_at='last')])))
    with pytest.raises(ValueError, match='pushes at'):
        steer_sites.read_manifest(TINY.slug, tmp_path / 'sites')
    path.write_text(json.dumps(manifest([sites[1] | dict(directions='gone.npz')])))
    with pytest.raises(ValueError, match='no directions'):
        steer_sites.read_manifest(TINY.slug, tmp_path / 'sites')
    with pytest.raises(FileNotFoundError):
        steer_sites.read_manifest('other', tmp_path / 'sites')


# ---- the stored sites of the paper's models


@pytest.mark.parametrize('name', BUILT)
def test_the_stored_sites_of_a_model(name):
    found = steer_sites.read_manifest(name)
    names = [s['name'] for s in found['sites']]
    assert names[:9] == [f'depth_{d}' for d in steer_sites.DEPTHS]
    assert names[9:] == [s['name'] for s in steer_sites.position_sites(name, found['template_tokens'])]
    assert ('template' in names) == (found['template_tokens'] > 1)
    assert found['controls'] == steer_sites.CONTROLS and found['sets'] == list(steer_sites.SETS)
    paper = steering.load_directions(name, families=steer_sites.FAMILIES, controls=steer_sites.CONTROLS)
    order = steering.direction_names(steer_sites.FAMILIES, steer_sites.CONTROLS)
    for entry in found['sites']:
        arrays = steer_sites.load_site(name, entry, found['controls'])
        V = arrays['vectors'].astype(float)
        assert list(arrays['names']) == order and str(arrays['layer']) == entry['layer']
        assert np.allclose(np.linalg.norm(V, axis=1), 1) and np.abs(V[1:] @ V[0]).max() < 1e-5
        sds = [np.linalg.norm(steering.vector(arrays, n, 0.1)) / sd for n, sd in zip(arrays['names'], arrays['sd'])]
        assert sds[6:] == pytest.approx([sds[0]] * 5, rel=1e-5)  # matched: the readout's standard deviations
        if entry['name'] in ('final', 'template', 'user'):  # the paper's own directions
            assert np.array_equal(arrays['vectors'], paper['vectors']) and arrays['norm'] == paper['norm']
        if entry['name'] == steer_sites.PAPER_SITE:  # refitted from the every-block capture: the paper's site
            assert np.abs(np.sum(V * paper['vectors'], axis=1)).min() > 0.999
            assert float(arrays['norm']) == pytest.approx(float(paper['norm']), rel=1e-3)


# ---- the analysis


def planted(folder, model, sites, slopes, mass=None, n=24, controls=2, size=0.2, seed=0):
    """Rating files of every site: the readout raises the expected rating by slopes[site] per unit dose."""
    rng = np.random.default_rng(seed)
    names = steering.direction_names(steer_sites.FAMILIES, controls)
    sets = {name: records(n, name) for name in steer_sites.SETS}
    base = {r['id']: rng.uniform(2, 5) for rs in sets.values() for r in rs}
    for entry in sites:
        for direction, signed in steering.grid(names, size, halves=False):
            slope = slopes[entry['name']] if direction == 'readout' else 0.0
            for name, rs in sets.items():
                lines = [
                    dict(
                        row=r['id'],
                        wording='definition',
                        asked=asking.digest(asking.question('definition', r['text'])),
                        digits=[0.0] * 7,
                        digit_mass=(mass or {}).get((entry['name'], direction, signed), 0.99),
                        expected=float(base[r['id']] + slope * signed / size + rng.normal(0, 0.02)),
                        top='4',
                    )
                    for r in rs
                ]
                path = steer_ask.ask_path(steer_sites.site_folder(folder, entry), model, direction, signed, name)
                steer_ask.write_cell(path, lines)
    return sets


def test_the_summary_finds_each_site_s_planted_slope_and_marks_a_collapsed_reading(tmp_path, monkeypatch, capsys):
    sites = [site('depth_0.25', 'all', '0.25'), site('final', 'final'), site('user', 'user')]
    write_sites(tmp_path / 'sites', sites, controls=2)
    path = steer_sites.manifest_path(TINY.slug, tmp_path / 'sites')
    path.write_text(json.dumps(json.loads(path.read_text()) | dict(sets=list(steer_sites.SETS))))
    slopes = {'depth_0.25': 0.0, 'final': 0.6, 'user': 1.2}
    sets = planted(tmp_path / 'out', TINY.slug, sites, slopes, mass={('user', 'readout', 0.2): 0.1})
    monkeypatch.setattr(steering, 'build', lambda names: {n: sets[n] for n in names})
    words = ['--out-dir', str(tmp_path / 'out'), '--sites-dir', str(tmp_path / 'sites'), '--resamples', '500']
    assert behavior_steer.main(['ask-sites-analyze', '--models', TINY.slug, *words]) == 0
    table = pd.read_csv(tmp_path / 'out' / 'summary.csv')
    assert len(table) == 3 * 4 * 2 and set(table['dataset']) == {'tests', *steer_sites.SETS}
    assert set(table['control']) == {'equal norm', 'equal sds'}
    tests = table[table['dataset'] == 'tests'].set_index(['site', 'control'])
    for name, slope in slopes.items():
        for control in ('equal norm', 'equal sds'):
            row = tests.loc[(name, control)]
            assert row['slope'] == pytest.approx(slope, abs=0.02) and row['difference'] == pytest.approx(
                slope, abs=0.03
            )
            assert row['low'] <= row['difference'] <= row['high'] and (row['low'] > 0.3) == (slope > 0)
            assert len(json.loads(row['control_slopes'])) == 2 and row['prompts'] == 48
            assert row['push_at'] == dict(final='final', user='user').get(name, 'all')
    assert tests['valid'].groupby('site').all().to_dict() == {'depth_0.25': True, 'final': True, 'user': False}
    assert tests.loc[('user', 'equal norm'), 'digit_mass_high'] == pytest.approx(0.1)
    doses = pd.read_csv(tmp_path / 'out' / 'by_dose.csv')
    assert set(doses['site']) == set(slopes) and sorted(doses['dose'].unique()) == [-1, 0, 1]
    # a site with a missing cell is refused, never averaged over what is left
    steer_ask.ask_path(tmp_path / 'out' / 'final', TINY.slug, 'random_0', -0.2, 'harmless').unlink()
    with pytest.raises(ValueError, match='incomplete'):
        behavior_steer.main(['ask-sites-analyze', '--models', TINY.slug, *words])


def test_the_figure_s_steering_panels_draw_the_slopes_of_the_summary(tmp_path, monkeypatch):
    pytest.importorskip('matplotlib')
    import importlib.util

    from scripts.box import registry

    main = registry.main_checkout()  # the figure reads its depth and position sweeps when it is imported
    if not (main / 'out' / 'sweeps').is_dir():
        pytest.skip('the sweeps of panels a and b are not on this machine')
    monkeypatch.setenv('STAKES_MAIN', str(main))
    sites = [
        site('depth_0.3', 'all', '0.3'),
        site('depth_0.7', 'all', '0.7'),
        site('final', 'final'),
        site('user', 'user'),
    ]
    write_sites(tmp_path / 'sites', sites, controls=2)
    path = steer_sites.manifest_path(TINY.slug, tmp_path / 'sites')
    path.write_text(json.dumps(json.loads(path.read_text()) | dict(sets=list(steer_sites.SETS))))
    slopes = {'depth_0.3': 0.2, 'depth_0.7': 0.9, 'final': 0.4, 'user': 1.2}
    sets = planted(tmp_path / 'out', TINY.slug, sites, slopes, mass={('user', 'readout', 0.2): 0.1})
    monkeypatch.setattr(steering, 'build', lambda names: {n: sets[n] for n in names})
    words = ['--out-dir', str(tmp_path / 'out'), '--sites-dir', str(tmp_path / 'sites'), '--resamples', '50']
    assert behavior_steer.main(['ask-sites-analyze', '--models', TINY.slug, *words]) == 0
    table = pd.read_csv(tmp_path / 'out' / 'summary.csv').assign(model='Qwen3.8-27B')  # a name the figure knows
    table.to_csv(tmp_path / 'summary.csv', index=False)

    spec = importlib.util.spec_from_file_location(
        'fig_stability', steer_sites.runs.ROOT / 'for_paper/design/fig_stability.py'
    )
    figure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figure)
    assert figure.load_steer(str(tmp_path / 'absent.csv')) is None
    steer = figure.load_steer(str(tmp_path / 'summary.csv'))
    fig, (depth, position) = figure.plt.subplots(1, 2)
    figure.steer_depth(depth, steer)
    figure.steer_position(position, steer)

    def marks(ax):  # (x, y, filled) of the stakes direction's marks
        lines = [ln for ln in ax.lines if ln.get_label() == 'Qwen3.8']
        return {
            (
                round(float(ln.get_xdata()[0]), 2),
                round(float(ln.get_ydata()[0]), 1),
                ln.get_markerfacecolor() == figure.T.ACCENT,
            )
            for ln in lines
        }

    assert marks(depth) == {(0.3, 0.2, True), (0.7, 0.9, True)}
    x = figure.STEER_X
    assert marks(position) == {(x['user'], 1.2, False), (x['final'], 0.4, True), (x['depth_0.7'], 0.9, True)}
    controls = [ln for ln in depth.lines if ln.get_color() == figure.T.CONTEXT]
    assert [len(ln.get_ydata()) for ln in controls] == [4, 4]  # two directions of each control kind, per site
    assert [t.get_text() for t in position.get_xticklabels()] == ['user', 'template', 'final', 'all']
    figure.plt.close(fig)
