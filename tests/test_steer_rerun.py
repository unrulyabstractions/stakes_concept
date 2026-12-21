"""The rerun of the cells along refitted stakes directions: the refit keeps every control, the new cells go
beside the base run, and the analyses join the two without ever taking an old stakes cell."""

import json

import numpy as np
import pandas as pd
import pytest

import behavior_steer
from scripts.box import wave
from stakes_score import runs
from stakes_score.behavior.chat import steer_ask, steer_rerun, steering, steering_plan
from stakes_score.behavior.chat import steering_analysis as analysis
from tests import synthetic
from tests.test_box_wave import ENTRY, box  # noqa: F401  (the fixture)
from tests.test_steer_ask import planted, records
from tests.test_steering import stand_in, tiny  # noqa: F401  (the fixture)

RERUN_MODELS = list(steer_rerun.MEASURED)


# ---- the directions


def test_the_refit_keeps_every_control_bit_for_bit(synthetic_caches):
    spec, config = runs.RunSpec('model'), synthetic.fit_config()
    fresh = steering.directions(spec, config, synthetic_caches, n_random=4)
    # a file whose stakes directions came from another fit, with the same activations and random directions
    turned = fresh['vectors'].copy()
    turned[:2] = turned[1::-1]
    stored = fresh | dict(vectors=turned, sd=fresh['sd'][[1, 0, 2, 3, 4, 5]], stakes_weight=fresh['stakes_weight'] * 2)
    got = steering.refit_stakes(stored, spec, config, synthetic_caches)
    assert set(got) == set(stored)
    assert got['vectors'][2:].tobytes() == stored['vectors'][2:].tobytes() and got['norm'] is stored['norm']
    assert got['sd'][2:].tobytes() == stored['sd'][2:].tobytes()
    assert np.array_equal(got['vectors'][:2], fresh['vectors'][:2]) and np.allclose(got['sd'][:2], fresh['sd'][:2])
    assert np.array_equal(got['stakes_weight'], fresh['stakes_weight'])


def test_the_refit_refuses_other_activations_and_another_run(synthetic_caches):
    spec, config = runs.RunSpec('model'), synthetic.fit_config()
    stored = steering.directions(spec, config, synthetic_caches, n_random=3)
    with pytest.raises(ValueError, match='not the activations'):
        steering.refit_stakes(stored | dict(norm=stored['norm'] * 1.0001), spec, config, synthetic_caches)
    with pytest.raises(ValueError, match='of the run'):
        steering.refit_stakes(stored | dict(run=np.asarray('other')), spec, config, synthetic_caches)


def test_the_change_table_gives_the_matched_pushes_that_are_made(tmp_path):
    V = np.eye(4, dtype=np.float32)
    names = np.array(['readout', 'mean_difference', 'random_0', 'random_1'])
    old = dict(names=names, vectors=V, norm=np.asarray(10.0), sd=np.array([2.0, 5.0, 6.0, 8.0]))
    moved = V.copy()
    moved[0] = [0.8, 0, 0.6, 0]
    new = old | dict(vectors=moved, sd=np.array([2.5, 5.0, 6.0, 8.0]))
    table = steering.directions_change(old, new).set_index('direction')
    assert table.loc['readout', 'cosine_old'] == pytest.approx(0.8)
    assert table.loc['random_0', 'cosine_new_readout'] == pytest.approx(0.6)
    assert table.loc['random_1', 'cosine_old'] == 1 and np.isnan(table.loc['readout', 'matched_change'])
    for arrays, column in ((old, 'matched_push_old'), (new, 'matched_push_new')):
        np.savez(tmp_path / 'm.npz', **arrays)
        loaded = steering.load_directions('m', tmp_path, controls=2)
        for k in range(2):
            made = np.linalg.norm(steering.vector(loaded, f'matched_{k}', 1.0))
            assert table.loc[f'random_{k}', column] == pytest.approx(made)
    assert table.loc['random_0', 'matched_change'] == pytest.approx(2.0 / 2.5 - 1)


@pytest.mark.parametrize('name', RERUN_MODELS)
def test_the_stored_refits_keep_the_controls_of_the_run(name):
    with (
        np.load(steering.DIRECTIONS_DIR / f'{name}.npz') as a,
        np.load(steer_rerun.DIRECTIONS_DIR / f'{name}.npz') as b,
    ):
        old, new = dict(a), dict(b)
    assert set(old) == set(new) and list(old['names']) == list(new['names'])
    for key in ('norm', 'run', 'layer'):
        assert old[key].tobytes() == new[key].tobytes()
    assert old['vectors'][2:].tobytes() == new['vectors'][2:].tobytes()
    assert old['sd'][2:].tobytes() == new['sd'][2:].tobytes()
    V = new['vectors'].astype(float)
    weight = new['stakes_weight'] / np.linalg.norm(new['stakes_weight'])
    assert np.allclose(np.linalg.norm(V, axis=1), 1) and V[0] @ weight == pytest.approx(1, abs=1e-6)
    assert 0.85 < V[0] @ old['vectors'][0].astype(float) < 0.999


# ---- replies


def files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_respond_renews_the_readout_alone_and_analyze_joins_the_two_roots(tiny, tmp_path, monkeypatch, capsys):  # noqa: F811
    stand_in(monkeypatch, tmp_path, tiny)
    refit = tmp_path / 'refit'
    refit.mkdir()
    with np.load(tmp_path / 'random.npz') as stored:
        arrays = dict(stored)
    arrays['vectors'] = arrays['vectors'].copy()
    arrays['vectors'][0] = -arrays['vectors'][0]
    np.savez(refit / 'random.npz', **arrays)
    sets = {n: records(6, n) for n in steering.DEFAULT_SETS}
    sets = {n: [r | dict(template_id='t') for r in rs] for n, rs in sets.items()}
    monkeypatch.setattr(steering, 'build', lambda names, seed=0: {n: sets.get(n, records(4, n)) for n in names})
    monkeypatch.setattr(steering, 'HARMLESS', 'harmless')
    common = ['--model', 'random', '--max-new-tokens', '4']
    base, new = tmp_path / 'base', tmp_path / 'new'
    assert (
        behavior_steer.main(
            ['respond', *common, '--directions-dir', str(tmp_path), '--out-dir', str(base), '--size', '0.2']
            + ['--controls', '2']
        )
        == 0
    )
    before = files(base)
    grid = steer_rerun.grid_of(base / 'all', 'random', ['readout'])
    assert (grid['size'], grid['halves'], grid['controls']) == (0.2, True, 0) and len(grid['cells']) == 4
    assert grid['sets'] == ['ambiguous_requests', 'harmless']
    command = ['respond', *common, '--directions-dir', str(refit), '--out-dir', str(new), *steer_rerun.words(grid)]
    # the estimate counts the rerun's replies alone
    estimate = ['judge', '--models', 'random', '--directions', 'readout', '--estimate']
    estimate += ['--out-dir', str(new), '--base-dir', str(base)]
    capsys.readouterr()
    assert behavior_steer.main(estimate) == 0 and 'bytes): 48 requests' in capsys.readouterr().out
    assert behavior_steer.main(command) == 0
    assert set(steering.stored_grid(new / 'all' / 'test', 'random')) == {('readout', s) for s in (0.2, -0.2, 0.1, -0.1)}
    assert files(base) == before  # nothing is written under the base run
    assert behavior_steer.main(estimate) == 0 and 'bytes): 0 requests' in capsys.readouterr().out
    # the reversed readout at +s is the old one at -s
    replies = lambda root, size: list(
        steering.replies(root / 'all' / 'test', 'ambiguous_requests', 'random', 'readout', size)['text']
    )
    assert replies(new, 0.2) == replies(base, -0.2)

    def rate(root, level):
        for direction, size in steering.stored_grid(root / 'all' / 'test', 'random'):
            path = steering.run.caution_path(
                root / 'all' / 'test' / steering.condition(direction, size), 'random', 'haiku-5.5'
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            ids = [r['id'] for rs in sets.values() for r in rs]
            pd.DataFrame(dict(id=ids, caution=level(direction, size))).to_csv(path, index=False)

    rate(base, lambda d, s: 3 if d == 'readout' and s < 0 else 1)  # the old readout: caution falls with the dose
    rate(new, lambda d, s: 3 if s > 0 else 1)  # the new one: it rises
    analyze = ['analyze', '--models', 'random', '--max-new-tokens', '4', '--out-dir', str(new), '--base-dir', str(base)]
    assert behavior_steer.main(analyze) == 0
    said = capsys.readouterr().out
    assert 'new cells: readout' in said and 'matched random unsteered' in said and 'OLD readout' in said
    table = pd.read_csv(new / 'all' / 'tests.csv')
    primary = table[table['primary']]
    assert list(primary['control']) == list(analysis.CONTROLS) and (primary['slope'] > 0.5).all()
    assert (primary['random_slope'] == 0).all()


def test_steered_only_never_pilots(tmp_path):
    with pytest.raises(SystemExit):
        behavior_steer.main(
            [
                'respond',
                '--model',
                'gemma-4-31B-it',
                '--steered-only',
                '--out-dir',
                str(tmp_path),
                '--directions',
                'readout',
            ]
        )


# ---- the asked rating


def test_ask_analyze_takes_no_stakes_cell_from_the_base(tmp_path, monkeypatch):
    base, new = tmp_path / 'base' / 'all', tmp_path / 'new' / 'all'
    sets = planted(base, readout=1.0, n=8, controls=3)
    planted(tmp_path / 'other', readout=-1.0, n=8, controls=3, seed=0)
    for size in (0.2, -0.2, 0.1, -0.1):
        for name in sets:
            source = steer_ask.ask_path(tmp_path / 'other', 'tiny', 'readout', size, name)
            steer_ask.write_cell(steer_ask.ask_path(new, 'tiny', 'readout', size, name), steer_ask.read_cell(source))
    joined = steer_rerun.roots(new, base, 'tiny', 'ask')
    assert {d for d, root in joined.items() if root == new} == {('readout', s) for s in (0.2, -0.2, 0.1, -0.1)}
    assert not any(d == 'mean_difference' for d, _ in joined)  # not renewed, so not read from the base either
    monkeypatch.setattr(steering, 'build', lambda names: {n: sets[n] for n in names})
    command = ['ask-analyze', '--models', 'tiny', '--datasets', *sets, '--resamples', '200']
    assert (
        behavior_steer.main([*command, '--out-dir', str(tmp_path / 'new'), '--base-dir', str(tmp_path / 'base')]) == 0
    )
    table = pd.read_csv(new / 'ask' / 'tests.csv')
    assert set(table['direction']) == {'readout'} and (table['slope'] < -0.8).all()
    with pytest.raises(ValueError, match='no ask cell'):
        steer_rerun.roots(tmp_path / 'nothing', base, 'tiny', 'ask')


def test_renewed_matched_cells_replace_every_old_one(tmp_path):
    base, new = tmp_path / 'base', tmp_path / 'new'
    planted(base, n=2, controls=3)
    grid = steer_rerun.grid_of(base, 'tiny', [*steering.STAKES, 'matched'], 'ask')
    assert grid['controls'] == 2 and len(grid['cells']) == 4 * 4
    for direction, size in grid['cells']:
        steer_ask.write_cell(steer_ask.ask_path(new, 'tiny', direction, size, 'ambiguous_requests'), [])
    joined = steer_rerun.roots(new, base, 'tiny', 'ask')
    assert ('matched_2', 0.2) not in joined and joined[('matched_1', 0.2)] == new and joined[('random_2', 0.2)] == base


# ---- the box and the price


def base_run(folder, model, cells):
    for direction, size in cells:
        for name in steer_ask.DATASETS:
            for path in (
                steering.run.response_path(folder / 'test' / steering.condition(direction, size), model, name),
                steer_ask.ask_path(folder, model, direction, size, name),
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('')


def test_the_wave_runs_the_two_rerun_stages(box, monkeypatch, tmp_path):  # noqa: F811
    slug = 'Muse-Glimmer-30B'
    names = steering.direction_names(('readout', 'random', 'matched'), 1)
    base_run(tmp_path / 'base', slug, steering.grid([*names, 'mean_difference'], 0.2, halves=False))
    monkeypatch.setattr(wave, 'STEER_OUT', tmp_path / 'base')
    monkeypatch.setattr(wave.registry, 'main_checkout', lambda *a: tmp_path)
    monkeypatch.setattr(wave.registry, 'live', lambda provider, box_id: dict(ENTRY, model=f'meta-models/{slug}'))
    monkeypatch.setattr(wave, 'committed', lambda path: path == f'data/steering_nodefl/{slug}.npz')
    monkeypatch.setattr(wave, 'tear_down', lambda entry: True)
    seen = []
    monkeypatch.setattr(
        wave, 'run_stage', lambda entry, step, command, extra_env=(), timeout_s=None: seen.append((step, command))
    )
    box([0], loaded=True)
    monkeypatch.setattr(wave.registry, 'live', lambda provider, box_id: dict(ENTRY, model=f'meta-models/{slug}'))
    steps = ['runpod', 'pod1', 'steer_readout', 'steer_readout_ask']
    assert wave.main(steps) == 1 and not seen  # refused without --teardown
    assert wave.main([*steps, '--teardown', '--steer-batch-tokens', '262144']) == 0
    (first, respond), (second, ask) = seen
    assert (first, second) == ('steer_readout', 'steer_readout_ask') and {first, second} <= wave.FIT_VERSIONS
    shared = ['--out-dir', 'out/behavior/steering_nodefl', '--directions-dir', 'data/steering_nodefl']
    shared += ['--steered-only', '--size', '0.2', '--directions']
    tail = ['--top-dose-only', '--datasets', 'ambiguous_requests', 'situated_context', 'harmless']
    assert respond[2:] == ['respond', '--model', slug, *shared, 'readout', *tail, '--max-batch-tokens', '262144']
    assert ask[2:] == ['ask', '--model', slug, *shared, 'readout', 'mean_difference', *tail]
    seen.clear()
    assert wave.main([*steps, '--teardown', '--rerun-matched']) == 0
    assert all(command[command.index('matched') + 1 :][:2] == ['--controls', '1'] for _, command in seen)
    monkeypatch.setattr(wave, 'committed', lambda path: False)
    assert wave.main([*steps, '--teardown']) == 1 and len(seen) == 2  # the box would not have the directions


def test_the_plan_counts_the_changed_cells_and_prices_them(tmp_path):
    model = 'gemma-4-31B-it'
    names = steering.direction_names(('readout', 'random', 'matched'), 5)
    base_run(tmp_path / 'base', model, steering.grid([*names, 'mean_difference'], 0.1))
    prompts = sum(len(r) for r in steering.build(steer_ask.DATASETS).values())
    row = steer_rerun.plan([model], tmp_path / 'base', ['readout'], steering.STAKES, tmp_path / 'new').iloc[0]
    assert row['replies'] == 4 * prompts and row['ask_passes'] == 8 * prompts
    setup, steer, replies, ask, usd = steer_rerun.MEASURED[model]
    hours = (setup + 4 * prompts * steer / replies + 2 * ask + steer_rerun.TEARDOWN_S) / 3600
    assert row['box_h'] == pytest.approx(hours) and row['box_usd'] == pytest.approx(hours * usd)
    assert row['judge_usd'] == pytest.approx(4 * prompts * steering_plan.JUDGE_USD_PER_REPLY)
    matched = ['readout', 'matched']
    more = steer_rerun.plan([model], tmp_path / 'base', matched, [*steering.STAKES, 'matched'], tmp_path / 'new').iloc[
        0
    ]
    assert more['replies'] == 12 * prompts and more['ask_passes'] == 16 * prompts
    # a cell already under the new root is not counted again
    cell = tmp_path / 'new' / 'test' / 'readout_+0.1'
    for name, rs in steering.build(steer_ask.DATASETS).items():
        path = steering.run.response_path(cell, model, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(dict(row=r['id'], text='x')) + '\n' for r in rs))
    left = steer_rerun.plan([model], tmp_path / 'base', ['readout'], steering.STAKES, tmp_path / 'new').iloc[0]
    assert left['replies'] == 3 * prompts
