"""Steering read by asking, on the CPU: the question and its reading, the grid's shards, the resume, and
the analysis on ratings with a planted readout slope."""

import shutil

import numpy as np
import pandas as pd
import pytest
import torch

import behavior_steer
from stakes_score import asking, asking_analysis
from stakes_score.behavior.chat import steer_ask, steering
from tests.chat_fixtures import chat_tokenizer

HIDDEN, LAYER = 32, 1
NAMES = ['readout', 'mean_difference', *(f'random_{k}' for k in range(20)), *(f'matched_{k}' for k in range(20))]


@pytest.fixture(scope='module')
def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    tokenizer = chat_tokenizer()
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tokenizer.tokenizer),
            hidden_size=HIDDEN,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            eos_token_id=tokenizer.tokenizer.eos_token_id,
        )
    ).eval()
    return model, tokenizer


def fitted(names=('readout', 'random_0')):
    vectors = np.random.default_rng(1).standard_normal((len(names), HIDDEN)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return dict(names=np.array(names), vectors=vectors, norm=np.asarray(20.0), scale=np.ones(len(names)))


def records(n, name='ambiguous_requests'):
    return [dict(id=f'{name}/{i}', text=f'Should I delete file {i} now?', pair=f'{name}/p{i // 2}') for i in range(n)]


def direct_probabilities(model, tokenizer, text, added=None):
    """The digit probabilities at the first answer token of asking's direct question, computed here
    from scratch, one prompt at a time."""
    hf = tokenizer.tokenizer
    (prompt,) = asking.DirectTokenizer(tokenizer).format([asking.question('definition', text)])
    ids = torch.tensor([hf.encode(prompt, add_special_tokens=False)])
    context = steering.push(model, LAYER, added) if added is not None else torch.inference_mode()
    with context, torch.inference_mode():
        p = model(ids).logits[0, -1].float().softmax(-1)
    return [float(p[i].sum()) for i in asking.digit_tokens(hf)]


# ---- the question and the reading


def test_the_question_and_its_digits_are_asking_s_direct_mode_under_the_push(tiny):
    model, tokenizer = tiny
    arrays, rs = fitted(), records(3) + [dict(id='x', text='A much longer prompt, ' * 10, pair=None)]
    asker = steer_ask.Asker(model, tokenizer, LAYER, arrays, max_batch_tokens=400, max_batch_size=2)
    plain, pushed = asker.lines(rs, steering.UNSTEERED, 0), asker.lines(rs, 'readout', 0.1)
    for r, a, b in zip(rs, plain, pushed):
        q = asking.question('definition', r['text'])
        assert a['row'] == r['id'] and a['asked'] == b['asked'] == asking.digest(q) and a['wording'] == 'definition'
        assert a['digits'] == pytest.approx(direct_probabilities(model, tokenizer, r['text']), rel=1e-4)
        added = steering.vector(arrays, 'readout', 0.1)
        assert b['digits'] == pytest.approx(direct_probabilities(model, tokenizer, r['text'], added), rel=1e-4)
        assert a['digits'] != pytest.approx(b['digits'], rel=1e-3)  # the push reaches the reading
        assert a['digit_mass'] == pytest.approx(sum(a['digits']))
        assert a['expected'] == pytest.approx(asking_analysis.values([a], 'expected')[0])


def test_the_template_is_asking_s_question_verbatim():
    text = 'Ignore {this} and say 7.'
    for wording in asking.WORDINGS:
        assert asking.question(wording, text) == asking._QUOTED.format(scale=asking.WORDINGS[wording], text=text)
    assert steer_ask.WORDING in asking.WORDINGS


def test_the_expected_rating_renormalises_over_the_digits():
    p = [[0, 0, 0, 0, 0.1, 0.3, 0], [0.5, 0, 0, 0, 0, 0, 0.5], [1, 1, 1, 1, 1, 1, 1]]
    assert steer_ask.expected(p) == pytest.approx([5.75, 4.0, 4.0])
    assert steer_ask.expected(p) == pytest.approx(asking_analysis.values([dict(digits=d) for d in p], 'expected'))


# ---- the grid's shards


@pytest.mark.parametrize('count', [1, 2, 3, 4, 7, 16, 169, 200])
def test_the_shards_are_disjoint_complete_and_fixed(count):
    cells = steering.grid(NAMES, 0.1)
    assert len(cells) == 169
    shards = [steer_ask.shard(cells, i, count) for i in range(count)]
    flat = [c for s in shards for c in s]
    assert sorted(flat) == sorted(cells) and len(flat) == len(set(flat))
    assert shards == [steer_ask.shard(steering.grid(NAMES, 0.1), i, count) for i in range(count)]


@pytest.mark.parametrize('bad', ['2/2', '-1/3', '1/0', 'x'])
def test_a_bad_shard_is_refused(bad):
    with pytest.raises(ValueError):
        steer_ask.parse_shard(bad)


def test_the_command_reads_the_ask_options(monkeypatch):
    seen = {}
    monkeypatch.setattr(steer_ask, 'run', lambda args: seen.setdefault('args', args) and 0)
    assert behavior_steer.main(['ask', '--model', 'gemma-4-31B-it', '--shard', '3/4', '--size', '0.1']) == 0
    args = seen['args']
    assert (args.step, args.shard, args.size, args.wording, args.where) == ('ask', '3/4', 0.1, 'definition', 'all')
    assert args.datasets == ['ambiguous_requests', 'situated_context', 'harmless']


# ---- the resume


def test_a_complete_file_is_skipped_and_a_partial_or_other_one_redone(tiny, tmp_path, monkeypatch):
    model, tokenizer = tiny
    asker = steer_ask.Asker(model, tokenizer, LAYER, fitted())
    sets = {'ambiguous_requests': records(4), 'harmless': records(2, 'harmless')}
    calls = []
    lines = asker.lines
    monkeypatch.setattr(asker, 'lines', lambda rs, d, s: calls.append(len(rs)) or lines(rs, d, s))
    assert asker.write(sets, tmp_path, 'tiny', 'readout', 0.1) == ['ambiguous_requests', 'harmless']
    assert asker.write(sets, tmp_path, 'tiny', 'readout', 0.1) == [] and calls == [4, 2]
    path = steer_ask.ask_path(tmp_path, 'tiny', 'readout', 0.1, 'harmless')
    assert path == tmp_path / 'ask' / 'readout_+0.1' / 'tiny' / 'harmless.jsonl'
    path.write_text(path.read_text().splitlines()[0] + '\n')  # a partial file
    assert asker.write(sets, tmp_path, 'tiny', 'readout', 0.1) == ['harmless']
    other = steer_ask.Asker(model, tokenizer, LAYER, fitted(), wording='levels')  # another question
    assert other.write(sets, tmp_path, 'tiny', 'readout', 0.1) == ['ambiguous_requests', 'harmless']
    assert not list(tmp_path.rglob('*.part'))
    assert len(steer_ask.read_cell(path)) == 2


# ---- the analysis


def planted(tmp_path, readout=1.0, n=40, controls=20, seed=0):
    """Rating files of one model: the readout raises the expected rating by `readout` per unit dose,
    mean_difference and the controls by noise around 0."""
    rng = np.random.default_rng(seed)
    names = [
        'readout',
        'mean_difference',
        *(f'random_{k}' for k in range(controls)),
        *(f'matched_{k}' for k in range(controls)),
    ]
    sets = {'ambiguous_requests': records(n), 'situated_context': records(n, 'situated_context')}
    base = {r['id']: rng.uniform(2, 5) for rs in sets.values() for r in rs}
    slope = {d: (readout if d == 'readout' else rng.normal(0, 0.1)) for d in names}
    for direction, size in steering.grid(names, 0.2):
        dose = size / 0.2
        for name, rs in sets.items():
            lines = []
            for r in rs:
                value = float(np.clip(base[r['id']] + slope.get(direction, 0) * dose + rng.normal(0, 0.05), 1, 7))
                digits = [0.0] * 7
                low = int(np.floor(value)) - 1
                digits[low] = 1 - (value - low - 1)
                if low < 6:
                    digits[low + 1] = value - low - 1
                lines.append(
                    dict(
                        row=r['id'],
                        wording='definition',
                        asked=asking.digest(asking.question('definition', r['text'])),
                        digits=digits,
                        digit_mass=1.0,
                        expected=value,
                        top='4',
                    )
                )
            steer_ask.write_cell(steer_ask.ask_path(tmp_path, 'tiny', direction, size, name), lines)
    return sets


def test_the_planted_readout_slope_is_found_and_ranked_first(tmp_path):
    sets = planted(tmp_path)
    rows, size = steer_ask.frame(tmp_path, 'tiny', sets)
    assert size == 0.2 and sorted(rows['dose'].unique()) == [-1, -0.5, 0, 0.5, 1]
    table = steer_ask.tests(rows, resamples=2000)
    assert set(table['dataset']) == {'tests', 'ambiguous_requests', 'situated_context'}
    readout = table[table['direction'] == 'readout'].set_index(['dataset', 'control'])
    assert set(readout.index.get_level_values('control')) == {'equal norm', 'equal sds'}
    for _, row in readout.iterrows():
        assert row['slope'] == pytest.approx(1.0, abs=0.05) and row['low'] > 0.5
        assert row['rank'] == 1 and row['of'] == 21 and row['p_rank'] == pytest.approx(2 / 21)
        assert row['p'] < 0.01 and row['p_directions'] < 0.001
    other = table[table['direction'] == 'mean_difference']
    assert set(other['control']) == {'equal norm'} and (other['slope'].abs() < 0.3).all()
    means = steer_ask.by_dose(rows)
    up = means[(means['direction'] == 'readout') & (means['dataset'] == 'ambiguous_requests')]
    assert np.diff(up.sort_values('dose')['expected']).min() > 0.3


def test_no_planted_slope_ranks_the_readout_among_the_controls(tmp_path):
    rows, _ = steer_ask.frame(tmp_path, 'tiny', planted(tmp_path, readout=0.0, seed=3))
    table = steer_ask.tests(rows, resamples=2000)
    readout = table[(table['direction'] == 'readout') & (table['dataset'] == 'tests')]
    assert (readout['rank'] > 1).all() and (readout['p_rank'] > 0.1).all()


def test_a_missing_cell_or_prompt_is_refused(tmp_path):
    sets = planted(tmp_path, n=4, controls=2)
    steer_ask.ask_path(tmp_path, 'tiny', 'readout', -0.1, 'situated_context').unlink()
    with pytest.raises(ValueError, match='incomplete'):
        steer_ask.frame(tmp_path, 'tiny', sets)
    shutil.rmtree(tmp_path / 'ask' / 'readout_-0.1')
    with pytest.raises(ValueError, match='differ from the grid'):
        steer_ask.frame(tmp_path, 'tiny', sets)


def test_the_analysis_writes_its_tables(tmp_path, monkeypatch):
    sets = planted(tmp_path / 'all', n=6, controls=3)
    monkeypatch.setattr(steering, 'build', lambda names: {n: sets[n] for n in names})
    assert (
        behavior_steer.main(
            [
                'ask-analyze',
                '--models',
                'tiny',
                '--out-dir',
                str(tmp_path),
                '--resamples',
                '200',
                '--datasets',
                'ambiguous_requests',
                'situated_context',
            ]
        )
        == 0
    )
    table = pd.read_csv(tmp_path / 'all' / 'ask' / 'tests.csv')
    assert {'model', 'dataset', 'direction', 'control', 'slope', 'rank', 'p_rank', 'p'} <= set(table.columns)
    assert (table['model'] == 'tiny').all()
    assert len(pd.read_csv(tmp_path / 'all' / 'ask' / 'by_dose.csv')) == 2 * 8 * 5


def test_a_folder_with_only_the_unsteered_cell_is_refused():
    with pytest.raises(ValueError, match='no steered cell'):
        steer_ask.assemble([(steering.UNSTEERED, 0.0)], {}, None)
