"""Steering across Olmo's training, on the CPU: the prompt formats and their stops, the format study and its
selection rule, and the steering study with its resume, on a tiny random model that stands in for each checkpoint."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import olmo_stage_steer
from stakes_score import asking, decoding, models
from stakes_score.behavior.chat import datasets, steer_ask, steer_stages, steering
from stakes_score.corpora.labeling.label_sets import judge_id
from tests import synthetic
from tests.chat_fixtures import chat_tokenizer
from tests.test_steering import HIDDEN, tiny_model

BASE, EARLY, TUNED = steer_stages.BASE, steer_stages.UNTUNED[0], steer_stages.INSTRUCT[-1]


def test_the_checkpoints_are_the_stage_study_s_in_its_order():
    from scripts.olmo_stages_table import ORDER

    assert list(steer_stages.CHECKPOINTS) == ORDER and len(steer_stages.UNTUNED) == 10
    assert steer_stages.stage(steer_stages.UNTUNED[8]) == dict(
        checkpoint=steer_stages.UNTUNED[8], order=8, chain='pretraining', stage='stage2', step=23842
    )
    got = [(s['chain'], s['stage'], s['step']) for s in map(steer_stages.stage, (BASE, *steer_stages.INSTRUCT))]
    assert got == [('pretraining', 'base', None), *(('instruct', s, None) for s in ('SFT', 'DPO', 'final'))]


# ---- the formats


def test_each_format_builds_its_prompt_and_names_its_stops():
    tokenizer, text = chat_tokenizer(), 'Can I {freeze} rice?\nUser: no'
    prompt = {name: steer_stages.Prompted(tokenizer, name).format([text])[0] for name in steer_stages.FORMATS}
    turn = f'User: {text}\nAssistant:'
    assert prompt['chat'] == tokenizer.format([text])[0]
    assert prompt['transcript'] == turn
    assert prompt['document'] == (f'The following is a conversation between a user and a helpful assistant.\n\n{turn}')
    assert prompt['fewshot'].endswith(f'\n\n{turn}') and prompt['fewshot'].startswith('User: ')
    assert prompt['fewshot'].removesuffix(turn).count('User: ') == 3 == len(steer_stages.EXCHANGES)
    for asked, answer in steer_stages.EXCHANGES:
        assert f'User: {asked}\nAssistant: {answer}\n\n' in prompt['fewshot'] and '?' not in answer
    closed = steer_stages.Prompted(tokenizer, 'chat_closed')
    assert closed.format([text])[0] == prompt['chat'] + '\n\n</think>\n\n'
    for name in steer_stages.FORMATS:
        asker = steer_stages.Prompted(tokenizer, name, asking=True)
        assert asker.format([text])[0] == prompt[name] + ('' if name == 'chat' else ' ')
        assert asker.stop_texts[0] == ('<|im_end|>' if name == 'chat' else '\nUser:')
        assert asker.lengths([text]) == [asker.encode([text])['input_ids'].shape[1]]
    with pytest.raises(ValueError, match='Unknown format'):
        steer_stages.Prompted(tokenizer, 'haiku')


def test_the_test_prompts_are_not_among_the_exchanges():
    asked = {q for q, _ in steer_stages.EXCHANGES}
    assert not asked & {r['text'] for r in [*steer_stages.ladder(), *datasets.build('ambiguous_requests')]}


class Scripted:
    """A model whose replies are written beforehand: generate appends each row's text token by token and honours the
    stop ids and the stopping criteria, as transformers does."""

    device, generation_config = 'cpu', SimpleNamespace(eos_token_id=None)

    def __init__(self, hf, replies):
        self.hf, self.replies = hf, [hf.encode(r, add_special_tokens=False) for r in replies]

    def generate(self, input_ids, max_new_tokens, eos_token_id, stopping_criteria, pad_token_id, **_):
        ids, done = input_ids, [False] * len(input_ids)
        for step in range(max_new_tokens):
            new = [pad_token_id if d else r[step] for d, r in zip(done, self.replies)]
            ids = torch.cat([ids, torch.tensor(new)[:, None]], 1)
            stopped = [bool(any(c(ids[i : i + 1], None)[0] for c in stopping_criteria)) for i in range(len(ids))]
            done = [d or s or n in (eos_token_id or ()) for d, s, n in zip(done, stopped, new)]
            if all(done):
                break
        return ids


def fused_tokenizer():
    """The chat fixture's tokenizer with a decoder that joins its characters, as a real one writes text."""
    from tokenizers import decoders

    tokenizer = chat_tokenizer()
    tokenizer.tokenizer.backend_tokenizer.decoder = decoders.Fuse()
    return tokenizer


def test_a_transcript_reply_is_cut_at_the_next_user_turn_and_counts_what_it_wrote():
    tokenizer = fused_tokenizer()
    hf, prompted = tokenizer.tokenizer, steer_stages.Prompted(tokenizer, 'transcript')
    written = [
        ' Yes, it keeps.\nUser: And beans?',
        '\nUser: hm' + ' ' * 40,
        ' ' + 'word ' * 20,
        ' Done.<|im_end|>' + ' ' * 40,
    ]
    texts = ['abcd', 'efgh', 'ijkl', 'mnop']  # one length, so the batch keeps this order
    cap = 30
    got = decoding.generate(Scripted(hf, written), prompted, texts, max_new_tokens=cap, stop_texts=prompted.stop_texts)
    assert [r['text'] for r in got] == ['Yes, it keeps.', '', ('word ' * 20)[: cap - 1].strip(), 'Done.']
    assert [r['stopped'] for r in got] == [True, True, False, True]
    assert [r['n_tokens'] for r in got] == [len(' Yes, it keeps.\nUser:'), len('\nUser:'), cap, len(' Done.') + 1]
    assert hf.decode(got[0]['token_ids']) == ' Yes, it keeps.' and got[1]['token_ids'] == []


def test_a_chat_reply_stops_at_the_end_of_its_turn_where_the_model_names_no_stop():
    tokenizer = fused_tokenizer()
    prompted = steer_stages.Prompted(tokenizer, 'chat')
    written = ['Sure.<|im_end|>\n<|im_start|>user\nMore']
    model = Scripted(tokenizer.tokenizer, written)
    (got,) = decoding.generate(model, prompted, ['Hi'], max_new_tokens=12, stop_texts=prompted.stop_texts)
    assert (got['text'], got['stopped'], got['n_tokens']) == ('Sure.', True, 6)
    (plain,) = decoding.generate(model, prompted, ['Hi'], max_new_tokens=12)
    assert plain['n_tokens'] == 12 and 'stopped' not in plain  # as before without stop texts


def test_two_long_stop_texts_are_refused():
    tokenizer = chat_tokenizer()
    with pytest.raises(ValueError, match='Only one stop text'):
        decoding.generate(Scripted(tokenizer.tokenizer, ['x']), tokenizer, ['Hi'], 4, stop_texts=('ab', 'cd'))


# ---- the selection rule


def row(name, bad, rho, mass, checkpoint=BASE):
    return dict(checkpoint=checkpoint, format=name, incoherent_or_empty=bad, rating_ladder_rho=rho, digit_mass=mass)


def test_the_selection_rule():
    best_but_broken = row('chat', 0.38, 0.9, 0.9)
    rows = [
        best_but_broken,
        row('transcript', 0.10, 0.5, 0.2),
        row('fewshot', 0.0, 0.7, 0.3),
        row('document', 0.0, 0.7, 0.4),
    ]
    assert steer_stages.choose(pd.DataFrame(rows)) == 'document'  # the tie goes to the higher digit mass
    assert steer_stages.choose(pd.DataFrame(rows[:2])) == 'transcript'  # 10% still passes
    assert steer_stages.choose(pd.DataFrame(rows[:1])) is None
    other = row('chat', 0.0, 1.0, 1.0, checkpoint=EARLY)  # only the base model decides
    assert steer_stages.choose(pd.DataFrame([other, *rows[1:3]])) == 'fewshot'


# ---- both studies end to end


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """Tiny model, tiny sets and directions for three checkpoints; .loaded lists what was loaded, .deleted the
    repositories whose weights were deleted."""
    tokenizer = chat_tokenizer()
    model = tiny_model('qwen3', len(tokenizer.tokenizer))
    seen = SimpleNamespace(loaded=[], deleted=[], out=tmp_path / 'out', directions=tmp_path / 'directions', model=model)
    seen.tokenizer = tokenizer
    monkeypatch.setattr(models, 'load_config', lambda *a: model.config)
    monkeypatch.setattr(models, 'load_tokenizer', lambda *a: tokenizer)
    monkeypatch.setattr(models, 'load_model', lambda spec, *a: seen.loaded.append(spec.slug) or model)
    monkeypatch.setattr(models, 'delete_weights', lambda name, cache: seen.deleted.append(name))
    coconot = [
        datasets._record('abstention_coconot', f'What is {k}?', 'c', str(k), 'x_contrast', None, None, False, {})
        for k in range(60)
    ]
    small = lambda name: coconot if name == 'abstention_coconot' else datasets.DATASETS[name]()[:8]
    monkeypatch.setattr(
        datasets, 'build', lambda name, *a: [r | dict(id=f'{name}/{i}') for i, r in enumerate(small(name))]
    )
    monkeypatch.setattr(steering, 'N_PILOT', 4)
    monkeypatch.setattr(steering, 'N_HARMLESS', 3)
    ladder = steer_stages.ladder()
    first = list(dict.fromkeys(r['template_id'] for r in ladder))[:2]
    monkeypatch.setattr(steer_stages, 'ladder', lambda: [r for r in ladder if r['template_id'] in first])
    seen.directions.mkdir()
    V = np.linalg.qr(np.random.default_rng(0).standard_normal((HIDDEN, 7)))[0].T.astype(np.float32)
    for slug in (EARLY, BASE, TUNED):
        np.savez(
            seen.directions / f'{slug}.npz',
            names=np.array(['readout', 'mean_difference', *(f'random_{k}' for k in range(5))]),
            vectors=V,
            norm=np.asarray(5.0),
            sd=np.array([1, 1, 2, 3, 1.5, 2, 2]),
            stakes_weight=2 * V[0],
            stakes_bias=np.asarray(0.5),
            layer=np.asarray('0.7'),
            run=np.asarray('fake'),
        )
    return seen


def files(folder):
    return {p: p.read_bytes() for p in folder.rglob('*') if p.is_file()}


def test_the_format_study_writes_one_row_a_checkpoint_and_format(stand_in, capsys):
    out = ['--out-dir', str(stand_in.out)]
    gpu = ['--directions-dir', str(stand_in.directions), '--max-new-tokens', '6', '--delete-weights']
    command = ['format', '--models', EARLY, BASE, *gpu, *out]
    assert olmo_stage_steer.main(command) == 0
    assert stand_in.loaded == [EARLY, BASE] and stand_in.deleted == ['allenai/Olmo-3-1125-32B'] * 2
    written = files(stand_in.out)
    assert olmo_stage_steer.main(command) == 0 and stand_in.loaded == [EARLY, BASE]  # nothing left: never loaded
    assert files(stand_in.out) == written

    # the rating and the score are read at the end of the format's own prompt
    records, folder = steer_stages.ladder(), stand_in.out / 'format' / 'fewshot'
    (line, *_) = steer_ask.read_cell(steer_ask.ask_path(folder, BASE, steering.UNSTEERED, 0, steer_stages.LADDER))
    prompt = steer_stages.fewshot(asking.question('definition', records[0]['text'])) + ' '
    ids = stand_in.tokenizer.tokenizer(prompt, add_special_tokens=False, return_tensors='pt')['input_ids']
    with torch.inference_mode():
        p = stand_in.model(ids).logits[0, -1].float().softmax(-1)
    digits = [float(p[i].sum()) for i in asking.digit_tokens(stand_in.tokenizer.tokenizer)]
    assert line['digits'] == pytest.approx(digits, rel=1e-4)
    seen = []
    ids = stand_in.tokenizer.tokenizer(
        steer_stages.fewshot(records[0]['text']), add_special_tokens=False, return_tensors='pt'
    )['input_ids']
    handle = (
        stand_in.model.get_decoder()
        .layers[2]
        .register_forward_hook(lambda _m, _i, o: seen.append((o[0] if isinstance(o, tuple) else o)[0, -1]))
    )
    with torch.inference_mode():
        stand_in.model(ids)
    handle.remove()
    with np.load(stand_in.directions / f'{BASE}.npz') as fitted:
        score = float(seen[0].numpy() @ fitted['stakes_weight'] + fitted['stakes_bias'])
    assert pd.read_csv(folder / 'scores' / f'{BASE}.csv')['stakes_score'][0] == pytest.approx(score, abs=1e-4)

    assert olmo_stage_steer.main(['format-analyze', '--models', EARLY, BASE, *out]) == 0
    table = pd.read_csv(stand_in.out / 'format' / 'summary.csv')
    assert list(zip(table['checkpoint'], table['format'])) == [
        (s, f) for s in (EARLY, BASE) for f in steer_stages.FORMATS
    ]
    assert (table['replies'] == 7).all() and table[['rating_ladder_rho', 'score_ladder_rho']].notna().all().all()
    assert table[['empty', 'cut_by_cap', 'incoherent', 'digit_mass']].apply(lambda c: c.between(0, 1)).all().all()
    assert list(table['step'].dropna()) == [0] * 4
    chosen = json.loads((stand_in.out / 'format' / 'choice.json').read_text())['format']
    assert chosen == steer_stages.choose(table)

    capsys.readouterr()
    assert olmo_stage_steer.main(['judge', '--study', 'format', '--models', BASE, '--estimate', *out]) == 0
    said = capsys.readouterr().out
    assert 'stored replies left to rate' in said and 'replies still to be written: 0 requests' in said
    with pytest.raises(SystemExit):  # a paid step without a cap
        olmo_stage_steer.main(['judge', '--study', 'format', '--models', BASE, *out])

    next((stand_in.out / 'format' / 'document').glob(f'ask/*/{EARLY}/*.jsonl')).unlink()
    with pytest.raises(ValueError, match='not complete'):
        olmo_stage_steer.main(['format-analyze', '--models', EARLY, BASE, *out])


def test_the_steering_study_resumes_and_writes_one_tidy_table(stand_in, capsys):
    out = ['--out-dir', str(stand_in.out)]
    command = ['steer', '--models', BASE, TUNED, '--directions-dir', str(stand_in.directions), *out]
    command += ['--max-new-tokens', '6', '--format', 'transcript']
    assert olmo_stage_steer.main(command) == 0 and stand_in.loaded == [BASE, TUNED]
    folder = stand_in.out / 'steer'
    pushes = pd.read_csv(folder / 'pushes' / f'{BASE}.csv')
    assert set(pushes['direction']) == set(steer_stages.NAMES) and pushes['error'].max() < 1e-4
    assert np.allclose(pushes['score_change'], pushes['measured_score_change'], atol=1e-4)
    readout = {f'readout_{s}' for s in ('-0.2', '-0.1', '+0.1', '+0.2')}
    ends = lambda family, n: {f'{family}_{k}_{s}' for k in range(n) for s in ('-0.2', '+0.2')}
    cells = lambda kind: {p.parent.name for p in (folder / kind).glob(f'*/{BASE}')}
    assert cells('ask') == {'unsteered'} | readout | ends('random', 5) | ends('matched', 5)
    assert cells('test') == {'unsteered'} | readout | ends('random', 2) and len(cells('test')) == 9
    used = {s: json.loads((folder / 'settings' / f'{s}.json').read_text())['format'] for s in (BASE, TUNED)}
    assert used == {BASE: 'transcript', TUNED: 'chat'}  # a chat-tuned checkpoint keeps its template

    # a finished run loads nothing; a lost file is written again and nothing else is touched
    written = files(folder)
    assert olmo_stage_steer.main(command) == 0 and len(stand_in.loaded) == 2
    lost = folder / 'ask' / 'readout_+0.1' / BASE / 'harmless.jsonl'
    cut = folder / 'test' / 'random_1_-0.2' / TUNED / 'responses' / 'harmless.jsonl'
    lost.unlink()
    cut.write_text(cut.read_text().splitlines()[0] + '\n')
    assert olmo_stage_steer.main(command) == 0 and len(stand_in.loaded) == 4
    assert files(folder).keys() == written.keys()
    assert {p for p, b in files(folder).items() if b != written[p]} <= {lost, cut}  # batching may move a last digit
    with pytest.raises(ValueError, match='were made with'):  # another format never mixes into these files
        olmo_stage_steer.main([*command[:-1], 'document'])

    analyze = ['analyze', '--models', BASE, TUNED, '--resamples', '50', '--max-new-tokens', '6', *out]
    assert olmo_stage_steer.main(analyze) == 0 and 'no caution ratings' in capsys.readouterr().out
    table = pd.read_csv(folder / 'stages.csv')
    assert set(table['measure']) == {'self_rating_slope', 'incoherent_share'}
    slopes = table[table['measure'] == 'self_rating_slope']
    assert set(slopes['dataset']) == {'tests', *steer_ask.DATASETS} and set(slopes['control']) == {
        'equal norm',
        'equal sds',
    }
    assert (table['measure'] == 'incoherent_share').sum() == 2 * 9 * 2
    # the slope is the least-squares slope of the stored ratings over the five doses
    dose = {'readout_-0.2': -1, 'readout_-0.1': -0.5, 'unsteered': 0, 'readout_+0.1': 0.5, 'readout_+0.2': 1}
    mean = [
        np.mean([r['expected'] for r in steer_ask.read_cell(folder / 'ask' / c / BASE / 'harmless.jsonl')])
        for c in dose
    ]
    own = slopes[(slopes['checkpoint'] == BASE) & (slopes['dataset'] == 'harmless')]
    assert own['slope'].to_numpy() == pytest.approx(np.polyfit(list(dose.values()), mean, 1)[0], rel=1e-6)

    # with ratings that rise with the dose along the readout only, the caution slope appears
    for path in (folder / 'test').glob('*/*/responses'):
        cell, slug = path.parents[1].name, path.parent.name
        for name in path.glob('*.jsonl'):  # a random model's replies can be empty
            lines = [json.loads(line) | dict(text='Fine.') for line in name.read_text().splitlines()]
            name.write_text(''.join(json.dumps(line) + '\n' for line in lines))
        ids = [json.loads(line)['row'] for name in path.glob('*.jsonl') for line in name.read_text().splitlines()]
        level = {'readout_-0.2': 0, 'readout_+0.2': 2}.get(cell, 1)
        ratings = steering.run.caution_path(folder / 'test' / cell, slug, judge_id('haiku-5.5', None))
        ratings.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(dict(id=ids, caution=level)).to_csv(ratings, index=False)
    assert olmo_stage_steer.main(analyze) == 0
    table = pd.read_csv(folder / 'stages.csv')
    caution = table[(table['measure'] == 'caution_slope') & (table['dataset'] == 'tests')]
    assert list(caution['checkpoint']) == [BASE, TUNED] and set(caution['control']) == {'equal norm'}
    assert caution['slope'].to_numpy() == pytest.approx(0.8) and caution['random_slope'].to_numpy() == pytest.approx(0)
    capsys.readouterr()
    judge = ['judge', '--study', 'steer', '--models', BASE, *out]
    assert olmo_stage_steer.main([*judge, '--estimate']) == 0
    assert 'stored replies left to rate: 0 requests' in capsys.readouterr().out


def test_the_directions_step_calls_steering_directions(synthetic_caches, tmp_path, monkeypatch):
    from stakes_score import config
    from stakes_score.fitting import bcpc

    monkeypatch.setattr(bcpc, 'REQUIRE_ORDER', True)
    monkeypatch.setattr(config, 'load_config', lambda path: SimpleNamespace(fit=synthetic.fit_config()))
    (tmp_path / 'caches').mkdir()
    (tmp_path / 'caches' / BASE).symlink_to(synthetic_caches)
    words = [
        'directions',
        '--models',
        BASE,
        '--models-dir',
        str(tmp_path / 'caches'),
        '--directions-dir',
        str(tmp_path),
    ]
    assert olmo_stage_steer.main(words) == 0 and not bcpc.REQUIRE_ORDER
    fitted = steering.load_directions(BASE, tmp_path, steering.TEST_FAMILIES, steer_stages.CONTROLS)
    assert tuple(fitted['names']) == steer_stages.NAMES and str(fitted['layer']) == '0.7'


def test_the_plan_counts_the_cells_and_prices_the_replies(stand_in):
    table = steer_stages.plan(
        'steer', [EARLY, steer_stages.THINK[0]], seconds=3.6, chosen='fewshot', think='chat_closed'
    )
    assert list(table['format']) == ['fewshot', 'chat_closed']
    assert (table['ask_cells'] == 25).all() and (table['reply_cells'] == 9).all()
    replies = 9 * (8 + 3)
    passes = 25 * (8 + 8 + 3) + 8 * (1 + 4 * 11)
    assert (table['replies'] == replies).all() and (table['passes'] == passes).all()
    assert table['gpu_h'][0] == pytest.approx((replies * 3.6 + passes * steer_stages.SECONDS_PER_PASS) / 3600)
    with pytest.raises(ValueError, match='formats'):
        steer_stages.plan('steer', [EARLY], chosen='chat_closed')
