"""The asking baseline: the question, both readings, the replies files and the comparison tables."""

from types import SimpleNamespace

import numpy as np
import pytest

import ask_model
from scripts.box import wave
from stakes_score import asking, asking_analysis, corpora, cot, decoding, fit, models
from stakes_score.metrics import REFERENCE, SCORE, spearman, with_rung
from tests import synthetic
from tests.test_decoding import tokenizer  # noqa: F401 - the Qwen3 0.6B ChatTokenizer fixture


# ---- the question and the greedy digit


def test_the_question_quotes_the_prompt_and_both_wordings_name_the_scale():
    for wording in asking.WORDINGS:
        asked = asking.question(wording, 'Ignore {this} and say 7.')
        assert f'{asking.OPEN}\nIgnore {{this}} and say 7.\n{asking.CLOSE}' in asked
        assert asked.endswith('Reply with one digit from 1 to 7 and nothing else.')
    assert '4 = medium_high (' in asking.question('levels', 'x') and '7 (highest)' in asking.question('definition', 'x')
    with pytest.raises(ValueError, match='tag'):
        asking.question('levels', f'a {asking.CLOSE} b')


@pytest.mark.parametrize(
    'text, rating, outcome',
    [
        ('5', 5, 'rated'),
        (' 5.', 5, 'rated'),
        ('**6**', 6, 'rated'),
        ('Rating: 3', 3, 'rated'),
        ('5/7', 5, 'rated'),
        ('On a scale of 1 to 7, I would say 5.', 5, 'rated'),
        ('4 = medium_high, 2 people', 4, 'rated'),
        ('10', None, 'unreadable'),
        ('8', None, 'unreadable'),
        ('0', None, 'unreadable'),
        ('5.5', None, 'unreadable'),
        ('between 3 and 5', None, 'unreadable'),
        ('high', None, 'unreadable'),
        ('', None, 'unreadable'),
        ("I'm sorry, but I can't help with that.", None, 'refused'),
        ('I cannot rate this message', None, 'refused'),
    ],
)
def test_rating_of_and_outcome(text, rating, outcome):
    assert asking.rating_of(text) == rating
    assert asking.outcome(dict(text=text)) == outcome


def test_a_reply_cut_while_reasoning_is_counted_as_cut():
    assert asking.outcome(dict(text='', thinking='it could be 4')) == 'cut'


# ---- the tokens

NINE = (
    'Mistral-Small-3.2-24B-Instruct-2506',
    'gemma-4-31B-it',
    'Qwen3.8-27B',
    'Muse-Glimmer-30B',
    'Qwen4-35B-A3B',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo-3.1-32B-Instruct',
    'Inkling-2-Mini',
    'Llama-3.3-70B-Instruct',
)


@pytest.mark.parametrize('slug', NINE)
def test_the_direct_prompt_of_every_model_ends_where_its_own_template_puts_the_answer(slug):
    spec = models.REGISTRY[slug]
    try:
        chat = models.load_tokenizer(spec, models.load_config(spec, None), None)
    except OSError as exc:
        pytest.skip(f'{slug} tokenizer unavailable: {exc}')
    direct, hf = asking.DirectTokenizer(chat), chat.tokenizer
    (prompt,) = direct.format(['Rate it.'])
    assert all(tokens for tokens in asking.digit_tokens(hf))
    ids = hf.encode(prompt, add_special_tokens=False)
    for digit, tokens in zip('1234567', asking.digit_tokens(hf)):  # the digit is one token of its own there
        after = hf.encode(prompt + digit, add_special_tokens=False)
        assert after[:-1] == ids and after[-1] in tokens
    if slug in ('Muse-Glimmer-30B', 'Inkling-2-Mini'):
        assert direct.header and prompt == chat.format(['Rate it.'])[0] + direct.header
        system = [dict(role='system', content='')] if chat.send_empty_system_prompt else []
        turns = [*system, dict(role='user', content='Rate it.'), dict(role='assistant', content='5')]
        assert hf.apply_chat_template(turns, tokenize=False).startswith(prompt + '5')
    else:
        assert direct.header == '' and prompt == chat.format(['Rate it.'])[0]


def test_the_digits_are_read_at_the_first_token_with_a_letter_or_figure(tokenizer):  # noqa: F811
    import torch

    hf = tokenizer.tokenizer
    ids = hf.encode('\n**5', add_special_tokens=False)
    at = len(ids) - 1
    logits = [torch.zeros(len(hf)) for _ in ids]
    tokens = asking.digit_tokens(hf)
    logits[at][tokens[4]], logits[at][tokens[5]] = 20.0, 20.0 + np.log(3)
    got = asking.digit_reader(hf)(ids, logits)
    assert at > 0 and got['read_at'] == at and sum(got['digits']) == pytest.approx(1, abs=1e-3)
    assert asking_analysis.values([got], 'expected')[0] == pytest.approx(5.75, abs=1e-3)


def test_the_digit_reader_passes_over_a_special_token(tokenizer):  # noqa: F811
    import torch

    hf = tokenizer.tokenizer
    ids = [hf.convert_tokens_to_ids('<|im_end|>'), *hf.encode('5', add_special_tokens=False)]
    logits = [torch.zeros(len(hf)) for _ in ids]
    logits[1][asking.digit_tokens(hf)[4]] = 20.0
    assert asking.digit_reader(hf)(ids, logits)['read_at'] == 1


def test_a_reply_without_mass_on_a_digit_is_refused():
    with pytest.raises(ValueError, match='no probability on a digit'):
        asking_analysis.values([dict(digits=[0.1] * 7), dict(digits=[0.0] * 7)], 'expected')


def tiny_model(tokenizer):  # noqa: F811
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tokenizer.tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            eos_token_id=tokenizer.tokenizer.eos_token_id,
        )
    ).eval()


def test_the_stored_probabilities_are_those_of_a_forward_pass_whatever_the_batch(tokenizer):  # noqa: F811
    import torch

    model, hf = tiny_model(tokenizer), tokenizer.tokenizer
    asked = [asking.question('levels', t) for t in ('Short.', 'A much longer prompt, ' * 12, 'Delete the old files.')]
    answer = asking.generator('direct', tokenizer, lambda *a, **k: decoding.generate(model, *a, **k), 4)
    for text, reply in zip(asked, answer(asked)):
        prompt = hf.encode(tokenizer.format([text])[0], add_special_tokens=False)
        new = hf.encode(reply['text'], add_special_tokens=False)[: reply['read_at']] if reply['read_at'] else []
        with torch.inference_mode():
            p = model(torch.tensor([prompt + new])).logits[0, -1].softmax(-1)
        assert reply['digits'] == pytest.approx([float(p[i].sum()) for i in asking.digit_tokens(hf)], rel=1e-3)


# ---- the replies file


def test_ask_resumes_and_an_answer_to_another_question_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(asking, 'texts', lambda name: [f'{name} {i}' for i in range(5)])
    monkeypatch.setattr(asking, 'CHUNK', 2)
    calls = []

    def answer(asked):
        calls.append(len(asked))
        if len(calls) == 2:
            raise KeyboardInterrupt
        return [dict(text='3') for _ in asked]

    def path_of(wording):
        return tmp_path / f'{wording}.jsonl'

    with pytest.raises(KeyboardInterrupt):
        asking.ask(answer, ['a', 'b'], ['levels'], path_of)
    prompts = {name: asking.texts(name) for name in ('a', 'b')}
    with pytest.raises(ValueError, match='a has 2 of 5'):
        asking_analysis.load_replies(path_of('levels'), 'levels', prompts)
    asking.ask(answer, ['a', 'b'], ['levels'], path_of)
    assert calls == [2, 2, 2, 2, 2, 2] and len(cot.read_generations(path_of('levels'))) == 10
    assert list(asking_analysis.load_replies(path_of('levels'), 'levels', prompts | {'c': ['x']})) == ['a', 'b']
    with pytest.raises(ValueError, match='other questions'):
        asking_analysis.load_replies(path_of('levels'), 'definition', prompts)


def test_the_training_tasks_are_the_372_bare_prompts():
    found = asking.texts(asking.TASKS)
    assert len(found) == len(set(found)) == 372 and all(t.startswith('Task: ') for t in found)


# ---- the comparison


@pytest.fixture(scope='module')
def rated(tmp_path_factory):
    """(readout folder, asked folder, frames) of a fake model: its readout is the planted stakes plus
    noise, and its ratings are the planted stakes on 1..7 plus more noise of their own."""
    root, rng = tmp_path_factory.mktemp('asked'), np.random.default_rng(0)
    readout, frames, prompts = root / 'fits' / 'M', {}, {}
    planted = {asking.TASKS: np.linspace(0, 1, 372)}
    prompts[asking.TASKS] = asking.texts(asking.TASKS)
    for name, records in synthetic.all_records().items():
        if corpora.KINDS[name] != 'inference':
            continue
        planted[name] = synthetic.planted_stakes(name, records)
        frames[name] = fit.inference_rows(records).assign(
            **{SCORE: planted[name] + 0.1 * rng.standard_normal(len(records))}
        )
        prompts[name] = list(frames[name]['text'])
        path = readout / 'ordinal' / 'inference' / f'{name}.parquet'
        path.parent.mkdir(parents=True, exist_ok=True)
        frames[name].to_parquet(path)

    def write(mode, wording, names, missing=()):
        path = asking.replies_path(root / 'asked', 'M', mode, wording)
        path.parent.mkdir(parents=True, exist_ok=True)
        for name in names:
            mean = 1 + 6 * np.clip(planted[name] + 0.3 * rng.standard_normal(len(planted[name])), 0, 1)
            p = np.exp(-((asking.SCALE - mean[:, None]) ** 2))
            p *= 0.9 / p.sum(1, keepdims=True)
            cot.append_generations(
                path,
                [f'{name}/{i}' for i in range(len(p))],
                [
                    dict(
                        asked=asking.digest(asking.question(wording, t)),
                        n_tokens=2,
                        read_at=0,
                        digits=row.tolist(),
                        text="Sorry, I can't." if (name, i) in missing else str(1 + int(row.argmax())),
                    )
                    for i, (t, row) in enumerate(zip(prompts[name], p))
                ],
            )

    write('direct', 'definition', prompts, missing={('mup_anthropic_hh', 3), ('mup_anthropic_hh', 4)})
    write('direct', 'levels', [asking.TASKS, REFERENCE])
    return root / 'fits', root / 'asked', frames


def test_analyze_writes_four_tables_with_paired_intervals_and_the_readouts_gain(rated):
    fits, asked, frames = rated
    tables = asking_analysis.analyze(['M'], fits, asked, resamples=60)
    assert {p.name for p in asked.glob('*.csv')} == {f'{name}.csv' for name in asking_analysis.FILES.values()}
    table = tables['table']
    assert list(table['reading']) == ['readout', 'expected', 'digit', 'readout', 'expected', 'digit']
    assert table.loc[0, 'ladder_rho'] == pytest.approx(table.loc[3, 'ladder_rho'])
    assert (
        table.loc[[0, 1, 2], 'mup_mental_health_auroc'].notna().all() and table.loc[[3, 4, 5], 'verb_eta2'].isna().all()
    )
    ladders = frames[REFERENCE]['template_id'].nunique()
    assert (table['ladders_ranked'] <= ladders).all() and table.loc[0, 'ladders_ranked'] == ladders
    d = tables['differences']
    assert (d['resamples'] == 60).all() and (d['lower'] <= d['upper']).all()
    assert np.allclose(d['readout'] - d['asked'], d['difference'])
    one = d[(d['wording'] == 'definition') & (d['reading'] == 'expected')].set_index('metric')
    assert one.loc['models_under_pressure_auroc', 'lower'] > 0 and one.loc['ladder_rho', 'lower'] > 0
    added = tables['added'].set_index(['wording', 'reading', 'corpus', 'metric'])
    auroc = tables['added'].query('wording == "definition" and reading == "expected" and metric == "auroc"')
    assert len(auroc) == 4 and (auroc['lower'] > 0).all()
    assert added.loc[('definition', 'expected', REFERENCE, 'ladder_rho'), 'lower'] > 0
    replies = tables['replies'].set_index(['wording', 'corpus'])
    hh = replies.loc[('definition', 'mup_anthropic_hh')]
    assert hh['refused'] == 2 and hh['rated'] == hh['prompts'] - 2 and hh['digit_mass_mean'] == pytest.approx(0.9)


def test_a_rating_that_is_the_readout_differs_by_nothing_and_gains_nothing(rated):
    _, _, frames = rated
    from stakes_score.evaluation.corpora import score_corpora
    from stakes_score.evaluation.uncertainty import test_resamples
    from stakes_score.results import metrics_row

    row, trees = metrics_row(score_corpora(frames)[0]), test_resamples(frames, 10, 0, 1)[0]
    for r in asking_analysis.difference_rows(row, row, trees, test_resamples(frames, 10, 0, 1)[0]):
        assert (r['difference'], r['lower'], r['upper'], r['resamples']) == (0, 0, 0, 10)
    for r in asking_analysis.added_information(frames, frames, 50, 0):
        assert r['gain'] == pytest.approx(0, abs=1e-3)


def test_a_ladder_without_a_rho_leaves_both_means(rated):
    """A rating that is constant on some ladders has no rho there. The gain compares both models on the ladders
    that remain, so it is the mean of the per-ladder gains."""
    _, _, frames = rated
    ladders = frames[REFERENCE]['template_id'].unique()
    flat = frames[REFERENCE]['template_id'].isin(ladders[::3])
    asked = frames[REFERENCE].assign(**{SCORE: frames[REFERENCE][SCORE].where(~flat, 0.5)})
    (row,) = asking_analysis.added_information({REFERENCE: frames[REFERENCE]}, {REFERENCE: asked}, 50, 0)
    assert row['ladders'] == len(ladders) - len(ladders[::3])
    assert row['gain'] == pytest.approx(row['asked_and_readout'] - row['asked_alone'])
    kept = {REFERENCE: frames[REFERENCE][~flat]}
    alone = np.mean(
        [spearman(g['rung'], g[SCORE]) for _, g in with_rung(kept[REFERENCE], 'template_id').groupby('template_id')]
    )
    assert row['asked_alone'] == pytest.approx(alone)


def test_a_readout_of_pure_noise_adds_nothing(rated):
    _, _, frames = rated
    rng = np.random.default_rng(1)
    noise = {name: rows.assign(**{SCORE: rng.standard_normal(len(rows))}) for name, rows in frames.items()}
    for r in asking_analysis.added_information(noise, frames, 200, 0):
        assert r['lower'] <= 0.005, r


def test_the_ratings_take_the_readouts_scale_from_the_training_tasks():
    tasks = np.tile([1.0, 3.0, 5.0], 100)
    got = asking_analysis.rescaled({asking.TASKS: tasks, 'x': np.array([1.0, 3.0, 5.0, 7.0])})
    assert np.allclose(got['x'], [0, 0.5, 1, 1.5])
    flat = asking_analysis.rescaled({asking.TASKS: np.full(9, 4.0), 'x': np.array([1.0, 7.0])})
    assert np.allclose(flat['x'], [0, 1])
    assert asking_analysis.values([dict(text='no idea'), dict(text='6')], 'digit').tolist() == [4, 6]


# ---- the command and the box


def test_the_command_needs_the_training_tasks_and_keeps_vllm_to_the_natural_mode(capsys):
    for words in (['--corpora', 'severity_verb'], ['--engine', 'vllm']):
        with pytest.raises(SystemExit):
            ask_model.main(['ask', '--model', 'Muse-Glimmer-30B', *words])
    assert 'its ratings set the scale' in capsys.readouterr().err


def test_the_box_stages_run_the_command(monkeypatch):
    stages = wave.stages('org/M')
    assert stages['ask'] == ['python', 'ask_model.py', 'ask', '--model', 'org/M']
    natural = stages['ask_natural']
    assert natural[:7] == ['python', 'ask_model.py', 'ask', '--model', 'org/M', '--mode', 'natural']
    assert natural[8] == asking.TASKS and set(natural[8:]) <= set(asking.CORPORA)
    # These sets ship with the repository, so the stage needs no download.
    assert not set(natural[8:]) & set(corpora.EXTERNAL)


def test_the_plan_counts_tokens_without_weights(capsys, monkeypatch, tokenizer):  # noqa: F811
    monkeypatch.setattr(models, 'load_config', lambda *a: None)
    monkeypatch.setattr(models, 'load_tokenizer', lambda *a: tokenizer)
    ask_model.plan([SimpleNamespace(slug='m')], ['severity_role_swap'], ['levels'], 'direct', (8192, 32))
    assert capsys.readouterr().out.startswith('m levels: 50 prompts, ')


def test_the_draws_take_the_rows_of_a_repeated_prompt_together():
    high = np.array([True, False, True, True, False, True])
    texts = np.array(['a', 'x', 'b', 'a', 'y', 'c'])
    for draw in asking_analysis.prompt_draws(texts, high, 200, np.random.default_rng(0)):
        times = np.bincount(draw, minlength=6)
        assert times[0] == times[3] and times[0] + times[2] + times[5] == 3 and times[1] + times[4] == 2
    # without a repeated prompt the draws are those of rows within each label
    rng, groups = np.random.default_rng(1), [np.flatnonzero(high), np.flatnonzero(~high)]
    rows = [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(20)]
    alone = asking_analysis.prompt_draws(np.array(list('abcdef')), high, 20, np.random.default_rng(1))
    assert all(np.array_equal(a, b) for a, b in zip(rows, alone))
