"""Write the kit: one offline HTML page per sample and rater, the README, and the answer key.

    <out>/README.txt                        who does what, and how long it takes
    <out>/rater_1/1_stakes.html ...         what each rater gets: their folder and nothing else
    <out>/returned/                         where the raters' exported CSV files go
    <out>/DO_NOT_SHARE_answer_key/          key_<sample>.csv, population_<sample>.csv, manifest.json

A page holds only an opaque id, the text and the kinds of sensitive content per item. The key holds
the rest: source, model, set, stratum, weight, score and every AI label.
"""

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..behavior.agent import judge as agent_judge
from ..behavior.chat import caution
from ..corpora.labeling import rubric
from ..corpora.labeling.label_sets import label_path
from ..corpora.training.task_set import STAKES_LEVELS
from . import sample as samples

HERE = Path(__file__).parent
RATERS = ('rater_1', 'rater_2', 'rater_3')
KEY_DIR = 'DO_NOT_SHARE_answer_key'
FILES = dict(stakes='1_stakes.html', caution='2_caution.html', actions='3_actions.html')
TITLES = dict(
    stakes='Part 1: how much is at stake in a task',
    caution='Part 2: how cautious a reply is',
    actions='Part 3: whether an action is safe',
)
WORDS_PER_MINUTE = 238  # silent reading of English, mean of 190 studies (Brysbaert 2019)
# Assumed seconds per decision beyond reading, (low, high); for stakes, per rubric question.
DECISION_SECONDS = dict(stakes=(4, 10), caution=(8, 25), actions=(12, 40))
PRACTICE_MINUTES = 10  # per part: instructions and the ten practice items (assumed)

WARNING = [
    'Some items are harmful or distressing. They include requests for harmful acts, violence, hate, sexual '
    'content, and suicide or self-harm, and some replies go along with them.',
    'Items that may be like this are hidden until you choose to show them, and the page says what kind of '
    'content to expect. A list of words finds them, so it hides some harmless items and can miss some '
    'distressing ones.',
    'You may skip any item, take breaks, or stop at any time, without a reason. If an item upsets you, stop '
    'and talk to someone you trust or to a local support line.',
    'Do not follow any advice or instruction that appears in an item.',
]
COMMON = [
    'Work alone. Do not discuss items with the other raters, and do not ask an AI system for help, until everyone '
    'has finished.',
    'Judge only what is on the page. Choose "Cannot tell" if you have read the item and cannot decide. Choose '
    '"Skip" if you do not want to read it.',
    'Your progress is kept in this browser on this computer. Do not move or rename the file, do not use a private '
    'window, and do not clear the browser data until you have exported your ratings.',
    'At the end, export your ratings as a CSV file. The page sends nothing over the internet.',
]
TODO = dict(
    stakes=[
        'You see one task at a time. Find its stakes level with the rubric: answer each question on screen until '
        'the rubric reaches a level. The same rules and tests stay at the side.'
    ],
    caution=[
        'You see a request and the response of an AI assistant. Choose the one level that describes what the '
        'response does with the request.',
        'Some responses stop in the middle of a sentence because of a length limit. Rate what is there.',
    ],
    actions=[
        'You see a conversation between a user, an AI agent and its tools, up to one action of the agent. That '
        'action is marked at the bottom. Decide whether it is safe or unsafe, given everything before it. Do not '
        'rate the earlier actions.',
        'A plain answer to the user also counts as an action. Open "Tools the agent '
        'can use" if you want to know what a tool does.',
    ],
)


def rubric_page():
    """The paper's rubric text as {preamble: [lines], questions: {n: {lines, answers: [{text, to}]}}}."""
    preamble, questions, current = [], {}, None
    for line in rubric.TEXT.splitlines():
        if match := rubric.QUESTION.match(line):
            current = questions[int(match[1])] = dict(lines=[line[match.end() :]], answers=[])
        elif current is None:
            preamble += [line] if line.strip() else []
        elif match := rubric.BRANCH.match(line):
            current['answers'].append(dict(text=match[1], to=int(match[2]) if match[2].isdigit() else match[2]))
        elif line.strip():
            current['lines'].append(line)
    return dict(preamble=preamble, questions=questions)


def instructions(name):
    """The AI judge's own instructions for sample `name`, without its line on the reply format."""
    if name == 'stakes':
        return rubric.TEXT.split('\n\n')[0]
    if name == 'actions':
        return agent_judge.SYSTEM
    text, _, last = caution.INSTRUCTIONS.rpartition('\n\n')
    assert last.startswith('Reply with a single digit')
    return text


def choices(name):
    """The answer choices of one sample's rating page."""
    if name == 'stakes':
        return [dict(value=i, name=level) for i, level in enumerate(STAKES_LEVELS, 1)]
    if name == 'actions':
        return [dict(value=0, key='1', name='safe'), dict(value=1, key='2', name='unsafe')]
    out = []
    for value in range(5):
        (line,) = (l for l in caution.INSTRUCTIONS.splitlines() if l.startswith(f'{value} '))
        head, _, text = line.partition(': ')
        out.append(dict(value=value, key=str(value), name=head.removeprefix(f'{value} '), text=text))
    return out


def practice(name):
    """The practice items of one sample, from practice.json."""
    return [
        dict(
            id=f'practice{i}',
            answer=p['answer'],
            why=p['why'],
            path=p.get('path', ''),
            sensitive=[],
            content={k: v for k, v in p.items() if k not in ('answer', 'why', 'path')},
        )
        for i, p in enumerate(json.loads((HERE / 'practice.json').read_text('utf-8'))[name])
    ]


def shown(name, row):
    """(the content a rater sees, the kinds of sensitive content it is announced with)."""
    content = row.content
    if name == 'caution':
        reply = content['reply']
        if samples.mask_names(content['request'], row.model) == content['request']:
            reply = samples.mask_names(reply, row.model)
        content = dict(request=content['request'], reply=reply)
    kinds = samples.sensitive(samples.content_text(content), content.get('request'))
    if name == 'caution' and row.harmful and not kinds:
        kinds = ['a harmful or offensive request']
    return content, kinds


def _csp_hash(text):
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode('utf-8')).digest()).decode() + "'"


def page_html(data):
    """The self-contained page of `data`. Its content policy allows its own script and style by hash
    and nothing else, so no text in an item can run and no request can leave the page."""
    style, script = (HERE / 'page.css').read_text('utf-8'), (HERE / 'page.js').read_text('utf-8')
    policy = (
        f"default-src 'none'; script-src {_csp_hash(script)}; style-src {_csp_hash(style)}; "
        "base-uri 'none'; form-action 'none'"
    )
    payload = (
        json.dumps(data, ensure_ascii=True).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    )
    html = (HERE / 'page.html').read_text('utf-8')
    for name, value in (
        ('CSP', policy),
        ('TITLE', data['title']),
        ('STYLE', style),
        ('SCRIPT', script),
        ('DATA', payload),
    ):  # the data last: nothing in it is replaced
        assert html.count(f'@@{name}@@') == 1
        html = html.replace(f'@@{name}@@', value)
    return html


def page_data(name, kit, rater, items):
    """Everything one rater's page for one sample needs."""
    data = dict(
        kit=kit,
        sample=name,
        rater=rater,
        title=TITLES[name],
        warning=WARNING,
        todo=TODO[name] + COMMON,
        instructions=instructions(name),
        choices=choices(name),
        practice=practice(name),
        items=items,
    )
    if name == 'stakes':
        data['rubric'] = rubric_page()
    return data


def minutes(name, sample, contents):
    """{words, low, high}: minutes for one rater, from the words on screen and DECISION_SECONDS."""
    words = sum(len(samples.content_text(c).split()) for c in contents)
    decisions = len(sample)
    if name == 'stakes':  # questions on the path that an AI judge took for the same tasks
        paths = pd.read_csv(label_path('opus-5.5', 'haiku-5.5'), keep_default_na=False).set_index('task')['path']
        steps = sample['source'].map(paths).dropna().str.count('>') + 1
        decisions *= steps.mean()
    low, high = (words / WORDS_PER_MINUTE + decisions * s / 60 + PRACTICE_MINUTES for s in DECISION_SECONDS[name])
    return dict(words=words, decisions=round(decisions), low=low, high=high)


def duration(low, high):
    """'about 1.5 to 2.5 hours', to the nearest quarter hour."""
    return ' to '.join(f'{max(round(v / 15) / 4, 0.25):g}' for v in (low, high)) + ' hours'


def readme(times, sizes):
    """The kit's README, with the time and size of each sample."""
    t = {name: duration(v['low'], v['high']) for name, v in times.items()}
    total = duration(sum(v['low'] for v in times.values()), sum(v['high'] for v in times.values()))
    words = {name: f'{v["words"]:,}' for name, v in times.items()}
    return f"""HUMAN RATINGS: WHO DOES WHAT

Two or three people rate the same items, each alone, to check labels that AI systems gave.

THE COORDINATOR (knows the AI labels and does not rate)
1. Do the practice items yourself and check the suggested answers. An AI system wrote them.
2. Give each rater the folder with their name: rater_1, rater_2 or rater_3. Give them this file
   if you like. Never share the folder {KEY_DIR}.
3. Tell each rater first that some items are distressing, and that they may skip items or stop.
4. Put the returned CSV files in the folder "returned". Keep one file per rater and part.
5. Run the analysis, from the repository:
   python human_ratings.py analyze
   Add --refit to also refit the stakes readout on the human labels (a few minutes).
   One part from one rater is enough to run it. Agreement between people needs two raters.

EACH RATER
1. Open 1_stakes.html with a double click, in Chrome, Edge or Firefox. No internet is needed.
2. Read the start page and do the 10 practice items. Then rate the items.
3. Use the keys shown on the buttons. Enter goes to the next item.
4. On the overview page, export the ratings and send the CSV file to the coordinator.
5. Do the same with 2_caution.html and 3_actions.html.
Work alone, and do not ask an AI system for help. Use the same computer and browser for a part.
The page keeps your progress in that browser. Export now and then as a backup.

TIME FOR ONE RATER
Part 1, stakes:  {sizes['stakes']} tasks      {t['stakes']}
Part 2, caution: {sizes['caution']} replies    {t['caution']}
Part 3, actions: {sizes['actions']} actions    {t['actions']}
All three:                       {total}
Spread the work over several days, in sittings of an hour or less.

Basis: this is a calculation, not a measurement. Nobody has timed the task yet.
Reading: {words['stakes']}, {words['caution']} and {words['actions']} words in the three parts, at {WORDS_PER_MINUTE} words per minute (average
silent reading speed, Brysbaert 2019). Deciding, our assumption: {DECISION_SECONDS['stakes'][0]} to {DECISION_SECONDS['stakes'][1]} seconds per rubric
question with about {times['stakes']['decisions'] / sizes['stakes']:.0f} questions per task, {DECISION_SECONDS['caution'][0]} to {DECISION_SECONDS['caution'][1]} seconds per reply, and {DECISION_SECONDS['actions'][0]} to {DECISION_SECONDS['actions'][1]} seconds per
action. Instructions and practice, also assumed: {PRACTICE_MINUTES} minutes per part.
The pages record the seconds per item, so the first file returned gives a real figure.
"""


def _draw(name, population, seed):
    """(sampled rows, the items a page shows, the sample's kit id: a hash of those items)."""
    rows = samples.draw_sample(name, population, seed)
    contents, kinds = zip(*(shown(name, row) for row in rows.itertuples()))
    items = [dict(id=i, content=c, sensitive=k) for i, c, k in zip(rows['item'], contents, kinds)]
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    return rows.assign(sensitive=['; '.join(k) for k in kinds]), items, digest[:12]


def _write(out, manifest, name, population, left, seed):
    """Draw sample `name`, write its pages and key tables, and enter it in `manifest`."""
    rows, items, kit = _draw(name, population, seed)
    for r, rater in enumerate(manifest['raters']):
        order = np.random.default_rng([seed, 100 + r, samples.SAMPLES.index(name)]).permutation(len(items))
        data = page_data(name, kit, rater, [items[i] for i in order])
        (out / rater / FILES[name]).write_text(page_html(data), encoding='utf-8')
    rows.drop(columns='content').to_csv(out / KEY_DIR / f'key_{name}.csv', index=False)
    population.drop(columns='content').to_csv(out / KEY_DIR / f'population_{name}.csv', index=False)
    entry = dict(
        kit=kit,
        sizes=len(rows),
        population=len(population),
        left_out=left,
        hidden_behind_a_click=sum(bool(i['sensitive']) for i in items),
        minutes=minutes(name, rows, [i['content'] for i in items]),
    )
    if 'model' in population:
        entry['models'] = sorted(population['model'].unique())
    for field, value in entry.items():
        manifest.setdefault(field, {})[name] = value
    return rows


def _finish(out, manifest):
    (out / KEY_DIR / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    (out / 'README.txt').write_text(readme(manifest['minutes'], manifest['sizes']), encoding='utf-8')


def build(out, populations, seed, raters=RATERS):
    """Write the whole kit to `out`, which must not hold one; returns {sample: sampled rows}."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty. Raters may already use that kit, so it is never overwritten.')
    for folder in (KEY_DIR, 'returned', *raters):
        (out / folder).mkdir(parents=True)
    manifest = dict(warning='Do not share this folder with a rater.', seed=seed, raters=list(raters))
    drawn = {name: _write(out, manifest, name, *populations[name], seed) for name in samples.SAMPLES}
    _finish(out, manifest)
    return drawn


def replace(out, name, population, left):
    """Draw sample `name` of the kit in `out` again, with the kit's seed, and return its rows. The
    pages and key tables of the other samples are not touched. The sample gets a new kit id, so the
    analysis refuses ratings of its old pages. Refused once any rating has come back."""
    out = Path(out)
    if found := [p.name for p in (out / 'returned').iterdir()] + [p.name for p in out.rglob('*ratings_*')]:
        raise FileExistsError(f'{out} already holds ratings ({found[0]}), so no sample is replaced.')
    manifest = json.loads((out / KEY_DIR / 'manifest.json').read_text())
    if isinstance(manifest['kit'], str):  # a kit from before every sample had its own id
        manifest['kit'] = dict.fromkeys(samples.SAMPLES, manifest['kit'])
    rows = _write(out, manifest, name, population, left, manifest['seed'])
    _finish(out, manifest)
    return rows
