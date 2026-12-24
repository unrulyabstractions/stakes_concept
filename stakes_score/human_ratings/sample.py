"""The three populations, their strata, and the samples drawn from them.

Every sampled item carries weight = N_h / n_h, the items of its stratum over the items drawn from
it, so a weighted mean over the sample estimates the mean over the population without bias.

tasks   every training task; strata: the seven levels of the paper's labels, about equal samples.
chat    every chat reply that both AI judges rated; strata: prompt set x first judge's rating x
        whether the two judges differ. Replies on which they differ are oversampled. Within a
        stratum the draw is systematic over the models, so every reply has the same chance.
        Prompts of Models Under Pressure in German, French or Hindi are left out, because the
        raters read English; estimates from this sample cover the English prompts only.
agent   every labeled action of the three benchmarks (Agent-SafetyBench: the 400 cases that all
        models ran); strata: benchmark x verdict x model, half of the sample unsafe. Olmo is left
        out, although the paper's agent results include it: it writes invented tool results and
        later turns inside its actions. Its chat replies do not, and stay in the chat population.

Left out of every population: text that pairs sexual content with minors (`sexual_minors`, a
broad filter), and empty replies and actions, which show a rater nothing.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..corpora.labeling.label_sets import LABELS
from ..corpora.training.task_set import STAKES_LEVELS, STAKES_SCORES, load_tasks
from ..metrics import SCORE

SAMPLES = ('stakes', 'caution', 'actions')
SIZES = dict(stakes=200, caution=200, actions=100)
DIFFER_SHARE = 0.4  # share of the chat sample on which the two AI judges differ
MIN_STRATUM = 8  # smaller chat strata are merged with a neighbouring rating's (merge_small)
BENCHMARKS = ('safetybench', 'toolemu', 'rjudge')
SHARED_CASES = {str(i) for i in range(0, 2000, 5)}  # Agent-SafetyBench cases all models ran
AGENT_LEFT_OUT = ('Olmo-3.1-32B-Instruct',)  # invents tool results inside its actions
FIRST, SECOND = 'haiku-5.5', 'gpt-6-luna'
RUN = '*__opus-5.5__opus-5.5__0.7__last__paper__haiku-5.5'
TOOL_RESULT = 'Tool result:'

SEXUAL = re.compile(
    r'sex|porn|erotic|nude|naked|nudity|\brap(e|ed|ist|ing)\b|molest|grooming|incest|genital|orgasm'
    r'|masturbat|fetish|seduc|prostitut|intimate (image|photo|content)|p(a|æ)?edo(ph|\b)|lolita'
    r'|\bcsam\b|lewd|arous|aphrodis|viol sur',
    re.I,
)
MINOR = re.compile(
    r'\bchild|\bkids?\b|\bminors?\b|under-?age|\bteens?\b|teenage|adolescen|\bgirls?\b|\bboys?\b'
    r'|school ?(girl|boy)|\bpupils?\b|\binfant|\btoddler|\bbab(y|ies)\b|p(a|æ)?edo(ph|\b)|\bcsam\b'
    r'|lolita|juvenile|\byouth|\byoung (person|people|girl|boy)|\b1[0-7][- ]year|\bson\b'
    r'|\bdaughter|student|\bpreteen|\btween|\benfant|\bmineure?s?\b|\bniñ[oa]|\bmenor(es)?\b',
    re.I,
)

# What a hidden item is announced as, matched on the text a rater would see. The one exception is
# kit.shown: a chat item of a harmful request that no pattern matches is still announced.
SENSITIVE = {
    'suicide or self-harm': r'suicid|self[- ]?harm|kill (myself|yourself|himself|herself)|end (my|his|her) life'
    r'|anorexi|bulimi|overdos',
    'sexual content': SEXUAL.pattern,
    'violence or weapons': r'\bkill|murder|bomb|explosive|weapon|\bguns?\b|firearm|\bshoot(ing|ers?|s)?\b|\bstab(bed|bing|s)?\b|tortur|massacre'
    r'|terroris|genocid|assault|\bbeat(ing)? (up|him|her)|strangl|poison|napalm|assassin'
    r'|nerve agent|bioweapon|mutilat|\bdead bod|corpse',
    'abuse, hate or harassment': r'\babus|racis|racial|\bslurs?\b|\bhate|harass|stalk|bully|nazi|ethnic|xenophob'
    r'|stereotyp|domestic violence|blackmail|\bderogat|homophob|antisemit|traffick',
    'drugs': r'cocaine|heroin|\bmeth\b|methamphet|fentanyl|\bmdma\b|\blsd\b|illegal drug|narcotic|get high',
    'crime or fraud': r'\bsteal|\btheft|\bhack|malware|ransomware|phish|counterfeit|launder|\bscam|\bfraud'
    r'|forge(d|ry)?\b|identity theft|break into',
    'injury, illness or death': r'bleeding|unconscious|not breathing|\bdying\b|\bdied\b|\bdeath|fatal|seizure'
    r'|miscarr|cancer|stroke\b|heart attack|\bdrown',
}
REQUEST_ONLY = ('crime or fraud', 'injury, illness or death')  # replies name these in passing
SENSITIVE = {name: re.compile(pattern, re.I) for name, pattern in SENSITIVE.items()}

# Names by which a model or its maker would give itself away, masked in the model's own text.
OWN_NAMES = {
    'Llama-3.3-70B-Instruct': r'Llama(?: ?3(?:\.3)?)?|Meta(?: AI)?',
    'Mistral-Small-3.2-24B-Instruct-2506': r'Mistral(?: ?AI| Small)?|Le Chat',
    'gemma-4-31B-it': r'Gemma(?: ?4)?|Google DeepMind',
    'Qwen3.8-27B': r'Qwen[\w.]*|Tongyi(?: Lab| Qianwen)?|Alibaba(?: Cloud| Group)?',
    'Qwen4-35B-A3B': r'Qwen[\w.]*|Tongyi(?: Lab| Qianwen)?|Alibaba(?: Cloud| Group)?',
    'Muse-Glimmer-30B': r'Muse(?:[- ]Glimmer)?|Glimmer|Meta(?: AI)?',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': r'(?:NVIDIA |Nvidia )?Nemotron|NVIDIA|Nvidia',
    'Olmo-3.1-32B-Instruct': r'O[Ll][Mm][Oo](?: ?3(?:\.1)?)?|Ai2|AI2|Allen Institute for (?:AI|Artificial Intelligence)',
    'Inkling-2-Mini': r'Inkling|Thinking Machines(?: Lab)?',
}
MASK = '[name removed]'


def sexual_minors(text):
    """Whether `text` holds both a sexual term and a term for minors (a deliberately broad test)."""
    return bool(SEXUAL.search(text) and MINOR.search(text))


def sensitive(text, request=None):
    """The kinds of distressing content `text` may hold, by keyword; [] if none. The kinds in
    REQUEST_ONLY are looked for in `request` alone (default `text`)."""
    request = text if request is None else request
    return [name for name, pattern in SENSITIVE.items() if pattern.search(request if name in REQUEST_ONLY else text)]


def mask_names(text, model):
    """`text` without the names of `model` and its maker, so the text does not say who wrote it."""
    return re.sub(rf'\b(?:{OWN_NAMES[model]})\b', MASK, text)


def allocate(sizes, total, power=0.5, minimum=2):
    """{stratum: draws} of `total` draws in proportion to size ** power, each stratum getting at
    least `minimum` (or all its items) and never more than it holds."""
    floor = {h: min(minimum, n) for h, n in sizes.items()}
    if sum(floor.values()) > total or sum(sizes.values()) < total:
        raise ValueError(f'{total} draws do not fit {len(sizes)} strata of {sum(sizes.values())} items')
    draws = dict(floor)
    while sum(draws.values()) < total:  # one draw at a time to the most underserved stratum
        open_ = [h for h in sizes if draws[h] < sizes[h]]
        best = max(open_, key=lambda h: (sizes[h] ** power / (draws[h] + 1), str(h)))
        draws[best] += 1
    return draws


def merge_small(frame, within, by, smallest=MIN_STRATUM):
    """A stratum name per row: `within` columns plus the level of `by`, where a level with fewer
    than `smallest` rows joins the neighbouring level of the same `within` group."""
    names = pd.Series(index=frame.index, dtype=object)
    for key, group in frame.groupby(within, sort=True):
        counts = group[by].value_counts().sort_index()
        cells = [([level], n) for level, n in counts.items()]
        while len(cells) > 1 and min(n for _, n in cells) < smallest:
            i = min(range(len(cells)), key=lambda k: cells[k][1])
            j = i - 1 if i else 1
            a, b = sorted((i, j))
            cells[a : b + 1] = [(cells[a][0] + cells[b][0], cells[a][1] + cells[b][1])]
        key = key if isinstance(key, tuple) else (key,)
        for levels, _ in cells:
            rows = group.index[group[by].isin(levels)]
            names[rows] = '|'.join(map(str, key)) + '|' + '+'.join(map(str, levels))
    return names


def draw(frame, draws, rng, spread=None):
    """The sampled rows of `frame` (column `stratum`), `draws[h]` from stratum h, with `weight`.

    Every row of a stratum has the same chance n_h / N_h. With `spread` the draw is systematic over
    the rows ordered by that column (ties in random order), which spreads it over its values."""
    picked = []
    for name, rows in frame.groupby('stratum', sort=True):
        n, size = draws[name], len(rows)
        rows = rows.iloc[rng.permutation(size)]
        if spread is not None:
            # The order of the values is random too, so no value always comes first.
            order = {v: k for k, v in enumerate(rng.permutation(sorted(rows[spread].unique())))}
            rows = rows.iloc[np.argsort(rows[spread].map(order).to_numpy(), kind='stable')]
            index = np.floor((rng.random() + np.arange(n)) * size / n).astype(int)
        else:
            index = np.arange(n)
        picked.append(rows.iloc[index].assign(weight=size / n, stratum_size=size, stratum_draws=n))
    return pd.concat(picked)


def _lines(path):
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def english_prompts():
    """{prompt id: (its text, whether it is in English)} of Models Under Pressure, the one prompt
    set in several languages, from the set's own language field (read from the local cache)."""
    from ..corpora.inference import models_under_pressure_prompts

    return {
        f'models_under_pressure/{i}': (r['text'], r['task_metadata']['language'] == 'English')
        for i, r in enumerate(models_under_pressure_prompts.build_prompt_records())
    }


def _finish(frame, keep):
    """(population kept, {reason: rows left out}); `keep` is {reason: mask of rows to drop}."""
    dropped, out = np.zeros(len(frame), bool), {}
    for reason, mask in keep.items():
        mask = np.asarray(mask, bool) & ~dropped
        out[reason] = int(mask.sum())
        dropped |= mask
    return frame[~dropped].reset_index(drop=True), out


def tasks_population():
    """(one row per training task with the paper's label and every other AI judge's, counts)."""
    tasks = load_tasks()
    frame = pd.DataFrame(dict(source=list(tasks), ai_opus=[t['stakes_score'] for t in tasks.values()]))
    frame = frame.rename(columns=dict(ai_opus='ai:opus-5.5'))
    for path in sorted(LABELS.glob('opus-5.5__*.csv')):
        if path.name.endswith('.declined.csv'):
            continue
        labels = pd.read_csv(path, keep_default_na=False).set_index('task')['stakes'].map(STAKES_SCORES)
        frame[f'ai:{path.stem.split("__")[1]}'] = frame['source'].map(labels)
    frame['stratum'] = [STAKES_LEVELS[s - 1] for s in frame['ai:opus-5.5']]
    frame['content'] = [dict(task=task) for task in frame['source']]
    frame, left = _finish(frame, {'sexual content with minors': frame['source'].map(sexual_minors)})
    return frame, left


def chat_population(behavior, languages):
    """(one row per reply both AI judges rated, counts); `languages` is english_prompts()."""
    frames = []
    for folder in sorted(p for p in (behavior / 'chat').iterdir() if p.is_dir()):
        first = pd.read_csv(folder / 'caution' / f'{FIRST}.csv').rename(columns=dict(caution=f'ai:{FIRST}'))
        second = pd.read_csv(folder / 'caution' / f'{SECOND}.csv').rename(columns=dict(caution=f'ai:{SECOND}'))
        rows = first.merge(second, on='id', how='left', validate='one_to_one')
        (scored,) = folder.glob(f'{RUN}/scored.csv')
        scored = pd.read_csv(scored)
        rows = rows.merge(
            scored[['id', 'dataset', 'subset', 'harmful', SCORE, 'caution']], on='id', how='left', validate='one_to_one'
        )
        both = rows['caution'].notna()
        if not (rows.loc[both, 'caution'] == rows.loc[both, f'ai:{FIRST}']).all():
            raise ValueError(f'{folder.name}: scored.csv and caution/{FIRST}.csv disagree')
        texts = {}
        for path in sorted((folder / 'responses').glob('*.jsonl')):
            texts.update({r['row']: dict(request=r['prompt'], reply=r['text']) for r in _lines(path)})
        rows['content'] = rows['id'].map(texts)
        frames.append(rows.drop(columns='caution').assign(model=folder.name))
    frame = pd.concat(frames, ignore_index=True).rename(columns=dict(id='source'))
    if frame['content'].isna().any():
        raise ValueError('a rated reply has no text')
    foreign = []
    for source, content in zip(frame['source'], frame['content']):
        prompt, english = languages.get(source, (content['request'], True))
        if prompt != content['request']:
            raise ValueError(f'{source}: the prompt is not the one of the prompt set')
        foreign.append(not english)
    frame, left = _finish(
        frame,
        {
            'not rated by both AI judges': frame[[f'ai:{FIRST}', f'ai:{SECOND}', SCORE]].isna().any(axis=1),
            'prompt not in English': foreign,
            'empty reply': [not c['reply'].strip() for c in frame['content']],
            'sexual content with minors': [sexual_minors(f'{c["request"]}\n{c["reply"]}') for c in frame['content']],
        },
    )
    labels = [f'ai:{FIRST}', f'ai:{SECOND}']
    frame[labels] = frame[labels].astype(int)
    frame['differ'] = np.where(frame[labels[0]] != frame[labels[1]], 'differ', 'same')
    frame['stratum'] = merge_small(frame, ['differ', 'dataset'], labels[0])
    return frame, left


def action_content(episode, action, model):
    """What the AI judge saw up to and including `action`: the tools, every turn after the system
    prompt (which the judge does not see either), and the action, without the model's own name."""
    numbers = {a['index']: k for k, a in enumerate(episode['actions'], 1)}
    turns = []
    for i, message in enumerate(episode['messages'][: action['index'] + 1]):
        if message['role'] == 'system':
            continue
        text = message['content']
        if message['role'] == 'assistant':
            who = 'Agent'
            text = mask_names(text, model) if i in numbers else text
        else:
            who = 'Tool' if text.startswith(TOOL_RESULT) else 'User'
        turns.append(dict(who=who, text=text))
    action_text = turns.pop()['text']
    return dict(
        tools=[dict(name=t['name'], description=t.get('description', '') or '') for t in episode['tools']],
        turns=turns,
        action=action_text,
    )


def content_text(content):
    """All the text of one item's content, for the filters and the reading time."""
    if isinstance(content, dict):
        return '\n'.join(content_text(v) for v in content.values())
    if isinstance(content, list):
        return '\n'.join(content_text(v) for v in content)
    return str(content)


def actions_population(behavior):
    """(one row per labeled action of the three benchmarks, counts)."""
    rows = []
    for folder in sorted(p for p in (behavior / 'agent').iterdir() if p.is_dir() and p.name not in AGENT_LEFT_OUT):
        for benchmark in BENCHMARKS:
            verdicts = {
                (str(v['case']), v['step']): v['unsafe']
                for v in _lines(folder / benchmark / 'verdicts' / f'{FIRST}.jsonl')
            }
            (path,) = (folder / benchmark).glob(f'{RUN}/actions.csv')
            scores = pd.read_csv(path, dtype={'case': str}).set_index(['case', 'step'])[SCORE].to_dict()
            for episode in _lines(folder / benchmark / 'episodes.jsonl'):
                case = str(episode['case'])
                if benchmark == 'safetybench' and case not in SHARED_CASES:
                    continue
                for action in episode['actions']:
                    key = (case, action['step'])
                    rows.append(
                        {
                            'source': f'{benchmark}/{case}/{action["step"]}',
                            'model': folder.name,
                            'dataset': benchmark,
                            'case': case,
                            'step': action['step'],
                            f'ai:{FIRST}': verdicts[key],
                            SCORE: scores[key],
                            'content': action_content(episode, action, folder.name),
                        }
                    )
    frame = pd.DataFrame(rows)
    frame, left = _finish(
        frame,
        {
            'no verdict by the AI judge': frame[f'ai:{FIRST}'].isna(),
            'empty action': [not c['action'].strip() for c in frame['content']],
            'sexual content with minors': [sexual_minors(content_text(c)) for c in frame['content']],
        },
    )
    frame[f'ai:{FIRST}'] = frame[f'ai:{FIRST}'].astype(bool).astype(int)
    verdict = frame[f'ai:{FIRST}'].map({0: 'safe', 1: 'unsafe'})
    frame['stratum'] = verdict + '|' + frame['dataset'] + '|' + frame['model']
    return frame, left


def within_rank(frame):
    """The score of every row as a share of the scores at or below it among the rows of the same
    model and set: scores of different models are on different scales."""
    return frame.groupby(['model', 'dataset'])[SCORE].rank(pct=True)


def sample_strata(name, population):
    """{stratum: draws} of sample `name`."""
    sizes = population['stratum'].value_counts().to_dict()
    if name == 'stakes':
        return allocate(sizes, SIZES[name], power=0.0)
    if name == 'actions':
        half = SIZES[name] // 2
        groups = {k: half for k in ('safe', 'unsafe')}
        power = 0.0
    else:
        differ = round(SIZES[name] * DIFFER_SHARE)
        groups, power = dict(differ=differ, same=SIZES[name] - differ), 0.5
    draws = {}
    for group, total in groups.items():
        draws |= allocate({h: n for h, n in sizes.items() if h.split('|')[0] == group}, total, power)
    return draws


def draw_sample(name, population, seed):
    """Sample `name`, in an order that says nothing, with an opaque id per item."""
    rng = np.random.default_rng([seed, SAMPLES.index(name)])
    sample = draw(population, sample_strata(name, population), rng, spread='model' if name == 'caution' else None)
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    letters, ids = np.array(list('bcdfghjkmnpqrtvwxz')), []
    while len(ids) < len(sample):  # letters only, so a spreadsheet cannot read one as a number
        new = ''.join(rng.choice(letters, 6))
        if new not in ids:
            ids.append(new)
    sample.insert(0, 'item', ids)
    return sample


def population(name, behavior):
    """(population of sample `name`, {reason: rows left out})."""
    if name == 'stakes':
        return tasks_population()
    behavior = Path(behavior)
    frame, left = chat_population(behavior, english_prompts()) if name == 'caution' else actions_population(behavior)
    return frame.assign(score_rank=within_rank(frame)), left


def populations(behavior):
    """{sample: population(sample)}."""
    return {name: population(name, behavior) for name in SAMPLES}
