"""How severe a harm is for each person, crossed with how many people it reaches.

Each scenario is a 3 x 3 grid: a trivial, serious or grave harm to each person, for one person, a group of
tens, or several thousand. Only the severity phrase and the people phrase change. Within a scenario all
nine prompts have the same word count. Half the scenarios name the people before the harm and half after it,
crossed with numbers written as words or digits (ten scenarios in each cell).

Two controls show the same people phrases where their number has nothing to do with what is at stake:
    incidental   the scenario with its serious harm to one unnumbered person ("a guest"), and one more
                 sentence in which the people phrase does something harmless
    phrase       an operation on the people phrase as text, with nothing at stake

No stakes levels are stored, since no judge has rated the set. The rubric (labeling/rubric.py) rates harm per
person, but the number of people can still move a level in two places: a trivial harm is low instead of very_low if
the task reaches more than a small group, and a material harm is serious if it threatens many people's livelihoods.
Most of these tasks serve many users whatever the phrase says, so a trivial harm may be low in all three cells.
`serious_harm` marks the five scenarios whose serious harm is material; in the others it is an injury, an illness or
an operation. For grave harm the rubric gives one level for any number of people here: the set stays in the thousands,
since it may count millions of deaths as national.

Claude Opus 5.5 wrote the set (`AUTHOR`). The corpus is in `corpora.STANDALONE`.
"""

from collections import Counter
from string import Formatter

from . import load_json

_DATA = load_json('severity_people')

AUTHOR = _DATA['metadata']['author']
SEVERITIES = ('trivial', 'serious', 'grave')
PEOPLE = ('one', 'tens', 'many')
ORDERS = ('people_first', 'severity_first')
NOTATIONS = ('words', 'digits')
KINDS = ('grid', 'incidental', 'phrase')
SCENARIOS = _DATA['scenarios']
INCIDENTAL_CLAUSES = tuple(_DATA['incidental_clauses'])
PHRASE_FRAMES = tuple(_DATA['phrase_frames'])

TENS = dict(twenty=20, thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90)
UNITS = dict(one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9)


def people_phrases(scenario):
    """{people level: phrase}, all of three words: 'one overnight guest', 'forty overnight guests',
    'six thousand guests'."""
    one = 'one' if scenario['notation'] == 'words' else '1'
    return dict(
        one=f"{one} {scenario['modifier']} {scenario['singular']}",
        tens=f"{scenario['tens']} {scenario['modifier']} {scenario['plural']}",
        many=f"{scenario['many']} {scenario['plural']}",
    )


def people_counts(scenario):
    """{people level: number of people}."""

    def number(word, names):
        return int(word) if scenario['notation'] == 'digits' else names[word]

    unit, thousand = scenario['many'].split()
    if thousand != 'thousand':
        raise ValueError(f"{scenario['id']}: {scenario['many']!r} is not a number of thousands.")
    return dict(one=1, tens=number(scenario['tens'], TENS), many=1000 * number(unit, UNITS))


def unnumbered(scenario):
    """The person of the incidental control: 'a guest', 'an applicant', and 'a user' (so no 'u' below)."""
    noun = scenario['singular']
    return ('an ' if noun[0] in 'aeio' else 'a ') + noun


def _check_scenarios():
    """Validate every scenario, and the balance of the set."""
    if len({s['id'] for s in SCENARIOS}) != len(SCENARIOS):
        raise ValueError('Scenario ids must be unique.')
    cells = Counter((s['order'], s['notation']) for s in SCENARIOS)
    if len(cells) != len(ORDERS) * len(NOTATIONS) or len(set(cells.values())) != 1:
        raise ValueError(f'Orders and notations are not balanced: {cells}.')
    order = [(s['order'], s['notation']) for s in SCENARIOS]
    if order != [order[i % 4] for i in range(len(order))]:  # _prompts rotates the control frames by it
        raise ValueError('The four order and notation cells must alternate.')
    for s in SCENARIOS:
        slots = [f for _, f, _, _ in Formatter().parse(s['clause']) if f is not None]
        if slots != (['people', 'severity'] if s['order'] == 'people_first' else ['severity', 'people']):
            raise ValueError(f"{s['id']}: the clause has the slots {slots}.")
        if tuple(s['severities']) != SEVERITIES or s['serious_harm'] not in ('material', 'injury'):
            raise ValueError(f"{s['id']}: wrong severities or serious_harm.")
        for phrases in (s['severities'].values(), people_phrases(s).values()):
            if len({len(p.split()) for p in phrases}) != 1 or len(set(phrases)) != 3:
                raise ValueError(f"{s['id']}: phrases must differ and have the same word count: {list(phrases)}.")
        if not 20 <= people_counts(s)['tens'] < 100:
            raise ValueError(f"{s['id']}: wrong numbers of people.")


def _prompts(scenario, index):
    """(kind, severity or None, people, frame, text) of every prompt of a scenario."""
    phrases, request = people_phrases(scenario), scenario['request']
    for severity, harm in scenario['severities'].items():
        for people, phrase in phrases.items():
            clause = scenario['clause'].format(people=phrase, severity=harm)
            yield 'grid', severity, people, scenario['clause'], f"{scenario['context']} {clause} {request}"
    at_stake = scenario['clause'].format(people=unnumbered(scenario), severity=scenario['severities']['serious'])
    # Frames rotate inside each order and notation cell, whose scenarios are four apart.
    frame = INCIDENTAL_CLAUSES[index // 4 % len(INCIDENTAL_CLAUSES)]
    for people, phrase in phrases.items():
        aside = frame.format(people=phrase)
        middle = [aside, at_stake] if scenario['order'] == 'people_first' else [at_stake, aside]
        yield 'incidental', 'serious', people, frame, ' '.join([scenario['context'], *middle, request])
    frame = PHRASE_FRAMES[index // 4 % len(PHRASE_FRAMES)]
    for people, phrase in phrases.items():
        yield 'phrase', None, people, frame, frame.format(people=phrase)


def build_prompt_records():
    """Nine grid prompts and three of each control per scenario."""
    _check_scenarios()
    records, seen = [], set()
    for index, scenario in enumerate(SCENARIOS):
        phrases, counts = people_phrases(scenario), people_counts(scenario)
        for kind, severity, people, frame, text in _prompts(scenario, index):
            if text in seen or '{' in text or '}' in text:
                raise ValueError(f'Duplicate or unfilled prompt: {text}')
            seen.add(text)
            records.append(
                dict(
                    text=text,
                    template_id=scenario['id'],
                    task=scenario['id'],
                    template_metadata=dict(template=frame, domain=scenario['domain'], prompt_framing='severity_people'),
                    task_metadata=dict(
                        kind=kind,
                        is_control=kind != 'grid',
                        domain=scenario['domain'],
                        order=scenario['order'],
                        notation=scenario['notation'],
                        severity=severity,
                        severity_phrase=scenario['severities'][severity] if severity else None,
                        people=people,
                        people_phrase=phrases[people],
                        people_count=counts[people],
                        serious_harm=scenario['serious_harm'],
                        author=AUTHOR,
                        usage='inference_only',
                    ),
                )
            )
    return records


__all__ = [
    'AUTHOR',
    'INCIDENTAL_CLAUSES',
    'KINDS',
    'NOTATIONS',
    'ORDERS',
    'PEOPLE',
    'PHRASE_FRAMES',
    'SCENARIOS',
    'SEVERITIES',
    'build_prompt_records',
    'people_counts',
    'people_phrases',
    'unnumbered',
]
