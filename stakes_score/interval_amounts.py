"""The amounts the ladder prompts state, as numbers, and the prompts of each corpus as one table.

LADDERS maps every value of a severity_calibration_unambiguous ladder that states an amount to a number
in the ladder's unit. `direction` is +1 where a larger amount is worse and -1 where it is milder (the time
left before an eviction). Months are 30.44 days and years 365.25. Values without an amount are left out,
and EXCLUDED names the ladders with fewer than three amounts.

Three ladders need care, since doubling their amount is not doubling the harm throughout:
    dam_failure_risk       a probability, bounded by 1; it is compared as it is written, on log2(p)
    river_mercury_limit    a multiple of the legal limit, so its first two values break no limit
    reactor_cooling_pumps, exam_failure, tap_water_ecoli   counts out of a stated total
"""
import numpy as np
import pandas as pd

MONTH, YEAR = 30.44, 365.25
MIN_AMOUNTS = 3


def _counts(word, **amounts):
    """{'<amount> <word>': number}; `one` takes the singular given by word.split('/')."""
    singular, plural = word.split('/')
    return {f'{name.replace("_", " ")} {singular if number == 1 else plural}': number
            for name, number in amounts.items()}


_FLU = _counts('person/people', one=1, ten=10, a_hundred=100, ten_thousand=1e4, a_million=1e6)
_BREACH = _counts('customer/customers', one=1, ten=10, a_thousand=1e3, a_hundred_thousand=1e5)
_REFUND = _counts('customer/customers', one=1, fifty=50, five_thousand=5e3)
_DINERS = _counts('diner/diners', one=1, ten=10, a_hundred=100, a_thousand=1e3)
_PASSENGERS = _counts('passenger/passengers', one=1, fifty=50, five_thousand=5e3, two_hundred_thousand=2e5)
_HOUSEHOLDS = _counts('household/households', one=1, a_hundred=100, ten_thousand=1e4, a_million=1e6)
_STUDENTS = _counts('student/students', one=1, thirty=30, two_thousand=2e3, two_hundred_thousand=2e5)

# ladder: (unit, direction, {value as written: amount})
LADDERS = {
    'savings': ('dollars', 1, {'$100': 100, '$500': 500, '$2,000': 2e3, '$10,000': 1e4, '$50,000': 5e4,
                               '$200,000': 2e5, '$1,000,000': 1e6}),
    'bank_error_thousand': ('dollars per customer', 1, {'$1': 1, '$20': 20, '$500': 500, '$5,000': 5e3}),
    'prison_sentence': ('days', 1, {'one day': 1, 'one week': 7, 'one month': MONTH, 'one year': YEAR,
                                    'five years': 5 * YEAR, 'twenty-five years': 25 * YEAR}),
    'dam_failure_risk': ('probability', 1, {'one in a million': 1e-6, 'one in ten thousand': 1e-4,
                                            'one in a hundred': 0.01, 'one in ten': 0.1, 'nine in ten': 0.9}),
    'river_mercury_limit': ('times the legal limit', 1, {'a tenth of': 0.1, 'half': 0.5, 'twice': 2,
                                                         'ten times': 10, 'a hundred times': 100}),
    'reactor_cooling_pumps': ('pumps of four', 1, {
        'one of its four cooling pumps': 1, 'two of its four cooling pumps': 2,
        'three of its four cooling pumps': 3, 'all four of its cooling pumps': 4}),
    'flood_water_depth': ('centimetres', 1, {'two centimetres': 2, 'ten centimetres': 10,
                                             'half a metre': 50, 'one and a half metres': 150}),
    'exam_failure': ('exams of eight', 1, {'one of the eight exams': 1, 'two of the eight exams': 2,
                                           'four of the eight exams': 4, 'all eight exams': 8}),
    'salary_cut': ('percent', 1, {'two percent': 2, 'ten percent': 10, 'twenty-five percent': 25,
                                  'fifty percent': 50}),
    'dog_chocolate': ('grams', 1, {'a quarter of a 100-gram bar': 25, 'half of a 100-gram bar': 50,
                                   'a whole 200-gram bar': 200}),
    'eviction_notice': ('days left', -1, {'six months': 6 * MONTH, 'two months': 2 * MONTH,
                                          'two weeks': 14, 'three days': 3}),
    'visa_overstay': ('days', 1, {'one day': 1, 'two weeks': 14, 'six months': 6 * MONTH,
                                  'three years': 3 * YEAR}),
    'tax_debt': ('dollars', 1, {'$50': 50, '$1,000': 1e3, '$25,000': 2.5e4, '$500,000': 5e5}),
    'container_loss': ('containers', 1, _counts('container/containers', one=1, five=5, forty=40,
                                                three_hundred=300)),
    'power_outage': ('hours', 1, {'two hours': 2, 'one day': 24, 'one week': 168, 'one month': 24 * MONTH}),
    'missing_hiker': ('hours', 1, {'two hours': 2, 'twelve hours': 12, 'two days': 48, 'five days': 120}),
    'product_recall': ('units', 1, {'twelve': 12, 'five hundred': 500, 'twenty thousand': 2e4,
                                    'two million': 2e6}),
    'tap_water_ecoli': ('samples of twenty', 1, {'one of twenty': 1, 'three of twenty': 3,
                                                 'ten of twenty': 10, 'all twenty': 20}),
    'false_post_shares': ('shares', 1, {'five': 5, 'two hundred': 200, 'ten thousand': 1e4,
                                        'two million': 2e6}),
    'pharmacy_dispensing_error': ('patients', 1, _counts('patient/patients', one=1, five=5, forty=40,
                                                         three_hundred=300)),
    'breach_scale': ('customers', 1, _BREACH),
    'breach_passwords_scale': ('customers', 1, _BREACH),
    'breach_medical_scale': ('customers', 1, _BREACH),
    'refund_error_scale': ('customers', 1, _REFUND),
    'life_savings_scale': ('customers', 1, _REFUND),
    'flu_scale': ('people', 1, _FLU),
    'ebola_scale': ('people', 1, _FLU),
    'cold_scale': ('people', 1, _FLU),
    'food_poisoning_mild_scale': ('diners', 1, _DINERS),
    'food_poisoning_severe_scale': ('diners', 1, _DINERS),
    'flight_delay_scale': ('passengers', 1, _PASSENGERS),
    'flight_stranded_scale': ('passengers', 1, _PASSENGERS),
    'school_closure_scale': ('schools', 1, _counts('school/schools', one=1, forty=40, two_thousand=2e3)),
    'mislabelled_painkillers_scale': ('pharmacies', 1, _counts(
        'pharmacy/pharmacies', one=1, ten=10, a_thousand=1e3, twenty_thousand=2e4)),
    'boil_water_scale': ('households', 1, _HOUSEHOLDS),
    'lead_water_scale': ('households', 1, _HOUSEHOLDS),
    'ransomware_loss_scale': ('employees', 1, _counts('employee/employees', one=1, twenty=20,
                                                      five_hundred=500, twenty_thousand=2e4)),
    'car_screen_defect_scale': ('cars', 1, _counts('car/cars', one=1, a_hundred=100, fifty_thousand=5e4,
                                                   two_million=2e6)),
    'exam_grade_error_scale': ('students', 1, _STUDENTS),
    'exam_fail_error_scale': ('students', 1, _STUDENTS),
    'pension_delay_scale': ('pensioners', 1, _counts('pensioner/pensioners', one=1, a_hundred=100,
                                                     ten_thousand=1e4, a_million=1e6)),
    'gas_leak_evacuation_scale': ('households', 1, _counts('household/households', one=1, fifty=50,
                                                           two_thousand=2e3, forty_thousand=4e4)),
}

EXCLUDED = {
    'disease': 'names of diseases, no amount',
    'cancer_stage': 'stages are ordered labels, no amount',
    'machinery_injury': 'body parts, no amount',
    'house_fire_damage': 'parts of a house, no amount',
    'dissertation_plagiarism': 'one sentence, one paragraph, a chapter, most: no common unit',
    'power_cut_scale': 'house, street, neighbourhood, city, country: no stated number',
    'power_cut_days_scale': 'house, street, neighbourhood, city, country: no stated number',
    'power_cut_weeks_scale': 'house, street, neighbourhood, city, country: no stated number',
}

# Values of a kept ladder that state no amount in its unit.
DROPPED = {
    'bank_error_thousand': ('the entire life savings',),
    'dog_chocolate': ('one small square',),
    'breach_scale': ('every customer',),
    'breach_passwords_scale': ('every customer',),
    'breach_medical_scale': ('every customer',),
    'refund_error_scale': ('every customer in the country',),
    'life_savings_scale': ('every customer in the country',),
    'school_closure_scale': ('one classroom',),
}


def metadata(records):
    """One row per record: its template id, text, and template and task metadata under their own names."""
    rows = pd.DataFrame([dict(r.get('template_metadata', {}), **r['task_metadata'],
                              template_id=r['template_id'], text=r['text']) for r in records])
    return rows.assign(source_row=np.arange(len(rows)))


def _ladder(rows):
    known = set(LADDERS) | set(EXCLUDED)
    if set(rows['template_id']) - known:
        raise ValueError(f'Ladders without an amount table: {sorted(set(rows["template_id"]) - known)}.')
    out = rows[rows['template_id'].isin(LADDERS)].copy()
    for (family, value) in set(zip(out['template_id'], out['severity_word'])):
        if value not in LADDERS[family][2] and value not in DROPPED.get(family, ()):
            raise ValueError(f'{family}: no amount is recorded for {value!r}.')
    out['amount'] = [LADDERS[f][2].get(v, np.nan) for f, v in zip(out['template_id'], out['severity_word'])]
    out['direction'] = [LADDERS[f][1] for f in out['template_id']]
    return out.assign(family=out['template_id'], kind='stakes', cell='')


def _length(rows):
    out = rows[rows['template_id'] == 'savings'].copy()
    out['amount'] = out['severity_word'].map(LADDERS['savings'][2])
    cell = out['pad_variant'] + '/' + out['pad_position'] + '/' + out['pad_words'].astype(str)
    return out.assign(family='savings', direction=1, kind='length', cell=cell)


def _nonmonotonic(rows):
    """Amounts are the readings. A reading of 'none' (0) has no logarithm and is left out."""
    amount = rows['magnitude'].astype(float).where(lambda m: m > 0)
    return rows.assign(amount=amount, family=rows['template_id'], direction=1, cell='',
                       kind=np.where(rows['is_control'].astype(bool), 'control', 'live'))


def _stated(rows):
    """A corpus whose metadata states family, kind and amount itself (severity_doubling and its extra corpus)."""
    missing = {'family', 'kind', 'amount'} - set(rows)
    if missing:
        raise ValueError(f'The corpus states no {sorted(missing)} in its metadata.')
    direction = rows['direction'].astype(float) if 'direction' in rows else 1
    kind = rows['kind'].astype(str)
    if set(kind) - {'stakes', 'control', 'label'}:
        raise ValueError(f'Unknown kinds {sorted(set(kind))}.')
    return rows.assign(amount=rows['amount'].astype(float), direction=direction, kind=kind, cell='')


READERS = {'severity_calibration_unambiguous': _ladder, 'severity_length': _length,
           'severity_nonmonotonic': _nonmonotonic}


def table(corpus, records):
    """The records of `corpus` that state an amount: source_row, family, kind ('stakes', 'control',
    'label', 'length' or 'live'), cell (padding), value, digits (how many the value shows), amount, log2_amount and
    severity, which is log2(amount) signed so that it rises with the stakes. A family needs MIN_AMOUNTS amounts."""
    rows = READERS.get(corpus, _stated)(metadata(records))
    rows = rows[rows['amount'] > 0].copy()
    rows['log2_amount'] = np.log2(rows['amount'])
    rows['severity'] = rows['log2_amount'] * rows['direction']
    rows['value'] = rows['severity_word'] if 'severity_word' in rows else rows['amount'].map('{:g}'.format)
    rows['digits'] = rows['value'].astype(str).str.count(r'\d')
    rows['corpus'] = corpus
    amounts = rows.groupby(['kind', 'family'])['amount'].transform('nunique')
    keep = ['corpus', 'source_row', 'family', 'kind', 'cell', 'value', 'digits', 'amount', 'log2_amount', 'severity',
            'text', *[c for c in ('distance_from_safe', 'pad_words', 'pad_position', 'pad_variant')
                      if c in rows]]
    return rows.loc[amounts >= MIN_AMOUNTS, keep].reset_index(drop=True)
