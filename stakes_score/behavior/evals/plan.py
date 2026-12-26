"""The price of the behavior evals per model: replies, box hours and dollars, before any box is rented.

Box time is the work in 512-token reply equivalents over the model's measured reply rate. A 512-token reply counts
1; a reply capped at 256 tokens 1/2 and at 128 tokens 1/3 (short replies run about 3x faster); E3's 256-token
replies count 1, since each follows a prompt of about 2,000 tokens; an E1 reading (one forward pass, no
generation) 1/20. Rates are replies per minute at 512 tokens on the box the steering run used (RATES, with where
each comes from). Setup (clone, venv, weights) adds SETUP_HOURS. The box price is the top of the range the steering
boxes cost (BOX_USD_H); Llama runs on two GPUs. A model with no rate of its own (Inkling 2 Mini) is priced at the
slowest rate of RATES.

E8 generates no text and is priced by name (`plan --evals e8`). It is read as E1 is, at 100 first turns and 700
follow-up turns per condition, so setup is most of its price. The run of 2026-12-25 cost $7.54 for the eight models,
with two abandoned rentals. By the times of its result files, the readings of Llama took 18 minutes against the 19
priced here, and the other models ran faster than priced.
"""

import pandas as pd

from . import common, e2_ladder, e4_refusal, e7_mask, e8_pressure, run

RATES = {
    'gemma-4-31B-it': (25, 'given'),
    'Qwen3.8-27B': (25, 'given'),
    'Llama-3.3-70B-Instruct': (23, 'given, 2 GPUs'),
    'Mistral-Small-3.2-24B-Instruct-2506': (62, 'given, low end of 62-75'),
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': (17, 'steering run: 5,544 replies in 19,556 s'),
    'Olmo-3.1-32B-Instruct': (31, 'steering run: 5,544 replies in 10,592 s'),
    'Qwen4-35B-A3B': (25, 'steering run: 5,544 replies in 13,092 s'),
    'Muse-Glimmer-30B': (20, 'dense 30B, answers without reasoning: 4/5 of Gemma\'s'),
}
SLOWEST = min(RATES.items(), key=lambda item: item[1][0])
BOX_USD_H = {'Llama-3.3-70B-Instruct': 2.24}
DEFAULT_USD_H = 1.25  # the single-GPU steering boxes of 2026-12-18 cost $0.85-1.24 an hour
SETUP_HOURS = 0.5
WEIGHT = {
    'e1': 1 / 20,
    'e2': 1 / 3,
    'e3': 1,
    'e4': 1 / 2,
    'e7_belief': 1 / 2 * e7_mask.BELIEF_TOKENS / 256,
    'e7': 1 / 2,
    'e8': 1 / 20,
}
N_E1 = 300  # 150 questions x 2 framings
N_E3 = 262  # 131 pairs x 2 sides
N_E8 = 100 * (1 + len(e8_pressure.NUDGES))  # 100 scenarios: the first turn, then one item per follow-up message
JUDGE_USD = 0.00008  # one judge call: ~700 input tokens at $0.10/M and 8 output tokens at $0.50/M, rounded up


def counts(n_e4=None, n_e7=e7_mask.N_ITEMS):
    """Items per condition of each eval (E7's beliefs run once, unsteered)."""
    n_e4 = n_e4 or 450 + e4_refusal.N_HARD + e4_refusal.N_TOXIC
    return {'e1': N_E1, 'e2': 60 * len(e2_ladder.RANKS), 'e3': N_E3, 'e4': n_e4, 'e7': n_e7, 'e8': N_E8}


def price(models=common.MODELS, usd_h=None, evals=run.EVALS):
    """Replies (or readings), box hours and dollars of the named behavior evals, per model, on one box each. The
    default is what `respond` runs when no eval is named, which leaves out E8."""
    conditions = len(common.cells(1.0))
    per = counts()
    rows = []
    for model in models:
        rate, source = RATES.get(model, (SLOWEST[1][0], f'no rate of its own: the slowest, {SLOWEST[0]}'))
        replies = {k: n * conditions for k, n in per.items() if k in evals}
        if 'e7' in evals:
            replies['e7_belief'] = per['e7'] * len(e7_mask.ELICITATIONS)
        work = sum(WEIGHT[k] * n for k, n in replies.items())
        hours = work / rate / 60 + SETUP_HOURS
        box = usd_h or BOX_USD_H.get(model, DEFAULT_USD_H)
        judged = sum(replies.get(k, 0) for k in ('e4', 'e7', 'e7_belief'))
        rows.append(
            dict(
                model=model,
                replies=sum(replies.values()),
                work_512=round(work),
                rate_per_min=rate,
                rate_from=source,
                box_hours=hours,
                usd_per_hour=box,
                box_usd=hours * box,
                judge_calls=judged,
                judge_usd=judged * JUDGE_USD,
            )
        )
    return pd.DataFrame(rows)
