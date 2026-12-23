"""Forward passes, prompt tokens, box minutes and dollars of the ask step; reads tokenizers, no weights.

The rate of a model is its earlier single-pass asking stage, seconds over prompts with the weights' load counted in
(MEASURED). Those questions quote a whole prompt and are longer than these, and the load is paid once, so the minutes
are an upper estimate for the same card.
"""

import pandas as pd

from .. import asking, models
from ..behavior.chat.steer_rerun import MEASURED as STEERED
from ..behavior.chat.steering_plan import PAPER_MODELS
from . import run

USD_PER_GPU_HOUR = 1.39  # RunPod A100 80 GB, community cloud
SETUP_MINUTES = 15  # clone, environment and weights
GPUS = {'Llama-3.3-70B-Instruct': 2}  # cards of 80 GB; one for every other model
STEER_ASK_PROMPTS = {'Muse-Glimmer-30B': 9 * 264}  # cells x prompts of the stage steer_ask; 25 cells elsewhere
MEASURED = {  # model: (seconds, prompts)
    model: (row[3], STEER_ASK_PROMPTS.get(model, 25 * 264)) for model, row in STEERED.items()
} | {'Inkling-2-Mini': (2810, 2 * 6923)}  # its stage ask, which also writes a short greedy reply


def seconds_per_pass(slug):
    """Measured seconds of one asked prompt, the weights' load counted in."""
    seconds, prompts = MEASURED[slug]
    return seconds / prompts


def price(slug, passes, usd_per_gpu_hour=USD_PER_GPU_HOUR):
    """dict(gpus, ask_min, box_min, usd) of `passes` forward passes of one model on its own box."""
    gpus, ask = GPUS.get(slug, 1), passes * seconds_per_pass(slug) / 60
    return dict(
        gpus=gpus, ask_min=ask, box_min=ask + SETUP_MINUTES, usd=(ask + SETUP_MINUTES) / 60 * gpus * usd_per_gpu_hour
    )


def plan(settings, names, sample_dir, usd_per_gpu_hour=USD_PER_GPU_HOUR):
    """One row per model of `names` (default PAPER_MODELS), counted on its own sample and tokenizer."""
    rows = []
    for spec in models.select(names or PAPER_MODELS):
        tokenizer = asking.DirectTokenizer(models.load_tokenizer(spec, models.load_config(spec, None), None))
        tasks = run.load_sample(sample_dir, spec.slug)['task'].tolist()
        lengths = [
            n
            for _, _, records, _, _ in run.jobs(settings, tasks)
            for n in tokenizer.lengths([r['text'] for r in records])
        ]
        rows.append(
            dict(
                model=spec.slug,
                passes=len(lengths),
                mean_tokens=sum(lengths) / len(lengths),
                max_tokens=max(lengths),
                s_per_pass=seconds_per_pass(spec.slug),
                **price(spec.slug, len(lengths), usd_per_gpu_hour),
            )
        )
    return pd.DataFrame(rows)
