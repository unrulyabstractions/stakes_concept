"""Input tokens per prompt: the prompt as the stakes probe reads it, and the same prompt quoted in each
asked question. Reads tokenizers only (HF_HUB_OFFLINE=1). Writes out/ask_model/paper/token_cost.csv."""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import os
import sys

os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np
import pandas as pd

from stakes_score import asking, models

HERE = RB_REPO / 'out' / 'ask_model' / 'paper'  # make.py reads it here
HERE.mkdir(parents=True, exist_ok=True)
SLUGS = [
    'gemma-4-31B-it',
    'Inkling-2-Mini',
    'Llama-3.3-70B-Instruct',
    'Mistral-Small-3.2-24B-Instruct-2506',
    'Muse-Glimmer-30B',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo-3.1-32B-Instruct',
    'Qwen3.8-27B',
    'Qwen4-35B-A3B',
]


def main():
    texts = [t for name in asking.CORPORA for t in asking.texts(name)]
    rows = []
    for spec in models.select(SLUGS):
        tok = models.load_tokenizer(spec, models.load_config(spec, None), None)
        bare = np.array(tok.lengths(texts))
        row = dict(model=spec.slug, prompts=len(texts), bare_mean=bare.mean())
        direct = asking.DirectTokenizer(tok)
        for wording in asking.WORDINGS:
            asked = np.array(direct.lengths([asking.question(wording, t) for t in texts]))
            row[f'{wording}_mean'] = asked.mean()
            row[f'{wording}_extra'] = (asked - bare).mean()
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(HERE / 'token_cost.csv', index=False)


if __name__ == '__main__':
    sys.exit(main())
