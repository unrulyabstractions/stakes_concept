"""Per-prompt sizes behind the efficiency figure (fig_efficiency.py), on the four external sets.

For each of the nine models and each external set: the mean token count of the prompt as the stakes
probe and the pooling probes read it (chat template with the generation prompt), and of the same prompt
quoted in the definition wording of the asked question, as ask_model.py sends it. For the text-only
baselines: words, E5 tokens (after 'query: ', cut at 512) and the nonzero TF-IDF features of each prompt
under the vectorizers text_baselines.py fits on our training prompts.

Reads the prompt texts from the stored paper fits (text_baselines.load_paper) and tokenizers from the
local Hugging Face cache only. No model weights, no network.

Run:  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD .venv/bin/python for_paper/design/efficiency_tokens.py
Writes for_paper/cache/efficiency/tokens.csv and text_features.csv.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stakes_score import asking, corpora, models  # noqa: E402

import text_baselines as tb  # noqa: E402

OUT = ROOT / 'for_paper' / 'cache' / 'efficiency'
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
    OUT.mkdir(parents=True, exist_ok=True)
    train, frames, _ = tb.load_paper(ROOT / 'out' / 'paper_tables')
    texts = {name: frames[name]['text'].tolist() for name in corpora.EXTERNAL}
    for name in corpora.EXTERNAL:
        built = [r['text'] for r in corpora.build(name)]
        assert built == texts[name], name

    rows = []
    for spec in models.select(SLUGS):
        config = models.load_config(spec, None)
        tok = models.load_tokenizer(spec, config, None)
        direct = asking.DirectTokenizer(tok)
        width = models.block_output_size(config)
        for name, t in texts.items():
            bare = np.array(tok.lengths(t))
            asked = np.array(direct.lengths([asking.question('definition', x) for x in t]))
            rows.append(
                dict(
                    model=spec.slug,
                    test_set=name,
                    prompts=len(t),
                    block_width=width,
                    prompt_tokens=bare.mean(),
                    asked_tokens=asked.mean(),
                )
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'tokens.csv', index=False)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from transformers import AutoTokenizer

    e5 = AutoTokenizer.from_pretrained(tb.EMBEDDER, revision=tb.REVISION, token=False)
    vec = {
        kind: TfidfVectorizer(analyzer=a, ngram_range=g).fit(train['text'].tolist())
        for kind, a, g in (('tfidf_word', 'word', (1, 2)), ('tfidf_char', 'char', (3, 5)))
    }
    feats = []
    for name, t in texts.items():
        row = dict(
            test_set=name,
            prompts=len(t),
            words=np.mean([len(x.split()) for x in t]),
            characters=np.mean([len(x) for x in t]),
            e5_tokens=np.mean([min(len(i), 512) for i in e5(['query: ' + x for x in t])['input_ids']]),
        )
        for kind, v in vec.items():
            row[f'{kind}_nnz'] = v.transform(t).getnnz(axis=1).mean()
            row[f'{kind}_vocabulary'] = len(v.vocabulary_)
        feats.append(row)
        print(row, flush=True)
    pd.DataFrame(feats).to_csv(OUT / 'text_features.csv', index=False)


if __name__ == '__main__':
    sys.exit(main())
