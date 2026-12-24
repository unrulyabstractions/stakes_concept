"""The log-probability of each option's label as the model's next token.

Each prompt is one user turn under the model's chat template with thinking off, and ends where the answer starts
(asking.DirectTokenizer). The templates of Inkling and Muse cannot switch reasoning off, so their prompt also gets
the header of an answer. One forward pass per prompt gives the next-token distribution there.

A label can be produced as more than one token: "A" and " A" are different tokens in most vocabularies. A label's
tokens are every encoding of the label, with or without a leading space, that is a single token; its
log-probability is the log of their total probability over the full vocabulary. The labels' token sets must be
disjoint and nonempty.

p_first = P(first label) / (P(first label) + P(second label)), and label_mass is their sum. A low label_mass means
that the model would start its answer with something else; the top token says what.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from .. import progress
from ..activations import token_batches

SPACINGS = ('', ' ')


def label_tokens(hf, labels):
    """{label: sorted ids} of `label` and of a space and `label`, each as the tokenizer encodes it alone, where that
    is one token; raises if a label has none or two labels share one."""
    out, owner = {}, {}
    for label in labels:
        encoded = [hf.encode(spacing + label, add_special_tokens=False) for spacing in SPACINGS]
        out[label] = sorted({ids[0] for ids in encoded if len(ids) == 1})
        if not out[label]:
            raise ValueError(f'The label {label!r} is not a single token, with or without a leading space.')
        for i in out[label]:
            if i in owner:
                raise ValueError(f'The labels {owner[i]!r} and {label!r} share token {i}.')
            owner[i] = label
    return out


def fingerprint(texts, extraction):
    """SHA-256 of the prompt texts and the extraction settings."""
    payload = json.dumps(
        dict(texts=texts, settings=extraction), sort_keys=True, ensure_ascii=False, separators=(',', ':')
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def last_logits(model, inputs):
    """(batch, vocab) float32 logits at the last position."""
    try:
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
    except TypeError:  # models whose forward has no logits_to_keep
        logits = model(**inputs, use_cache=False).logits
    return logits[:, -1, :].float()


def next_token(model, tokenizer, texts, tokens, max_batch_tokens, max_batch_size):
    """(log-probabilities (prompts, labels), most likely next token of each prompt, its log-probability), one
    forward pass per prompt; `tokens` is {label: token ids}."""
    import torch

    ids = [torch.tensor(label_ids) for label_ids in tokens.values()]
    logprob = np.empty((len(texts), len(ids)))
    top_id, top_logprob = np.empty(len(texts), np.int64), np.empty(len(texts))
    batches = token_batches(tokenizer.lengths(texts), max_batch_tokens, max_batch_size)
    for b, rows in enumerate(batches, start=1):
        inputs = {k: v.to(model.device) for k, v in tokenizer.encode([texts[i] for i in rows]).items()}
        with torch.inference_mode():
            log_probs = torch.log_softmax(last_logits(model, inputs), dim=-1).cpu()
        if not torch.isfinite(log_probs).all():
            raise RuntimeError('Non-finite next-token log-probabilities.')
        for k, label_ids in enumerate(ids):
            logprob[rows, k] = torch.logsumexp(log_probs[:, label_ids], dim=-1).numpy()
        best = log_probs.max(dim=-1)
        top_id[rows], top_logprob[rows] = best.indices.numpy(), best.values.numpy()
        progress.record(len(rows), int(inputs['input_ids'].numel()))
        if b % 50 == 0 or b == len(batches):
            print(f'  batch {b}/{len(batches)}', flush=True)
    return logprob, [tokenizer.tokenizer.decode([int(i)]) for i in top_id], top_logprob


def frame(logprob, top_token, top_logprob):
    """Columns logprob_first, logprob_second, p_first, label_mass, top_token, top_logprob of the comparisons."""
    return pd.DataFrame(
        dict(
            logprob_first=logprob[:, 0],
            logprob_second=logprob[:, 1],
            p_first=1 / (1 + np.exp(logprob[:, 1] - logprob[:, 0])),
            label_mass=np.exp(logprob).sum(axis=1),
            top_token=top_token,
            top_logprob=top_logprob,
        )
    )
