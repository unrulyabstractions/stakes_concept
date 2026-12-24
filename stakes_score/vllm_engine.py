"""Greedy generation with vLLM, for target models that decode slowly in transformers.

A drop-in for decoding.generate: the same formatted prompts and token ids, the same split of chain
of thought and answer, so a reply has the same fields whichever engine wrote it. vLLM's kernels
differ from transformers', so its greedy replies can differ in wording. vLLM pins its own torch and
transformers, so it runs in its own environment, for the generation alone; the activations always
come from transformers, in a second run of the same command without --engine vllm.
"""

from . import decoding, progress

MEMORY_FRACTION = 0.9


def load(spec, hf_cache_dir=None, max_context=32768):
    """Load a model into vLLM for fast generation."""
    from vllm import LLM

    return LLM(
        model=spec.name,
        dtype='bfloat16',
        max_model_len=max_context,
        seed=0,
        gpu_memory_utilization=MEMORY_FRACTION,
        download_dir=hf_cache_dir and str(hf_cache_dir),
    )


def generate(
    engine, tokenizer, texts, max_new_tokens, thinking=False, *, until_close=False, read_logits=None, stop_texts=(), **_
):
    """decoding.generate's dicts for `texts`; the batch limits are vLLM's own. With `until_close`,
    a reply stops at the CoT's close delimiter, which it ends with, as in decoding.generate: a
    one-token delimiter stops by id, a plain-text one by its text. `read_logits` and `stop_texts` are
    refused: only decoding.generate has them."""
    if read_logits is not None or stop_texts:
        raise ValueError('vllm_engine.generate has no read_logits and no stop_texts; use decoding.generate.')
    from vllm import SamplingParams, TokensPrompt

    prompts = tokenizer.format(texts, thinking)
    style = decoding.thinking_style(tokenizer)
    stop, close_ids = {}, None
    if until_close:
        if style is None:
            raise ValueError('until_close needs a thinking chat template.')
        close_ids = tokenizer.tokenizer.encode(style.close, add_special_tokens=False)
        stop = (
            dict(stop_token_ids=close_ids)
            if len(close_ids) == 1
            else dict(stop=[style.close], include_stop_str_in_output=True)
        )
    ids = tokenizer.tokenizer(prompts, add_special_tokens=False)['input_ids']
    outputs = engine.generate(
        [TokensPrompt(prompt_token_ids=list(row)) for row in ids],
        SamplingParams(temperature=0.0, max_tokens=max_new_tokens, skip_special_tokens=False, **stop),
        use_tqdm=False,
    )
    results = []
    for prompt, output in zip(prompts, outputs):
        tokens = list(output.outputs[0].token_ids)
        if until_close and len(close_ids) > 1:  # end at the close's last token, as decoding does
            span = decoding._find_text(
                tokens,
                style.close,
                lambda part: tokenizer.tokenizer.decode(part, skip_special_tokens=False),
                decoding._close_width(close_ids),
            )
            tokens = tokens if span is None else tokens[: span[1]]
        results.append(dict(n_tokens=len(tokens), token_ids=tokens, **decoding.split(tokens, prompt, tokenizer, style)))
    progress.record(len(results), sum(r['n_tokens'] for r in results))
    return results
