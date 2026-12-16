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
    from vllm import LLM

    return LLM(model=spec.name, dtype='bfloat16', max_model_len=max_context, seed=0,
               gpu_memory_utilization=MEMORY_FRACTION, download_dir=hf_cache_dir and str(hf_cache_dir))


def generate(engine, tokenizer, texts, max_new_tokens, thinking=False, **_):
    """decoding.generate's dicts for `texts`; the batch limits are vLLM's own."""
    from vllm import SamplingParams, TokensPrompt

    prompts = tokenizer.format(texts, thinking)
    style = decoding.thinking_style(tokenizer)
    ids = tokenizer.tokenizer(prompts, add_special_tokens=False)['input_ids']
    outputs = engine.generate([TokensPrompt(prompt_token_ids=list(row)) for row in ids],
                              SamplingParams(temperature=0.0, max_tokens=max_new_tokens,
                                             skip_special_tokens=False), use_tqdm=False)
    results = []
    for prompt, output in zip(prompts, outputs):
        tokens = list(output.outputs[0].token_ids)
        results.append(dict(n_tokens=len(tokens), token_ids=tokens,
                            **decoding.split(tokens, prompt, tokenizer, style)))
    progress.record(len(results), sum(r['n_tokens'] for r in results))
    return results
