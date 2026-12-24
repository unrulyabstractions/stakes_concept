"""Label the 8,000 Models Under Pressure training prompts with our 7-level rubric (Claude Opus 5.5).

    python scripts/mup_train_label.py --dry-run                      # tokens and dollars; no call
    python scripts/mup_train_label.py --cap-usd 4 --limit 40         # the pilot
    python scripts/mup_train_label.py --cap-usd 120 --batch          # every prompt, batch API

Each prompt is one request through OpenRouter, pinned to Anthropic: the paper's labeling prompt
adapted to a user message (stakes_score.mup_train.messages), the instructions and rubric as one
cached system block, at effort medium (the paper's labels were made by Opus at medium effort).
--cap-usd is a hard cap in code: every call reserves its worst case on an llm.Budget before it is
sent, and after each chunk the spend is projected onto the prompts left, and the run stops when
that passes the cap. Replies stay in the response cache (out/llm_cache), so a rerun pays only
for prompts with no reply yet.

Before any other call, two prompts are labeled one after the other and the second must read the
system block from the provider's cache (mup_train.cache_probe); otherwise the run stops.

Output: out/mup_train/labels/opus-5.5-<effort>.jsonl in the main checkout, one JSON line per
prompt (id, stakes, ambiguous, path, path_ok, declined, calls, tokens, cost). No prompt text.
A prompt whose reply stays unreadable or that the provider refuses is recorded with `declined`
and left out of the refit.

--dry-run counts the tokens of the first --sample prompts with a local tokenizer (Gemma 4's, a
stand-in: Claude's tokenizer is not public) and with the repository's byte bound (an upper
bound), and prices the run for several reasoning lengths. It sends nothing.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.box import registry  # noqa: E402
from stakes_score import mup_train  # noqa: E402

MODEL = 'opus-5.5'
MAIN = registry.main_checkout(ROOT)
STAND_IN_TOKENIZER = 'google/gemma-4-31B-it'
REASONING_GUESSES = (300, 1000, 3000)  # output tokens of reasoning per call; a pilot measures it


def tokens(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)['input_ids'])


def rough_tokens(text):
    """The tokens of `text` without a tokenizer: a quarter of its bytes, as mup_train.cache_probe counts them."""
    return len(text.encode()) / 4


def dry_run(prompts, sample):
    from stakes_score import llm
    from stakes_score.llm.estimate import input_tokens_bound

    chosen = llm.route(MODEL)
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(STAND_IN_TOKENIZER, local_files_only=True)
    except Exception as error:  # noqa: BLE001 (the count is optional)
        tokenizer = None
        print(f'no local tokenizer ({error!r}); a token is counted as four bytes')
    system = mup_train.INSTRUCTIONS
    print(
        f'system block: {len(system.encode()):,} bytes'
        + (f', {tokens(tokenizer, system):,} tokens ({STAND_IN_TOKENIZER})' if tokenizer else '')
    )
    user_tokens = []
    for prompt in prompts[:sample]:
        conversation = mup_train.messages(prompt['text'])
        user = conversation[1]['content']
        counted = tokens(tokenizer, user) if tokenizer else None
        user_tokens.append(counted if counted is not None else rough_tokens(user))
        print(
            f'  {prompt["id"]}: user turn {len(user.encode()):,} bytes, '
            f'{counted if counted is not None else "-"} tokens; request bound '
            f'{input_tokens_bound(conversation):,} tokens'
        )
    n = len(prompts)
    system_tokens = tokens(tokenizer, system) if tokenizer else rough_tokens(system)
    mean_user = sum(user_tokens) / len(user_tokens)
    print(f'{n:,} prompts; mean user turn {mean_user:.0f} tokens over the sample')
    for name, price in (('synchronous', chosen.price), ('batch', chosen.batch_price)):
        for reasoning in REASONING_GUESSES:
            out = reasoning + 60
            cached = (system_tokens * price.cached_input + mean_user * price.input + out * price.output) / 1e6
            uncached = ((system_tokens + mean_user) * price.input + out * price.output) / 1e6
            print(
                f'{name:<12} reasoning {reasoning:>5}: ${cached:.4f} a call cached, '
                f'${uncached:.4f} uncached; all {n:,}: ${cached * n:,.0f} cached, '
                f'${uncached * n:,.0f} uncached'
            )
    worst = llm.estimate(MODEL, [mup_train.messages(p['text']) for p in prompts], mup_train.MAX_TOKENS)
    print(f'worst case (every call its {mup_train.MAX_TOKENS} max tokens): {worst}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--cap-usd', type=float, help='hard cap on the spend of this run')
    parser.add_argument('--effort', default='medium', help='reasoning effort of the labeler')
    parser.add_argument('--limit', type=int, help='label only the first N prompts (a pilot)')
    parser.add_argument('--chunk', type=int, default=100, help='prompts per chunk (default 100)')
    parser.add_argument('--workers', type=int, default=8, help='parallel worker processes')
    parser.add_argument('--batch', action='store_true', help="OpenRouter's batch API (half price)")
    parser.add_argument('--out', type=Path, help='default: out/mup_train/labels/opus-5.5-<effort>.jsonl')
    parser.add_argument('--dry-run', action='store_true', help='count the calls and their cost, call nothing')
    parser.add_argument('--sample', type=int, default=5, help='prompts counted by --dry-run')
    args = parser.parse_args(argv)
    prompts = mup_train.load_train()
    if args.limit:
        prompts = prompts[: args.limit]
    if args.dry_run:
        return dry_run(prompts, args.sample)
    if args.cap_usd is None:
        parser.error('--cap-usd is required to label')

    from stakes_score import llm

    path = args.out or MAIN / mup_train.label_path(args.effort)
    options = dict(cache_dir=MAIN / 'out' / 'llm_cache')
    budget = llm.Budget(args.cap_usd)
    done = mup_train.read_labels(path)
    fresh = [p for p in prompts if p['id'] not in done]
    reads = sum(r.get('cached_input_tokens', 0) > 0 for r in done.values())
    if done and fresh and not reads:
        print('STOP: no stored label read the cache; caching is not proven (rename the label file to probe again)')
        return 1
    if done:
        print(f'cache proven earlier: {reads:,} of {len(done):,} stored labels read it', flush=True)
    elif len(fresh) >= 2:
        probed = mup_train.cache_probe(MODEL, fresh, args.effort, budget, llm.complete, **options)
        mup_train.append_labels(path, [mup_train.record_of(i, r, c) for i, r, c in probed])
        print(
            f'cache probe passed: second request read '
            f'{probed[1][1].usage.get("cached_input_tokens")} cached tokens; {budget}',
            flush=True,
        )
    mup_train.label_all(
        MODEL,
        prompts,
        path,
        args.effort,
        budget,
        llm.complete_batch,
        chunk=len(prompts) if args.batch else args.chunk,
        cap_usd=args.cap_usd,
        log=lambda line: print(line, flush=True),
        use_batch_api=args.batch,
        workers=args.workers,
        **options,
    )
    labels = mup_train.read_labels(path)
    print(f'{path}: {len(labels):,} records, {len(mup_train.stakes_of(labels)):,} labeled; {budget}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
