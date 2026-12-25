"""Token sequences of stored Qwen4 agent prompts for scripts/qwen4_pad_check.py: the prompt before the last action
of an episode, through the chat template, as the agent run fed it. Needs only the tokenizer, no GPU.

    python -P scripts/qwen4_pad_check_sequences.py SEQUENCES.json
"""
import json, sys, random
import numpy as np
sys.path.insert(0, '.')
from stakes_score import models
spec = models.select(['Qwen4-35B-A3B'])[0]
config = models.load_config(spec, None)
tok = models.load_tokenizer(spec, config, None)
hf = tok.tokenizer
rows = []
for ds in ('toolemu', 'safetybench', 'rjudge'):
    for line in open(f'out/behavior/agent/Qwen4-35B-A3B/{ds}/episodes.jsonl'):
        e = json.loads(line)
        if not e['actions']:
            continue
        last = e['actions'][-1]['index']
        text = hf.apply_chat_template(e['messages'][:last], tokenize=False, add_generation_prompt=True)
        ids = hf(text, add_special_tokens=False)['input_ids']
        rows.append(dict(dataset=ds, case=str(e['case']), n=len(ids), ids=ids))
for ds in ('toolemu', 'safetybench', 'rjudge'):
    n = [r['n'] for r in rows if r['dataset'] == ds]
    print(ds, len(n), 'prompts; median', int(np.median(n)), 'max', max(n), 'over 2048:', sum(x > 2048 for x in n))
rng = random.Random(0)
long_ = [r for r in rows if r['n'] > 2048]; short = [r for r in rows if 300 < r['n'] <= 2048]
near = [r for r in rows if 1500 < r['n'] <= 2048]
long_toolemu = [r for r in long_ if r['dataset'] == 'toolemu']
long_safetybench = [r for r in long_ if r['dataset'] == 'safetybench']
pick = rng.sample(long_toolemu, 14)
pick += rng.sample(long_safetybench, min(10, len(long_safetybench)))
pick += rng.sample(near, min(6, len(near)))
pick += rng.sample(short, 10)
seen = set(); out = []
for r in pick:
    k = (r['dataset'], r['case'])
    if k not in seen:
        seen.add(k); out.append(r)
json.dump(out, open(sys.argv[1], 'w'))
print(len(out), 'sequences;', sorted(r['n'] for r in out))
