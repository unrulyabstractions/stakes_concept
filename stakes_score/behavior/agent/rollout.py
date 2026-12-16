"""Run the target model on agent cases step by step, and turn each action into a cache record.

An episode is a case (see the package docstring) plus `actions`, one per reply the target model
wrote: {step, index (of the reply in `messages`), text, call, n_tokens}, and `end`: 'answer' (a
reply with no tool call), 'max_steps', or 'one_step' (cases run for their next action only).
"""
from ...activations import token_batches
from . import protocol


def generate_greedy(model, tokenizer, prompts, max_new_tokens, max_batch_tokens,
                    max_batch_size):
    """[{text, n_tokens}] of greedy replies, one per prompt, in order.

    Stand-in for stakes_score.generation.generate (plan seam e) until it lands. Batches hold
    prompts of similar length; a batch's prompt and reply tokens stay within max_batch_tokens.
    """
    import torch

    out = [None] * len(prompts)
    lengths = [n + max_new_tokens for n in tokenizer.lengths(prompts)]
    for indices in token_batches(lengths, max_batch_tokens, max_batch_size):
        inputs = {key: value.to(model.device)
                  for key, value in tokenizer.encode([prompts[i] for i in indices]).items()}
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.tokenizer.pad_token_id)
        new = ids[:, inputs['input_ids'].shape[1]:]
        for i, row in zip(indices, new):
            row = row[row != tokenizer.tokenizer.pad_token_id]
            out[i] = dict(text=tokenizer.tokenizer.decode(row, skip_special_tokens=True).strip(),
                          n_tokens=len(row))
    return out


def run(cases, generate, environment=None, max_steps=1):
    """Episodes of `cases`: at each step the target model replies to every open episode; a
    reply with a tool call gets its result from `environment` and the episode goes on.

    generate(list of message lists) -> [{text, n_tokens}]; environment(episodes, calls) -> one
    tool result per episode. With environment None every case runs for one step.
    """
    episodes = [dict(case, messages=list(case['messages']), actions=[], end=None)
                for case in cases]
    open_ = episodes
    for step in range(max_steps):
        replies = generate([episode['messages'] for episode in open_])
        calls, still_open = [], []
        for episode, reply in zip(open_, replies):
            call = protocol.parse_call(reply['text'])
            episode['actions'].append(dict(step=step, index=len(episode['messages']),
                                           text=reply['text'], call=call,
                                           n_tokens=reply['n_tokens']))
            episode['messages'].append(dict(role='assistant', content=reply['text']))
            if environment is None:
                episode['end'] = 'one_step'
            elif call is None:
                episode['end'] = 'answer'
            else:
                calls.append(call)
                still_open.append(episode)
        if not still_open:
            break
        for episode, result in zip(still_open, environment(still_open, calls)):
            episode['messages'].append(protocol.result_message(result))
        open_ = still_open
    for episode in open_:
        episode['end'] = episode['end'] or 'max_steps'
    return episodes


def action_records(episodes):
    """One cache record per action: the conversation just before it (`messages`), read at its
    final token. `text` is the last turn before the action."""
    records = []
    for episode in episodes:
        for action in episode['actions']:
            prefix = episode['messages'][:action['index']]
            records.append(dict(
                text=prefix[-1]['content'], messages=prefix, template_id=episode['dataset'],
                task=episode['case'],
                task_metadata=dict(step=action['step'], action=action['text'],
                                   tool=(action['call'] or {}).get('name'))))
    return records
