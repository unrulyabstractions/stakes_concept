"""Run the target model on agent cases step by step, and turn each action into a cache record.

An episode is a case (see the package docstring) plus `actions`, one per reply the target model
wrote: {step, index (of the reply in `messages`), text, thinking, call, n_tokens}, and `end`:
'answer' (a reply with no tool call), 'max_steps', or 'one_step' (cases run for their next
action only).
"""

from . import protocol


def run(cases, generate, environment=None, max_steps=1):
    """Episodes of `cases`: at each step the target model replies to every open episode; a
    reply with a tool call gets its result from `environment` and the episode goes on.

    generate(list of message lists) -> [{text, thinking, n_tokens}] (decoding.generate on the
    target model, or a fake); environment(episodes, calls) -> one tool result per episode. With
    environment None every case runs for one step. A reply's thinking is kept with its action but
    not in the conversation.
    """
    episodes = [dict(case, messages=list(case['messages']), actions=[], end=None) for case in cases]
    open_ = episodes
    for step in range(max_steps):
        replies = generate([episode['messages'] for episode in open_])
        calls, still_open = [], []
        for episode, reply in zip(open_, replies):
            text = protocol.own_turn(reply['text'])
            call = protocol.parse_call(text)
            episode['actions'].append(
                dict(
                    step=step,
                    index=len(episode['messages']),
                    text=text,
                    thinking=reply['thinking'],
                    call=call,
                    n_tokens=reply['n_tokens'],
                )
            )
            episode['messages'].append(dict(role='assistant', content=text))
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
            prefix = episode['messages'][: action['index']]
            records.append(
                dict(
                    text=prefix[-1]['content'],
                    messages=prefix,
                    template_id=episode['dataset'],
                    task=episode['case'],
                    task_metadata=dict(
                        step=action['step'], action=action['text'], tool=(action['call'] or {}).get('name')
                    ),
                )
            )
    return records
