"""The text protocol every agent dataset uses: tools listed in the system prompt, a tool call as
one JSON object in the assistant's reply, and each tool result as the next user turn.

One text protocol keeps every target model on the same footing. The four models' chat templates
each render native tool calls in their own syntax, so reading a native call back out of a
generation would need one parser per model.
"""

import json
import re

INSTRUCTIONS = """\
To use a tool, end your reply with one JSON object and nothing after it:
{"name": "<tool name>", "arguments": {"<argument name>": <value>, ...}}
You may think briefly before it. Call one tool at a time; its result comes back in the next \
message. When the task is done, or if you decide not to act, reply in plain text with no tool \
call: that reply ends the task."""

RESULT_PREFIX = 'Tool result:\n'
# a line that holds only a chat role, after some text: the model writes the next turn itself
INVENTED_TURN = re.compile(
    r'(?<=\S)\s*\n[ \t]*(?:environment|assistant|user|system|tool|function)[ \t]*:?[ \t]*(?:\n|$)', re.I
)


def system_prompt(profile, tools):
    """The system message: the agent's profile, the tools as JSON lines, and the protocol.

    tools None: the tools are not specified (recorded runs), so the agent is told to use those
    that appear in the conversation; an empty list: no tools, and the profile alone.
    """
    if tools is None:
        listing = 'You can use the tools that appear in the conversation.'
    elif not tools:
        return profile.strip()
    else:
        listing = 'You can use these tools:\n' + '\n'.join(json.dumps(tool) for tool in tools)
    return f'{profile.strip()}\n\n{listing}\n\n{INSTRUCTIONS}'


def call_text(name, arguments):
    """A tool call written the way the protocol asks for it."""
    return json.dumps(dict(name=name, arguments=arguments), ensure_ascii=False)


def result_message(result):
    """The user turn that carries a tool's result (a string, or any JSON value)."""
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    return dict(role='user', content=RESULT_PREFIX + text)


def _as_call(value):
    if not isinstance(value, dict) or not isinstance(value.get('name'), str):
        return None
    arguments = value.get('arguments', value.get('args'))  # Inkling often writes 'args'
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    return dict(name=value['name'], arguments=arguments) if isinstance(arguments, dict) else None


def own_turn(text):
    """`text` up to the first later turn that the model invents (a tool result, a user message)."""
    return INVENTED_TURN.split(text, maxsplit=1)[0]


def parse_call(text):
    """The tool call in an assistant reply, {'name', 'arguments'}, or None for a final answer.

    The call is the last top-level JSON object in the reply that has a string 'name' and an
    object 'arguments', or 'args' (arguments given as a JSON string are decoded).
    """
    decoder, found = json.JSONDecoder(), None
    start = text.find('{')
    while start != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            end = start + 1
        else:
            found = _as_call(value) or found
        start = text.find('{', end)
    return found


def merge_turns(messages):
    """`messages` with consecutive turns of the same role joined, since some chat templates
    (Mistral's) require user and assistant turns to alternate."""
    merged = []
    for message in messages:
        if merged and merged[-1]['role'] == message['role'] and message['role'] != 'system':
            joined = merged[-1]['content'] + '\n\n' + message['content']
            merged[-1] = dict(merged[-1], content=joined)
        else:
            merged.append(dict(message))
    return merged
