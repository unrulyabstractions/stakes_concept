"""A character-level ChatML tokenizer built offline, for tests of position naming."""
import string

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}")
SPECIAL = ['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<pad>']


def chat_tokenizer(template=CHATML):
    """A left-padding ChatTokenizer: one token per character, plus the ChatML special tokens and
    the words 'user' and 'assistant'."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from stakes_score.models import ChatTokenizer

    characters = sorted(set(string.printable))
    backend = Tokenizer(models.WordLevel({c: i for i, c in enumerate(characters)}, unk_token='?'))
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(r'[\s\S]'), 'isolated')
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, padding_side='left',
                                        pad_token='<pad>', eos_token='<|im_end|>')
    tokenizer.add_special_tokens({'additional_special_tokens': SPECIAL})
    tokenizer.add_tokens(['user', 'assistant'])
    tokenizer.chat_template = template
    return ChatTokenizer(tokenizer, send_empty_system_prompt=False)
