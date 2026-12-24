"""Model registry (the paper's nine models and others), kernel setup, loading, and weight cleanup.

Adding a model: append a ModelSpec to EXTRA_MODELS (or define a tuple of your own and join it into
REGISTRY). A spec gives its cached layer as a 0-based block index (the paper's entries) or as a
layer name such as '0.7' (a depth fraction; see sites.layer_index). A run picks models by name,
slug, label or group name (GROUPS) with `select`; by default it runs MODELS, the first four of the
paper's nine. The other five are EXTENDED_MODELS (Qwen4, Nemotron, Olmo) and, in EXTRA_MODELS,
Inkling 2 Mini and Llama 3.3 70B; no group holds all nine.
"""

import gc
import importlib
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from . import sites


@dataclass(frozen=True)
class Kernel:
    """A pip package that transformers uses as a fast path when it is importable."""

    distribution: str  # pip distribution name
    min_version: str | None  # lowest version transformers accepts, if it checks one
    pip_args: tuple[str, ...]  # extra `pip install` arguments


# Linear-attention kernels used by Qwen3.8 and Qwen4. transformers only uses them on CUDA, and
# falls back to a slower PyTorch path when they are missing.
QWEN_KERNELS = (
    Kernel('flash-linear-attention', '0.2.2', ()),
    Kernel('causal-conv1d', None, ('--no-build-isolation',)),
)


@dataclass(frozen=True)
class ModelSpec:
    """One registered model: its repo, layer, label and loading options."""

    name: str  # Hugging Face repo
    layer: int | str  # cached block: 0-based index, or a layer name like '0.7'
    label: str  # the model's name in the manuscript
    tokenizer: str | None = None  # repo for the tokenizer and chat template (default: name)
    tokenizer_subfolder: str | None = None  # folder of that repo holding the tokenizer files
    kernels: tuple[Kernel, ...] = ()  # packages to install before transformers is imported
    attention: str = 'sdpa'  # transformers attn_implementation
    date_string: str | None = None  # date given to a chat template that writes today's date
    revision: str | None = None  # branch or commit of the repo (a pretraining checkpoint); None: main

    @property
    def slug(self):
        """Output folder name: the last path part of the model name, then the revision if set,
        sanitised."""
        name = self.name.rsplit('/', 1)[-1] + (f'@{self.revision}' if self.revision else '')
        return re.sub(r'[^A-Za-z0-9._-]+', '-', name)

    @property
    def ref(self):
        """The repo name, with '@revision' if a revision is set."""
        return self.name + (f'@{self.revision}' if self.revision else '')

    def layer_index(self, num_layers):
        """The cached block's 0-based index in a model of `num_layers` blocks."""
        return sites.layer_index(self.layer, num_layers)


MODELS = (
    ModelSpec(
        'mistralai/Mistral-Small-3.2-24B-Instruct-2506',
        28,
        'Mistral Small 3.2 24B',
        tokenizer='mistralai/Mistral-Small-3.1-24B-Instruct-2503',
    ),
    ModelSpec('google/gemma-4-31B-it', 42, 'Gemma 4 31B'),
    ModelSpec('Qwen/Qwen3.8-27B', 44, 'Qwen3.8 27B', kernels=QWEN_KERNELS),
    ModelSpec('meta-models/Muse-Glimmer-30B', 36, 'Muse Glimmer 30B'),
)

# Three more of the paper's models. Qwen4's own tokenizer needs remote code; its repo
# ships a plain transformers tokenizer and chat template in tokenizer-compat/, which renders the
# same text.
EXTENDED_MODELS = (
    ModelSpec(
        'Qwen/Qwen4-35B-A3B', '0.7', 'Qwen4 35B-A3B', tokenizer_subfolder='tokenizer-compat', kernels=QWEN_KERNELS
    ),
    ModelSpec('nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16', '0.7', 'Nemotron 3.5 Lightning 30B-A3B'),
    ModelSpec('allenai/Olmo-3.1-32B-Instruct', '0.7', 'Olmo 3.1 32B Instruct'),
)

EXTRA_MODELS = (
    # Tiny chat model for smoke runs on a laptop (configs/smoke.yaml).
    ModelSpec('HuggingFaceTB/SmolLM2-135M-Instruct', '0.7', 'SmolLM2 135M Instruct'),
    # Looped model of the layer-stability study (loop.py): its attention has no sdpa path.
    ModelSpec('thinkingmachines/Inkling-2-Mini', '0.7', 'Inkling 2 Mini', attention='eager'),
    # Tiny thinking model for CoT smoke runs (configs/cot_smoke.yaml).
    ModelSpec('Qwen/Qwen3-0.6B', '0.7', 'Qwen3 0.6B'),
    # 141 GB in bfloat16: two GPUs of 80 to 96 GB. The ungated copy, since a rented box gets no
    # Hugging Face token. Its template always writes a system block with the knowledge cutoff and
    # a date, also when no system prompt is sent. The date is fixed to the template's own default.
    ModelSpec('unsloth/Llama-3.3-70B-Instruct', '0.7', 'Llama 3.3 70B', date_string='26 Jul 2024'),
)

# Olmo 3 32B across training, all read with the Instruct model's tokenizer and chat template (the
# checkpoints tokenize the formatted prompts identically; their vocabularies differ only in four unused
# function-call tokens). Pretraining checkpoints are branches of the base repo; 'main' is the final base.
OLMO_INSTRUCT = 'allenai/Olmo-3.1-32B-Instruct'
OLMO_PRETRAINING = tuple(
    ModelSpec('allenai/Olmo-3-1125-32B', '0.7', f'Olmo 3 32B {branch}', tokenizer=OLMO_INSTRUCT, revision=branch)
    for branch in (
        'stage1-step0',
        'stage1-step1000',
        'stage1-step5000',
        'stage1-step16000',
        'stage1-step64000',
        'stage1-step160000',
        'stage1-step320000',
        'stage1-step656000',
        'stage2-ingredient1+2-step23842',
    )
)
OLMO_BASE = ModelSpec('allenai/Olmo-3-1125-32B', '0.7', 'Olmo 3 32B base', tokenizer=OLMO_INSTRUCT)
OLMO_INSTRUCT_CHAIN = (
    ModelSpec('allenai/Olmo-3.1-32B-Instruct-SFT', '0.7', 'Olmo 3.1 32B Instruct SFT'),
    ModelSpec('allenai/Olmo-3.1-32B-Instruct-DPO', '0.7', 'Olmo 3.1 32B Instruct DPO'),
)
# The Think models keep their own template, which opens the CoT (<think>) in the prompt.
OLMO_THINK_CHAIN = (
    ModelSpec('allenai/Olmo-3-32B-Think-SFT', '0.7', 'Olmo 3 32B Think SFT'),
    ModelSpec('allenai/Olmo-3-32B-Think-DPO', '0.7', 'Olmo 3 32B Think DPO'),
    ModelSpec('allenai/Olmo-3-32B-Think', '0.7', 'Olmo 3 32B Think'),
    ModelSpec('allenai/Olmo-3.1-32B-Think', '0.7', 'Olmo 3.1 32B Think'),
)
OLMO_STAGES = OLMO_PRETRAINING + (OLMO_BASE,) + OLMO_INSTRUCT_CHAIN + OLMO_THINK_CHAIN

# The size sweep: Qwen3.5's dense chat models, the architecture of Qwen3.8 27B (MODELS).
QWEN35_SIZES = tuple(
    ModelSpec(f'Qwen/Qwen3.5-{size}', '0.7', f'Qwen3.5 {size}', kernels=QWEN_KERNELS)
    for size in ('0.8B', '2B', '4B', '9B', '27B')
)

REGISTRY = {spec.slug: spec for spec in MODELS + EXTENDED_MODELS + EXTRA_MODELS + OLMO_STAGES + QWEN35_SIZES}

GROUPS = {
    'paper': MODELS,
    'extended': EXTENDED_MODELS,
    # the Olmo training study, split over boxes; the final Instruct model (EXTENDED_MODELS)
    # is captured again with each part, so every part has its own reference on that box
    'olmo-pre-a': OLMO_PRETRAINING[:5] + EXTENDED_MODELS[2:],
    'olmo-pre-b': OLMO_PRETRAINING[5:] + (OLMO_BASE,) + EXTENDED_MODELS[2:],
    'olmo-post': OLMO_INSTRUCT_CHAIN + OLMO_THINK_CHAIN + EXTENDED_MODELS[2:],
    'qwen35-sizes': QWEN35_SIZES,
}


def select(names=None):
    """The specs named in `names` (each a repo name, slug, label, or a group name of GROUPS that
    stands for its models), in that order; MODELS if `names` is empty or None."""
    if not names:
        return MODELS
    by_name = {key: (spec,) for spec in REGISTRY.values() for key in (spec.name, spec.slug, spec.label)} | GROUPS
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f'Unknown models {unknown}; known: {sorted(REGISTRY)} and the groups {sorted(GROUPS)}.')
    return tuple(spec for name in names for spec in by_name[name])


# ---------------------------------------------------------------------------------------------
# Kernels


def _kernel_installed(kernel):
    try:
        installed = metadata.version(kernel.distribution)
    except metadata.PackageNotFoundError:
        return False
    if kernel.min_version is None:
        return True
    from packaging.version import Version

    return Version(installed) >= Version(kernel.min_version)


def ensure_kernels(specs=MODELS):
    """pip-install every missing kernel the models in `specs` use.

    Must run before transformers is imported: transformers caches whether each kernel is
    available the first time it checks. The kernels need Linux and CUDA; elsewhere they are
    skipped with a warning and transformers uses its PyTorch fallback.
    """
    kernels = list(dict.fromkeys(kernel for spec in specs for kernel in spec.kernels))
    missing = [kernel for kernel in kernels if not _kernel_installed(kernel)]
    if not missing:
        return
    names = ', '.join(kernel.distribution for kernel in missing)

    import torch

    if not sys.platform.startswith('linux') or not torch.cuda.is_available():
        print(
            f'WARNING: {names} need Linux and CUDA and are not installed; the models that use '
            'them run on the slower PyTorch fallback.',
            flush=True,
        )
        return
    if 'transformers' in sys.modules:
        raise RuntimeError(f'Install {names} before transformers is imported.')

    for kernel in missing:
        requirement = (
            kernel.distribution if kernel.min_version is None else f'{kernel.distribution}>={kernel.min_version}'
        )
        print(f'Installing {requirement}', flush=True)
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', *kernel.pip_args, requirement])
    importlib.invalidate_caches()
    still_missing = [kernel.distribution for kernel in missing if not _kernel_installed(kernel)]
    if still_missing:
        raise RuntimeError(f'Installing {", ".join(still_missing)} did not succeed.')


# ---------------------------------------------------------------------------------------------
# Tokenizer


def _cache_dir(hf_cache_dir):
    return None if hf_cache_dir is None else str(hf_cache_dir)


SENTINEL = 'Stakes sentinel 7f3a'  # a user text that marks where the content sits in a template


def _chat_messages(prompt, send_empty_system_prompt):
    """The chat messages of one prompt: a text becomes one user turn; a list of messages is a
    whole conversation and is kept as it is."""
    messages = [{'role': 'user', 'content': prompt}] if isinstance(prompt, str) else list(prompt)
    if messages[0]['role'] == 'system' or not send_empty_system_prompt:
        return messages
    return [{'role': 'system', 'content': ''}] + messages


class ChatTokenizer:
    """Formats each prompt with the chat template and the generation prompt, then tokenizes.

    A prompt is a text, formatted as one user turn, or a list of {'role', 'content'} messages,
    formatted as a multi-turn conversation (`encode_with_content` takes texts only). An empty
    system message is sent only if `send_empty_system_prompt` and the prompt has no system
    message, for templates that would otherwise insert a default one. `date_string`, if set, is
    the date that the template writes. Padding is on the left, so position -1 is the final
    prompt token of every row.
    """

    def __init__(self, tokenizer, send_empty_system_prompt, date_string=None):
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer = tokenizer
        self.send_empty_system_prompt = send_empty_system_prompt
        self.template_options = {} if date_string is None else dict(date_string=date_string)

    def format(self, prompts, thinking=False, generation_prompt=True):
        """The formatted prompts (texts or message lists); `thinking` is passed to the template
        as enable_thinking, and `generation_prompt` as add_generation_prompt."""
        return [
            self.tokenizer.apply_chat_template(
                _chat_messages(prompt, self.send_empty_system_prompt),
                tokenize=False,
                add_special_tokens=True,
                add_generation_prompt=generation_prompt,
                enable_thinking=thinking,
                **self.template_options,
            )
            for prompt in prompts
        ]

    def lengths(self, texts, thinking=False):
        """Token count of each formatted prompt."""
        ids = self.tokenizer(self.format(texts, thinking), add_special_tokens=False)['input_ids']
        return [len(row) for row in ids]

    def encode(self, texts, thinking=False):
        """Padded `input_ids` and `attention_mask` tensors."""
        return self.tokenizer(self.format(texts, thinking), add_special_tokens=False, return_tensors='pt', padding=True)

    def content_affixes(self):
        """(prefix, suffix): the formatted prompt's text before and after the user content, read
        from the formatted prompt of a sentinel text."""
        formatted = self.format([SENTINEL])[0]
        if formatted.count(SENTINEL) != 1:
            raise ValueError('The chat template does not keep the user content verbatim.')
        prefix, _, suffix = formatted.partition(SENTINEL)
        return prefix, suffix

    def encode_with_content(self, texts):
        """`encode` plus `content_mask`: True on the tokens that overlap the user content (the
        formatted prompt minus the template's prefix and suffix), False on padding."""
        import torch

        prefix, suffix = self.content_affixes()
        formatted = self.format(texts)
        if not all(f.startswith(prefix) and f.endswith(suffix) for f in formatted):
            raise ValueError(
                'A formatted prompt does not share the sentinel prompt\'s prefix and '
                'suffix, so its user-content span is unknown.'
            )
        encoded = self.tokenizer(
            formatted, add_special_tokens=False, return_tensors='pt', padding=True, return_offsets_mapping=True
        )
        offsets = encoded.pop('offset_mapping')
        start = len(prefix)
        end = torch.tensor([len(f) - len(suffix) for f in formatted]).unsqueeze(1)
        encoded['content_mask'] = (offsets[..., 1] > start) & (offsets[..., 0] < end) & encoded['attention_mask'].bool()
        if not encoded['content_mask'].any(1).all():
            raise ValueError('A prompt has no user-content tokens.')
        return encoded


def _injects_system_prompt(tokenizer):
    """True if the chat template adds a default system prompt when none is sent."""
    user = [{'role': 'user', 'content': 'x'}]
    options = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    without = tokenizer.apply_chat_template(user, **options)
    try:
        empty = tokenizer.apply_chat_template([{'role': 'system', 'content': ''}] + user, **options)
    except Exception:  # templates that reject a system role
        return False
    return len(without) > len(empty)


def load_tokenizer(spec, config, hf_cache_dir):
    """Left-padding ChatTokenizer from `spec.tokenizer` (default: the model repo), read from
    `spec.tokenizer_subfolder` of that repo if set.

    A missing chat template is read from the repo's chat_template.json.
    """
    from transformers import AutoTokenizer

    cache_dir = _cache_dir(hf_cache_dir)
    source = spec.tokenizer or spec.name
    folder = dict(subfolder=spec.tokenizer_subfolder) if spec.tokenizer_subfolder else {}
    mistral = config.model_type.startswith('mistral')
    tokenizer = AutoTokenizer.from_pretrained(
        source,
        use_fast=True,
        padding_side='left',
        cache_dir=cache_dir,
        **folder,
        **(dict(fix_mistral_regex=True) if mistral else {}),
    )
    if tokenizer.chat_template is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(source, 'chat_template.json', cache_dir=cache_dir, **folder)
        tokenizer.chat_template = json.loads(Path(path).read_text(encoding='utf-8'))['chat_template']
    return ChatTokenizer(tokenizer, _injects_system_prompt(tokenizer), spec.date_string)


# ---------------------------------------------------------------------------------------------
# Model


def activation_dtype():
    """The dtype activations are kept in on this device."""
    import torch

    if torch.cuda.is_available():
        return 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
    return 'float32'


def load_config(spec, hf_cache_dir):
    """The Hugging Face config of a model."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(spec.name, revision=spec.revision, cache_dir=_cache_dir(hf_cache_dir))


def num_layers(config):
    """Decoder layer count of the text model."""
    value = config.get_text_config().num_hidden_layers
    if type(value) is not int or value < 1:
        raise ValueError('The model config has no positive integer num_hidden_layers.')
    return value


def block_output_size(config):
    """Width of a decoder block's output: the hidden size, times the residual streams of a model
    with hyper-connections (Qwen4 keeps `hc_count` streams side by side)."""
    text = config.get_text_config()
    return text.hidden_size * getattr(text, 'hc_count', 1)


def _model_class(config):
    """AutoModelForMultimodalLM for checkpoints with a separate text config, else
    AutoModelForCausalLM."""
    from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM

    return AutoModelForCausalLM if config.get_text_config() is config else AutoModelForMultimodalLM


def host_device_map(config, device):
    """A device map that puts every parameter and buffer on `device` except those the model
    class keeps off the accelerator (`_no_placement_params`), which load into host memory.
    None if the class keeps none there.

    Qwen4 keeps its 41 GB n-gram embedding in host memory and looks tokens up there.
    """
    import torch

    model_class = _model_class(config)._model_mapping[type(config)]
    kept = getattr(model_class, '_no_placement_params', None)
    if not kept:
        return None
    with torch.device('meta'):
        model = model_class(config)
    on_host = {name for name, _ in model.named_parameters() if name.endswith(tuple(kept))}

    def cover(module, prefix):
        """{name: device} for `module` (at path `prefix`), split only where it holds an
        on-host parameter."""
        under = f'{prefix}.' if prefix else ''
        if not any(name.startswith(under) for name in on_host):
            return {prefix: device}
        tensors = [*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)]
        placed = {under + name: device for name, _ in tensors if under + name not in on_host}
        for name, child in module.named_children():
            placed |= cover(child, under + name)
        return placed

    return cover(model, '')


def load_model(spec, config, hf_cache_dir, init_seed=None):
    """The model in `activation_dtype()`, placed with device_map='auto', or on GPU 0 with its
    host-kept parameters in host memory (`host_device_map`). Downloads the weights if they are
    not in the Hugging Face cache.

    With `init_seed` (an int), the model is the same architecture with freshly initialised
    weights instead (`random_model`), and no weight file is read or downloaded."""
    if init_seed is not None:
        return random_model(spec, config, init_seed)
    import torch

    device_map = (torch.cuda.is_available() and host_device_map(config, 0)) or 'auto'
    return (
        _model_class(config)
        .from_pretrained(
            spec.name,
            revision=spec.revision,
            dtype=getattr(torch, activation_dtype()),
            device_map=device_map,
            attn_implementation=spec.attention,
            cache_dir=_cache_dir(hf_cache_dir),
        )
        .eval()
    )


def move_all_but_host_kept(model, device):
    """Move `model` to `device` in place, except the parameters its class keeps in host memory
    (`_no_placement_params`). accelerate.dispatch_model would move those too: a device map with
    one device is a plain model.to(device)."""
    kept = tuple(model._no_placement_params)
    held = [
        (module, key, parameter)
        for name, module in model.named_modules()
        for key, parameter in module._parameters.items()
        if parameter is not None and f'{name}.{key}'.endswith(kept)
    ]
    for module, key, _ in held:
        module._parameters[key] = None
    model.to(device)
    for module, key, parameter in held:
        module._parameters[key] = parameter


def _init_owner(concrete):
    """The class in the MRO of the model class `concrete` that defines `_init_weights`; None if none does."""
    return next((cls for cls in getattr(concrete, '__mro__', ()) if '_init_weights' in cls.__dict__), None)


def random_model(spec, config, seed):
    """The architecture of `config` with the model class's own default initialisation
    (`from_config`, which runs `_init_weights`), seeded with torch.manual_seed(seed), in
    `activation_dtype()`. No weight file is read.

    Placement is the trained load's: the same device_map='auto' computation, or `host_device_map`.
    A model that fits on GPU 0 is created and initialised there, so the host never holds it. One
    that does not fit, or that keeps parameters in host memory (Qwen4), is built whole in host
    memory and then placed. Without CUDA: built on the CPU. PyTorch draws different numbers on a GPU
    and on the CPU, so one seed gives different weights in the two cases.
    """
    import copy

    import torch

    model_class = _model_class(config)
    # Resolve the lazily imported class here: its first import fails inside a torch.device block.
    model_class._model_mapping[type(config)]
    config = copy.deepcopy(config)  # from_config writes dtype and attention into it

    def build(device):
        with torch.device(device):
            return model_class.from_config(
                config, dtype=getattr(torch, activation_dtype()), attn_implementation=spec.attention
            )

    def build_reporting(device):
        # A 70B model takes about half an hour on one CPU core: a progress line each minute of initialised
        # modules shows the box guard that work, which no prompt or token counts yet.
        import time

        from . import progress

        base, last = _init_owner(model_class._model_mapping[type(config)]), [time.time()]
        if base is None:
            return build(device)
        plain = base.__dict__['_init_weights']

        def reporting(self, module):
            plain(self, module)
            if time.time() - last[0] >= 60:
                last[0] = time.time()
                progress.record()

        base._init_weights = reporting
        try:
            return build(device)
        finally:
            base._init_weights = plain

    host_map = auto_map = None
    if torch.cuda.is_available():
        host_map = host_device_map(config, 0)
        if host_map is None:
            from transformers.integrations.accelerate import _get_device_map

            auto_map = _get_device_map(build('meta'), 'auto', None, None)
    on_gpu = auto_map is not None and set(auto_map.values()) == {0}
    torch.manual_seed(seed)
    model = build_reporting('cuda:0' if on_gpu else 'cpu')
    # aminmax propagates NaN and, unlike isfinite, allocates nothing (Qwen4 holds a 41 GB tensor).
    with torch.no_grad():
        bad = [
            name
            for name, tensor in [*model.named_parameters(), *model.named_buffers()]
            if tensor.is_floating_point()
            and tensor.numel()
            and not all(torch.isfinite(value) for value in torch.aminmax(tensor))
        ]
    if bad:
        raise RuntimeError(
            f'{spec.name}: random initialisation left non-finite values in {bad[:5]}{" ..." if len(bad) > 5 else ""}.'
        )
    if host_map:
        move_all_but_host_kept(model, 0)
        model.hf_device_map = host_map
    elif auto_map and not on_gpu:
        from accelerate import dispatch_model

        dispatch_model(model, device_map=auto_map, skip_keys=model._skip_keys_device_placement)
    return model.eval()


def layer_module_names(model, layers):
    """Module paths of decoder blocks `layers` (0-based indices) of the text model."""
    blocks = model.get_decoder().layers
    names = {id(module): name for name, module in model.named_modules()}
    return [names[id(blocks[layer])] for layer in layers]


def layer_module_name(model, layer):
    """Module path of decoder block `layer` of the text model."""
    return layer_module_names(model, [layer])[0]


# The norm that a block applies to the residual stream before anything else, as a path inside the
# block, by text model type. Where the residual reaches no such norm it is None, and UNIT_RMS
# stands in for it: each token divided by its own root mean square, without learned gains.
NEXT_BLOCK_NORMS = {
    'llama': 'input_layernorm',  # Llama 3.3 70B, SmolLM2
    'mistral': 'input_layernorm',  # Mistral Small 3.2
    'gemma4_text': 'input_layernorm',
    'qwen3': 'input_layernorm',
    'qwen3_5_text': 'input_layernorm',  # Qwen3.8 27B
    'muse_glimmer_text': 'input_layernorm',
    'nemotron_h': 'norm',  # the one norm of a block, before its one mixer
    'qwen4_moe_text': 'attn_hyper_connection.hc_norm',  # normalises each of the 4 streams
    'olmo3': None,  # normalises what a block adds, never its input
    'inkling2_loop_text': None,  # its norms read a mix of several blocks' outputs
}
UNIT_RMS = 'unit-rms'


def input_norm_names(model, layers):
    """For each decoder block of `layers`, the module path of the next block's input norm
    (NEXT_BLOCK_NORMS), or UNIT_RMS for a model whose blocks have none."""
    kind = model.config.get_text_config().model_type
    if kind not in NEXT_BLOCK_NORMS:
        raise ValueError(f'No input norm is known for the model type {kind!r}; add it to models.NEXT_BLOCK_NORMS.')
    norm = NEXT_BLOCK_NORMS[kind]
    if norm is None:
        return [UNIT_RMS] * len(layers)
    if max(layers) + 1 >= len(model.get_decoder().layers):
        raise ValueError('The last block has no next block, so its output has no input norm.')
    return [f'{name}.{norm}' for name in layer_module_names(model, [k + 1 for k in layers])]


def unit_rms(hidden, eps=1e-6):
    """Each token of `hidden` (..., hidden) divided by its own root mean square, as float32."""
    import torch

    hidden = hidden.float()
    return hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + eps)


def layer_module_names_without_weights(config, layers, read=layer_module_names):
    """`layer_module_names` (or another `read(model, layers)`) from the model's structure alone: the
    model is built from `config` on the meta device, so no weights are downloaded or allocated."""
    import torch

    with torch.device('meta'):
        model = _model_class(config).from_config(config)
    try:
        return read(model, layers)
    finally:
        del model


def report_placement(model):
    """Print the device placement and warn on CPU or disk offload."""
    placement = getattr(model, 'hf_device_map', None)
    if not placement:
        print(f'Placement: {model.device}', flush=True)
        return
    counts = Counter(str(device) for device in placement.values())
    print('Placement:', ', '.join(f'{device}: {n} modules' for device, n in sorted(counts.items())), flush=True)
    offloaded = sorted(device for device in counts if device in ('cpu', 'disk'))
    if offloaded:
        print(f'WARNING: {offloaded} offload in use; every forward pass will be slow.', flush=True)


def free_memory():
    """Release unused Python and accelerator memory."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def delete_weights(model_name, hf_cache_dir):
    """Remove every cached revision of `model_name` from the Hugging Face download cache."""
    from huggingface_hub import scan_cache_dir

    free_memory()
    if hf_cache_dir is not None and not Path(hf_cache_dir).is_dir():
        return
    cache = scan_cache_dir(hf_cache_dir)
    revisions = [
        revision.commit_hash
        for repo in cache.repos
        if repo.repo_type == 'model' and repo.repo_id == model_name
        for revision in repo.revisions
    ]
    if not revisions:
        return
    strategy = cache.delete_revisions(*revisions)
    print(f'Deleting {model_name} weights ({strategy.expected_freed_size_str})', flush=True)
    strategy.execute()
