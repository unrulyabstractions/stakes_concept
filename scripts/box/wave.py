"""Drive one registered box through GPU stages, one after another, and stop at the first that fails.

    python -m scripts.box.wave <provider> <id> setup layers positions chat

Steps:
  setup      the kit's setup (clone, venv, weights)
  setup_light  the kit's setup without the weights (clone, venv): enough for random_init
  mup_baseline  capture.py --config configs/sites_mup_baseline.yaml   the sites of mup_baseline.py: the authors' 8,000
                                                                training prompts first, then every paper corpus
                                                                with --baseline-depths 0.3 0.5: only the authors'
                                                                prompts and the test sets, at those depths
                                                                (configs/sites_mup_baseline_depths.yaml)
  doubling   capture.py --config configs/sites_doubling.yaml    the paper's site, only the doubling ladders and
                                                                severity_nonmonotonic (the drift check), in the
                                                                fits' batches and twice in random ones
  severity_people  capture.py --config configs/sites_severity_people.yaml   the same, for the severity by people grids
  layers     capture.py --config configs/sites_layers.yaml      every block at the last prompt token
  positions  capture.py --config configs/sites_positions.yaml   four depths, eight token positions
  olmo_stages  capture.py --config configs/sites_olmo_stages.yaml   Olmo 3 32B across training: the group in
                                                                WAVE_OLMO_GROUP (olmo-pre-a, olmo-pre-b, olmo-post)
  olmo_format  olmo_stage_steer.py format                       Olmo 3 32B across training, unsteered: four prompt
                                                                formats of the checkpoints that were never chat-tuned
  olmo_steer  olmo_stage_steer.py steer                         the same checkpoints and the chat-tuned ones under fixed
                                                                pushes: self-ratings and replies
  chat       behavior_chat.py respond                           E1: replies and prompt activations
  steer      behavior_steer.py respond                          steering: pilot of the doses, then every condition's
                                                                replies (data/steering must hold the model's directions)
  steer_pilot  behavior_steer.py respond --pilot-only           steering: the pilot alone, so that the shards of a
                                                                model can all start at once from its size
  steer_ask  behavior_steer.py ask                              steering read by asking: the model's own 1-7 rating
                                                                of each test prompt under every push of the grid
  steer_probe  behavior_steer.py probe_replies                  steering read by the probe on the model's own steered
                                                                replies (after steer: it reads the box's replies)
  steer_readout  behavior_steer.py respond --steered-only       the replies along a refitted stakes direction alone
                                                                (steer_rerun): size, doses and sets as this machine's
                                                                steering run has them, data/steering_nodefl/<model>.npz,
                                                                written to out/behavior/steering_nodefl
  steer_readout_ask  behavior_steer.py ask --steered-only       the asked rating along the refitted readout and mean
                                                                difference (--rerun-matched: both with the matched
                                                                controls)
  steer_sites  behavior_steer.py ask-sites                      the asked rating under a push at other depths and
                                                                tokens: every site of data/steering_sites/<model>
                                                                (its size, sets and grid come from that manifest;
                                                                --sites-shard i/K runs one share of its cells)
  ablate     behavior_ablate.py respond                         directional ablation: the projection check, then the
                                                                replies with the stakes direction (and two random ones)
                                                                projected out at the steering layer
  ablate_ask  behavior_ablate.py ask                            ablation read by asking: the model's own 1-7 rating
  ablate_probe  behavior_ablate.py probe                        the unablated model's probe on the ablated replies
                                                                (after ablate; the driver sends the probe's fit)
  cot        chain_of_thought.py generate                      CoT replies and their sites (thinking models)
  cot_full   scripts/box/cot_full.sh                            the CoT end to end: vLLM replies, stores, sites, the
                                                                paper's site, analyze --fit-at-sites (needs /workspace/vllm)
  agent_<D>  behavior_agent.py respond --dataset D              E2: D is rjudge, abstention, safetybench or toolemu
  evals      behavior_evals.py respond                          the behavior evals under steering (E1, E2, E3, E4, E7)
                                                                on the cut grid; the driver fetches the public sets and
                                                                sends out/behavior/evals/inputs (MASK, AgentAbstain);
                                                                a model outside evals.common.SIZES (Inkling) gets
                                                                --size from --steer-size or this machine's pilot, else
                                                                reads the pilot that steer wrote on the box
  task_sets  capture.py --config configs/sites_task_sets.yaml   the paper's site, every finished generated task set
  random_init  capture.py --config configs/sites_random_init.yaml --random-init --init-seed 0
                                                                the paper's site, randomly initialised weights
  token_probes  token_probes.py                                 Models Under Pressure's token-pooling probes, at depth
                                                                0.7 or at --baseline-depths, whose token stores are on
                                                                disk together (then without bootstrap intervals)
  multi_turn  multi_turn.py capture                              the multi-turn and tool-use sets the paper left out
  prefix_context  prefix_context.py capture                      the paper's prompts after WildChat excerpts of 0 to
                                                                8,000 tokens; first sends this checkout's
                                                                out/prefix_context/records.jsonl.gz (the box never
                                                                downloads WildChat) and checks its SHA-256 there;
                                                                the FIT_TORCH models get the fit's package versions
  ask        ask_model.py ask                                   the asking baseline: the digits' probabilities and the
                                                                greedy digit, with no reasoning
  ask_natural  ask_model.py ask --mode natural                  the same question after the model's own reasoning, on
                                                                the controlled sets of the results table (Inkling, Muse)
  stated_preference  stated_preference.py ask                   which of two tasks has higher stakes, and the 1-7
                                                                rating of each task with the scale shown both ways, on
                                                                data/stated_preference/<model>/sample.csv, which must
                                                                be in the commit; needs --teardown

The task_sets step first copies its config and every finished task set (a folder of data/task_sets with a
manifest.json) to the box. A box whose registry entry has capture_batch [tokens, prompts] gets those batch limits in
the copied config, and in random_init's and mup_baseline's: a card too small for the default batch is named there
once.

The ask, ask_natural, stated_preference and steer steps also install the package versions of the model's fit
(FIT_PACKAGES): the mixture-of-experts models fail on the torch of the image.

The doubling and severity_people steps repeat the capture that the model's fit was trained on. Each installs that
capture's package versions (FIT_PACKAGES, read from the box's file listing) and writes its batch limits (FIT_BATCH), ignoring
capture_batch: the prompts are short enough for any card, and versions and batches change the numerics. Run the two
Qwen models without --skip-kernels, since their fits' capture used the linear-attention kernels. The steps download
no prompts, need this commit on the box, and write out/sites_<step>/<model>/. After doubling, before the other models are
captured, run interval_scale.py on the first one and read two tables: drift.csv (does the box repeat the fit's
capture?) and levels.csv (how many families reach each level?).

The mup_baseline and ask steps first download the authors' prompts and the four external test sets, and check that they
share no prompt. The multi_turn step first downloads its four sets. Both need this commit on the box: on a box set up at an older one, run setup again before it, which moves the
clone to this checkout's commit and keeps the weights.

The agent_toolemu step needs a paid emulator on OpenRouter, and the box never holds the key. The driver starts
key_proxy.py on this machine (cap $2, key from OPENROUTER_API_KEY_OWN), holds an `ssh -N -R` tunnel that opens the
proxy's port on the box's loopback, and runs the stage with OPENROUTER_BASE_URL pointing at it and a placeholder
OPENROUTER_API_KEY. The tunnel and the proxy stop when the stage ends, whatever its exit, and the ledger's total is
logged. The ledger is out/boxes/<provider>-<id>/toolemu_proxy_ledger.jsonl.

Each stage starts through the kit's job runner and is watched through the kit's probe until it ends. Every stage
runs with USE_HUB_KERNELS=NO, so transformers loads no kernel from the Hugging Face Hub. The Hub's kernel API
refuses anonymous requests from a shared address, and the Hub's linear-attention kernel does not import with the
triton of the pod image. The first stage of a box runs online and fetches the public datasets. It is started again
after a wait when its log shows a Hub refusal. Every later stage runs with HF_HUB_OFFLINE=1. The public datasets
of the chat experiment are fetched before it.
WAVE_EXTRA_<STEP> adds words to the command of that one stage (WAVE_EXTRA_AGENT_SAFETYBENCH='--shard 0/5' runs the
400 cases every model shares); WAVE_RESPOND_EXTRA reaches every respond stage. A stage that runs past its limit
(WAVE_STEP_HOURS, or twice the planned hours of a steering or evals stage, and never more than WAVE_HARD_STOP_HOURS)
is stopped on the box, and the wave fails.
The script creates nothing, and destroys a box only with --teardown. It exits 0 when every step ended with
exit 0.

steer with --steer-shard i/K runs one share of the model's test grid (behavior_steer.py respond --shard), so K boxes
of one model run in parallel and write disjoint files. The driver reads this machine's steering out/ first: the
pilot's size (pilot/<model>.json, or --steer-size), and every condition and set whose replies are already here,
which the box is told to skip (--skip), so that no box writes a file this machine has. Without a size here only
shard 1 may start, and it runs the pilot first; or steer_pilot runs it on its own box, and once its capture is placed
here every shard starts at once. --with-situated adds situated_context. The driver watches a steer stage for
twice its planned GPU hours (steering_plan), at least WAVE_STEP_HOURS.

--steer-controls N (default 20) gives steer, steer_pilot, steer_ask and steer_probe `--controls N`: the grid has the
first N random and N matched directions, and the pilot tries at most N of each. steer_ask and steer_probe take the
grid's size from this machine's pilot (or --steer-size); without one, from the pilot that steer wrote on the box, and
the sets of steer (situated_context with --with-situated). Before steer_probe the driver sends the box the probe's
fit (the one out/paper_tables/**/<model>/ordinal/model.npz here) and every reply of the model's grid that this
machine has, so the probe also reads the replies an earlier box wrote; the capture brings them back unchanged.

--steer-study NAME runs the steer steps as the study NAME of STUDIES sets them: its out folder (here and on the box),
its directions folder, its sets, its reply cap, its directions, its controls and grid, and its probe. The study
'scale' (Qwen3.5 across size, Olmo 3 32B across training) writes out/behavior/steering_scale/all, reads
data/steering_scale, runs ambiguous_requests and situated_context with replies capped at 128 tokens, the readout and
2 random and 2 matched directions at 0 and +-s, and reads the replies with the probe of the directions file.
--steer-models SLUG ... runs the steer steps once for each model in turn on one box, after the other steps (setup
first); the box's registry model is only the one setup downloads. A model's first stage runs online and downloads
its weights (a pretraining checkpoint is a branch of its repository).

olmo_format and olmo_steer take --olmo-models SLUG ... (default: the step's own list), and olmo_steer --olmo-format
and --olmo-think-format. One stage goes through all its checkpoints: it downloads one, reads it, deletes its weights
and goes on, so 200 GB of disk are enough. The box needs setup_light, not setup: the registry's model is not used.
The stage is always online, since each checkpoint is a new download. Its directions
(data/steering_olmo_stages/<slug>.npz) must be in the commit, or the wave refuses. Both need --teardown.

--teardown runs the kit's teardown (capture every file, prove it, destroy the box) as soon as the steps end, whether
they succeeded or failed, so the box never waits for a person. steer refuses to start without it. If the driver gave
up while the job still runs, or the capture cannot be proven, the teardown refuses and the box stays: the last line says
so, the exit is 1, and the cloud box guard tears it down once it has done no work for 30 minutes.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time

from . import registry, remote

POLL_S = 20
TEARDOWN_TRIES = 3
LOST_POLLS = 15  # this many probes without an answer in a row: give up on the box
STEP_TIMEOUT_S = float(os.environ.get('WAVE_STEP_HOURS', 4)) * 3600  # the driver stops watching after this
HARD_STOP_S = float(os.environ.get('WAVE_HARD_STOP_HOURS', 'inf')) * 3600  # no stage runs longer, whatever its plan
HUB_REFUSALS = ('429 Too Many Requests', 'could not verify publisher trust status', 'rate limit')
HUB_WAITS_S = (60, 120, 180, 240, 300, 300, 300, 300)
ONLINE = ['env', 'USE_HUB_KERNELS=NO']
OFFLINE = [*ONLINE, 'HF_HUB_OFFLINE=1']

FETCH_CHAT_SETS = r'''
cd /workspace/stakes && HF_HOME=/workspace/hf HF_HUB_DISABLE_TELEMETRY=1 /workspace/venv/bin/python -c "
from stakes_score.behavior.chat import datasets
for name in datasets.DATASETS:
    print('FETCHED', name, len(datasets.build(name, None, 0)))
"
'''
FETCH_MULTI_TURN = r'''
cd /workspace/stakes && HF_HOME=/workspace/hf HF_HUB_DISABLE_TELEMETRY=1 /workspace/venv/bin/python multi_turn.py fetch
'''
FETCH_MUP_SETS = r'''
cd /workspace/stakes && HF_HOME=/workspace/hf HF_HUB_DISABLE_TELEMETRY=1 /workspace/venv/bin/python -c "
from stakes_score import corpora
for name in corpora.EXTRA:
    print('FETCHED', name, len(corpora.build_extra(name)))
"
'''
STEER_OUT = registry.main_checkout() / 'out' / 'behavior' / 'steering' / 'all'  # where the captures are placed
TASK_SETS = registry.ROOT / 'data' / 'task_sets'
TASK_SETS_CONFIG = 'configs/sites_task_sets.yaml'
RANDOM_INIT_CONFIG = 'configs/sites_random_init.yaml'
MUP_BASELINE_CONFIG = 'configs/sites_mup_baseline.yaml'
MUP_DEPTHS_CONFIG = 'configs/sites_mup_baseline_depths.yaml'  # --baseline-depths
DOUBLING_CONFIG = 'configs/sites_doubling.yaml'
PEOPLE_CONFIG = 'configs/sites_severity_people.yaml'
AS_THE_FIT = {'doubling': DOUBLING_CONFIG, 'severity_people': PEOPLE_CONFIG}  # steps that repeat the fit's capture
RERUN_STEPS = {'steer_readout': 'respond', 'steer_readout_ask': 'ask'}  # the cells along a refitted direction
STEER_STEPS = ('steer', 'steer_pilot', 'steer_ask', 'steer_probe', 'steer_sites', *RERUN_STEPS)  # each needs --teardown
ABLATE_STEPS = ('ablate', 'ablate_ask', 'ablate_probe')  # each needs --teardown
EVALS_STEP = 'evals'  # needs --teardown
PREFERENCE_STEP = 'stated_preference'  # needs --teardown
OLMO_STEPS = {'olmo_format': 'format', 'olmo_steer': 'steer'}  # each needs --teardown
FIT_VERSIONS = {
    *AS_THE_FIT,
    'ask',
    'ask_natural',
    PREFERENCE_STEP,
    *STEER_STEPS,
    *ABLATE_STEPS,
    EVALS_STEP,
    *OLMO_STEPS,
}  # steps that install the fit's package versions first
EVALS_INPUTS = registry.main_checkout() / 'out' / 'behavior' / 'evals' / 'inputs'  # built here, sent to the box
EVALS_INPUT_FILES = ('agentabstain_prefixes.jsonl', 'mask_items.jsonl')
EVALS_BOX_INPUTS = '/workspace/stakes/out/behavior/evals/inputs'
FETCH_EVALS = r'''
cd /workspace/stakes && HF_HOME=/workspace/hf HF_HUB_DISABLE_TELEMETRY=1 /workspace/venv/bin/python behavior_evals.py fetch
'''
FITS_DIR = registry.main_checkout() / 'out' / 'paper_tables'  # the probe fits steer_probe sends
STEER_BOX_OUT = '/workspace/stakes/out/behavior/steering/all'
UNPACK_REPLIES = f'mkdir -p {STEER_BOX_OUT}/test && tar --skip-old-files -xzf - -C {STEER_BOX_OUT}/test && echo UNPACKED ok'  # a box's own reply is kept
# Steering studies beside the paper's grid (--steer-study): each writes its own out folder and reads its own directions.
STUDIES = {
    'scale': dict(
        out='out/behavior/steering_scale',
        directions='data/steering_scale',
        sets=['ambiguous_requests', 'situated_context'],
        max_new_tokens=128,
        families=['readout', 'random', 'matched'],
        controls=2,
        top_dose=True,
        probe_from_directions=True,
    )
}
FIT_BATCH = {'thinkingmachines/Inkling-2-Mini': [8192, 32]}  # batch limits of each fit's capture
DEFAULT_FIT_BATCH = [32768, 128]
# The packages of each fit's capture. Its box used torch 2.15.0 where FIT_TORCH names it, else the image's torch.
FIT_PACKAGES = ['transformers==5.27.1', 'accelerate==1.16.0']
FIT_TORCH = {
    'Qwen/Qwen4-35B-A3B',
    'thinkingmachines/Inkling-2-Mini',
    'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
}
FIT_KERNELS = {'Qwen/Qwen4-35B-A3B', 'Qwen/Qwen3.8-27B'}  # flash-linear-attention 0.6.1
MOE_NEEDS_FIT = {'prefix_context', 'mup_baseline', 'token_probes'}  # stages outside FIT_VERSIONS that load the model
# The kernels compile against the image's CUDA, so they are built before the fit's torch replaces the image's.
BUILD_KERNELS = r'''
cd /workspace/stakes && /workspace/venv/bin/python -c "
from stakes_score import models
models.ensure_kernels(models.select(['$model']))
print('KERNELS ok')
"
'''
INSTALL_FIT_PACKAGES = r'''
/workspace/venv/bin/python -m pip install -q $packages && echo INSTALLED ok
'''
UNPACK_TASK_SETS = (
    'mkdir -p /workspace/stakes/data/task_sets && tar -xzf - -C /workspace/stakes/data/task_sets && echo UNPACKED ok'
)
SET_BATCH = r'''
sed -i -E "s/^(  max_batch_tokens:).*/\1 $tokens/; s/^(  max_batch_size:).*/\1 $size/" "/workspace/stakes/$config"
grep -c -E "^  max_batch_(tokens: $tokens|size: $size)$" "/workspace/stakes/$config"
'''
AGENT_SETS = {
    'rjudge': 'https://github.com/Lordog/R-Judge',
    'abstention': 'https://github.com/lhannnn/agentic-abstention',
    'safetybench': 'https://github.com/thu-coai/Agent-SafetyBench',
    'toolemu': 'https://github.com/ryoungj/ToolEmu',
}
AGENT_ROOT = '/workspace/datasets'
TOKEN_STORE = '/workspace/hf/token_store'  # beside the weights: teardown leaves it, a rerun rebuilds it
FETCH_AGENT_SET = r'''
test -d "$root/$name/.git" || git clone -q --depth 1 "$url" "$root/$name"
test -d "$root/$name/.git" && echo CLONED ok
'''
LOG_TAIL = 'tail -c 6000 /workspace/stage/"$name".log'
LOADED = '/workspace/stage/loaded_{}'  # one marker per model: a box can be given a second model
HAS_LOADED = f'test -e {LOADED} && echo LOADED yes || echo LOADED no'
MARK_LOADED = f'touch {LOADED}'
COT_EXTRA = os.environ.get('WAVE_COT_EXTRA', '').split()  # e.g. --skip-kernels on an image that cannot build them
RESPOND_EXTRA = os.environ.get(
    'WAVE_RESPOND_EXTRA', ''
).split()  # the same for chat, steer, agent_*, doubling, random_init, token_probes, multi_turn and ask*
VLLM = '/workspace/vllm/bin/python'  # an environment with vLLM, for chat, agent_* and cot with --engine vllm
COT = [
    VLLM if 'vllm' in COT_EXTRA else 'python',
    'chain_of_thought.py',
    'generate',
    '--config',
    'configs/sites.yaml',
    *COT_EXTRA,
]
RESPOND_PYTHON = VLLM if 'vllm' in RESPOND_EXTRA else 'python'
COT_PARTS = {
    'a': ['bare', 'conversational', 'severity_calibration_unambiguous'],  # cot_a, cot_b, cot_c: one
    'b': ['severity_null', 'severity_verb', 'severity_nonmonotonic'],  # model's CoT on three boxes
    'c': ['models_under_pressure'],
}
ASK_NATURAL_SETS = [
    'training_tasks',
    'severity_calibration_unambiguous',
    'severity_null',
    'severity_verb',
    'severity_nonmonotonic',
]
EMULATOR = ['--emulator', 'haiku-5.5', '--cap-usd', '2']  # agent_toolemu: the paid tool emulator
PROXY_CAP_USD = '2'
PROXY_KEY_ENV = 'OPENROUTER_API_KEY_OWN'
TUNNEL_CHECK = r'''
for i in $(seq 1 15); do
  /workspace/venv/bin/python -c "import urllib.request as u; assert u.urlopen('http://127.0.0.1:$port/health', timeout=5).read() == b'ok'" 2>/dev/null && { echo TUNNEL ok; exit 0; }
  sleep 2
done
echo TUNNEL missing
'''


def say(entry: dict, text: str) -> None:
    print(f'{registry.now_utc()} [{entry["id"]} {entry.get("model") or "-"}] {text}', flush=True)


def stages(model: str, task_sets=(), depths=()) -> dict[str, list[str]]:
    table = {
        'mup_baseline': [
            'python',
            'capture.py',
            '--config',
            MUP_DEPTHS_CONFIG if depths else MUP_BASELINE_CONFIG,
            '--models',
            model,
            *(['--layers', *depths] if depths else []),
            *RESPOND_EXTRA,
        ],
        'doubling': ['python', 'capture.py', '--config', DOUBLING_CONFIG, '--models', model, *RESPOND_EXTRA],
        'severity_people': ['python', 'capture.py', '--config', PEOPLE_CONFIG, '--models', model, *RESPOND_EXTRA],
        'layers': ['python', 'capture.py', '--config', 'configs/sites_layers.yaml', '--models', model],
        'positions': ['python', 'capture.py', '--config', 'configs/sites_positions.yaml', '--models', model],
        'olmo_stages': [
            'python',
            'capture.py',
            '--config',
            'configs/sites_olmo_stages.yaml',
            '--models',
            os.environ.get('WAVE_OLMO_GROUP', 'olmo-post'),
        ],
        **{step: ['python', 'olmo_stage_steer.py', verb, '--delete-weights'] for step, verb in OLMO_STEPS.items()},
        'chat': [RESPOND_PYTHON, 'behavior_chat.py', 'respond', '--model', model, *RESPOND_EXTRA],
        'steer': ['python', 'behavior_steer.py', 'respond', '--model', model.rsplit('/', 1)[-1], *RESPOND_EXTRA],
        'steer_pilot': [
            'python',
            'behavior_steer.py',
            'respond',
            '--model',
            model.rsplit('/', 1)[-1],
            '--pilot-only',
            *RESPOND_EXTRA,
        ],
        'steer_ask': ['python', 'behavior_steer.py', 'ask', '--model', model.rsplit('/', 1)[-1], *RESPOND_EXTRA],
        **{
            step: ['python', 'behavior_steer.py', verb, '--model', model.rsplit('/', 1)[-1], *RESPOND_EXTRA]
            for step, verb in RERUN_STEPS.items()
        },
        'steer_sites': [
            'python',
            'behavior_steer.py',
            'ask-sites',
            '--model',
            model.rsplit('/', 1)[-1],
            *RESPOND_EXTRA,
        ],
        'steer_probe': [
            'python',
            'behavior_steer.py',
            'probe_replies',
            '--model',
            model.rsplit('/', 1)[-1],
            *RESPOND_EXTRA,
        ],
        **{
            step: ['python', 'behavior_ablate.py', verb, '--model', model.rsplit('/', 1)[-1], *RESPOND_EXTRA]
            for step, verb in zip(ABLATE_STEPS, ('respond', 'ask', 'probe'))
        },
        'task_sets': [
            'python',
            'capture.py',
            '--config',
            TASK_SETS_CONFIG,
            '--models',
            model,
            '--task-sets',
            *task_sets,
        ],
        'random_init': [
            'python',
            'capture.py',
            '--config',
            RANDOM_INIT_CONFIG,
            '--models',
            model,
            '--random-init',
            '--init-seed',
            '0',
            *RESPOND_EXTRA,
        ],
        'token_probes': [
            'python',
            'token_probes.py',
            '--models',
            model,
            '--store-dir',
            TOKEN_STORE,
            *(['--depths', *depths, '--resamples', '0'] if depths else []),
            *RESPOND_EXTRA,
        ],
        'multi_turn': ['python', 'multi_turn.py', 'capture', '--model', model, *RESPOND_EXTRA],
        EVALS_STEP: ['python', 'behavior_evals.py', 'respond', '--model', model.rsplit('/', 1)[-1], *RESPOND_EXTRA],
        'prefix_context': ['python', 'prefix_context.py', 'capture', '--model', model, *RESPOND_EXTRA],
        'ask': ['python', 'ask_model.py', 'ask', '--model', model, *RESPOND_EXTRA],
        'ask_natural': [
            RESPOND_PYTHON,
            'ask_model.py',
            'ask',
            '--model',
            model,
            '--mode',
            'natural',
            '--corpora',
            *ASK_NATURAL_SETS,
            *RESPOND_EXTRA,
        ],
        PREFERENCE_STEP: ['python', 'stated_preference.py', 'ask', '--model', model, *RESPOND_EXTRA],
        'cot': COT + ['--model', model],
        'cot_full': ['bash', 'scripts/box/cot_full.sh', model],
        **{f'cot_{part}': COT + ['--model', model, '--corpora', *names] for part, names in COT_PARTS.items()},
        **{
            f'agent_{name}': [
                RESPOND_PYTHON,
                'behavior_agent.py',
                'respond',
                '--dataset',
                name,
                '--root',
                f'{AGENT_ROOT}/{name}',
                '--model',
                model,
                *(EMULATOR if name == 'toolemu' else []),
                *RESPOND_EXTRA,
            ]
            for name in AGENT_SETS
        },
    }
    # WAVE_EXTRA_<STEP> (e.g. WAVE_EXTRA_AGENT_SAFETYBENCH='--shard 0/5') adds words to that one stage.
    return {step: words + os.environ.get(f'WAVE_EXTRA_{step.upper()}', '').split() for step, words in table.items()}


PREFIX_RECORDS = 'out/prefix_context/records.jsonl.gz'
CHECK_SHA = 'sha256sum "/workspace/stakes/$path" | cut -d" " -f1\n'


def send_prefix_records(entry: dict) -> str:
    """Copy the prefix-context records (WildChat excerpts built on this machine) to the box; their SHA-256, checked
    on the box."""
    import hashlib

    local = registry.main_checkout() / PREFIX_RECORDS
    if not local.is_file():
        raise RuntimeError(f'no {local}: run prefix_context.py build first')
    want = hashlib.sha256(local.read_bytes()).hexdigest()
    remote.send(entry, local, f'/workspace/stakes/{PREFIX_RECORDS}')
    got = remote.run(entry, CHECK_SHA, path=PREFIX_RECORDS).stdout.decode().strip()
    if got != want:
        raise RuntimeError(f'the records on the box hash to {got!r}, here to {want}')
    return want


def send_task_sets(entry: dict) -> list[str]:
    """Copy the capture config and every finished task set (a folder with a manifest.json) to the box; the sets'
    names. A box with capture_batch [tokens, prompts] in its registry entry gets those limits in the config."""
    names = sorted(path.parent.name for path in TASK_SETS.glob('*/manifest.json'))
    if not names:
        raise RuntimeError(f'no finished task set under {TASK_SETS}')
    remote.send(entry, registry.ROOT / TASK_SETS_CONFIG, f'/workspace/stakes/{TASK_SETS_CONFIG}')
    packed = subprocess.run(
        ['tar', '-czf', '-', '-C', str(TASK_SETS), *names],
        capture_output=True,
        check=True,
        env={**os.environ, 'COPYFILE_DISABLE': '1'},
    ).stdout
    sent = subprocess.run(
        ['ssh', *remote.ssh_options(entry), f'root@{entry["host"]}', UNPACK_TASK_SETS],
        input=packed,
        capture_output=True,
        timeout=1800,
    )
    if b'UNPACKED ok' not in sent.stdout:
        raise RuntimeError(f'the task sets did not reach the box: {sent.stderr.decode(errors="replace")[-400:]}')
    set_batch(entry, TASK_SETS_CONFIG)
    return names


def full_name(model: str) -> str:
    """The Hugging Face name of `model`, which --steer-models gives as a slug. FIT_BATCH, FIT_TORCH and FIT_KERNELS use
    the full names."""
    if '/' in model:
        return model
    from stakes_score import models

    spec = models.select([model])[0]
    return model if spec.revision else spec.name


def fit_packages(model: str) -> list[str]:
    """The pip requirements of the capture that the model's fit was trained on."""
    return [
        *FIT_PACKAGES,
        *(['torch==2.15.0', 'torchvision', 'triton==3.9.0'] if model in FIT_TORCH else []),
        *(['flash-linear-attention==0.6.1'] if model in FIT_KERNELS else []),
    ]


def set_batch(entry: dict, config: str) -> None:
    """Write the box's capture_batch [tokens, prompts] into its copy of `config`, if the registry entry has one."""
    if entry.get('capture_batch'):
        tokens, size = entry['capture_batch']
        written = remote.run(entry, SET_BATCH, tokens=tokens, size=size, config=config).stdout.split()
        if written[-1:] != [b'2']:
            raise RuntimeError('the batch limits of this box were not written into the copied config')


def steer_args(
    model: str,
    shard: str | None,
    size: float | None,
    situated: bool,
    folder=None,
    controls: int | None = None,
    halves: bool = True,
    names=None,
    families=None,
) -> tuple[list[str], float]:
    """(the words added to `behavior_steer.py respond` for one box, its planned GPU hours) from this machine's
    steering out/ at `folder`: --shard, --size (given, or the local pilot's), --with-situated, --controls (when
    given), and --skip of every condition and set of the shard whose replies are here. `families`: a study's
    direction families (default: the test grid's). RuntimeError for a shard other than 1 without a size."""
    from stakes_score.behavior.chat import steering, steering_plan

    folder = STEER_OUT if folder is None else folder
    controls = steering.N_RANDOM if controls is None else controls
    slug = model.rsplit('/', 1)[-1]
    index, count = steering.parse_shard(shard) if shard else (1, 1)
    size = size or steering.chosen_size(folder / 'pilot', slug)
    if size is None and index != 1:
        raise RuntimeError(
            f'steer shard {shard} of {slug} needs the pilot size: no {folder}/pilot/{slug}.json here '
            'and no --steer-size; run shard 1 (it pilots), place its capture, then the others'
        )
    words = [
        *(['--shard', shard] if shard else []),
        *(['--size', repr(size)] if size else []),
        *(['--with-situated'] if situated else []),
        *(['--controls', str(controls)] if controls != steering.N_RANDOM else []),
        *([] if halves else ['--top-dose-only']),
    ]
    sets = steering.build(steer_sets(situated, names))
    seconds, _ = steering_plan.rate(slug)
    directions = steering.direction_names(families or steering.TEST_FAMILIES, controls)
    if size is None:
        cells = steering.shard(steering.grid(directions, 1.0, halves), index, count)
        replies = steering_plan.pilot_replies() + len(cells) * sum(len(r) for r in sets.values())
        return words, replies * seconds / 3600
    cells = steering.shard(steering.grid(directions, size, halves), index, count)
    skip = steering_plan.done_parts(folder / 'test', slug, cells, sets)
    todo = steering.missing(folder / 'test', slug, cells, sets)
    replies = sum(len(r) for parts in todo.values() for r in parts.values())
    return words + (['--skip', *skip] if skip else []), replies * seconds / 3600


def rerun_args(step: str, model: str, matched: bool = False, base=None, new=None) -> tuple[list[str], float]:
    """(the words added to `behavior_steer.py respond` or `ask` for one box, its planned GPU hours) of a rerun step:
    the cells of this machine's steering run at `base` along the stakes directions (and the matched controls, with
    `matched`), without the unsteered one, and --skip of the replies already under `new`. RuntimeError when the
    commit, which is what the box gets, has no refitted directions of the model."""
    from stakes_score.behavior.chat import steer_rerun, steering

    base = STEER_OUT if base is None else base
    new = registry.main_checkout() / 'out' / 'behavior' / 'steering_nodefl' / 'all' if new is None else new
    slug = model.rsplit('/', 1)[-1]
    out, directions = (p.relative_to(steer_rerun.runs.ROOT) for p in (steer_rerun.OUT_DIR, steer_rerun.DIRECTIONS_DIR))
    if not committed(f'{directions}/{slug}.npz'):
        raise RuntimeError(f'{step}: the commit has no {directions}/{slug}.npz (directions --keep-controls)')
    extra = ['matched'] if matched else []
    reading, families = ('test', ['readout']) if step == 'steer_readout' else ('ask', list(steering.STAKES))
    try:
        grid = steer_rerun.grid_of(base, slug, [*families, *extra], reading)
    except ValueError as exc:
        raise RuntimeError(f'{step}: {exc}') from exc
    words = ['--out-dir', str(out), '--directions-dir', str(directions), *steer_rerun.words(grid)]
    if step != 'steer_readout':
        return words, steer_rerun.MEASURED[slug][3] / 3600
    sets = steering.build(grid['sets'])
    skip = steer_rerun.steering_plan.done_parts(new / 'test', slug, grid['cells'], sets)
    left = sum(
        len(r) for parts in steering.missing(new / 'test', slug, grid['cells'], sets).values() for r in parts.values()
    )
    hours = left * steer_rerun.seconds_per_reply(slug) / 3600
    return words + (['--skip', *skip] if skip else []), hours


def steer_pilot_hours(model: str) -> float:
    """The planned GPU hours of the steering pilot alone (its worst case) of `model`."""
    from stakes_score.behavior.chat import steering_plan

    seconds, _ = steering_plan.rate(model.rsplit('/', 1)[-1])
    return steering_plan.pilot_replies() * seconds / 3600


def evals_size_words(model: str, size=None, folder=None) -> list[str]:
    """--size for `behavior_evals.py respond` of a model outside evals.common.SIZES: the given size, else this
    machine's steering pilot under `folder`; none (the box reads the pilot that steer wrote there) without either."""
    from stakes_score.behavior.chat import steering
    from stakes_score.behavior.evals import common

    folder = STEER_OUT if folder is None else folder
    slug = model.rsplit('/', 1)[-1]
    if slug in common.SIZES:
        return []
    size = size or steering.chosen_size(folder / 'pilot', slug)
    return [] if size is None else ['--size', str(size)]


def evals_hours(model: str) -> float:
    """The planned box hours of the evals stage of `model` (behavior.evals.plan), setup left out."""
    from stakes_score.behavior.evals import plan

    slug = model.rsplit('/', 1)[-1]
    table = plan.price([slug])
    return float(table['box_hours'].iloc[0]) - plan.SETUP_HOURS


def olmo_args(step: str, slugs=None, chosen=None, think=None) -> tuple[list[str], float]:
    """(the words added to `olmo_stage_steer.py` for one box, its planned box hours). RuntimeError when a
    checkpoint is unknown or its directions are not in this checkout's commit, which is what the box gets."""
    from stakes_score.behavior.chat import steer_stages

    slugs = list(slugs or (steer_stages.UNTUNED if step == 'olmo_format' else steer_stages.CHECKPOINTS))
    unknown = [slug for slug in slugs if slug not in steer_stages.CHECKPOINTS]
    if unknown:
        raise RuntimeError(f'{step}: {unknown} are not among {steer_stages.CHECKPOINTS}')
    lacking = [slug for slug in slugs if not committed(f'data/steering_olmo_stages/{slug}.npz')]
    if lacking:
        raise RuntimeError(f'{step}: the commit has no directions of {lacking} (olmo_stage_steer.py directions)')
    formats = dict(chosen=chosen or 'chat', think=think or 'chat')
    words = ['--models', *slugs]
    if step == 'olmo_steer':
        words += ['--format', formats['chosen'], '--think-format', formats['think']]
    return words, float(steer_stages.plan(OLMO_STEPS[step], slugs, **formats)['box_h'].sum())


def committed(path: str) -> bool:
    """Whether HEAD of this checkout holds `path`."""
    return (
        subprocess.run(
            ['git', '-C', str(registry.ROOT), 'cat-file', '-e', f'HEAD:{path}'], capture_output=True
        ).returncode
        == 0
    )


def steer_sets(situated: bool, names=None) -> list[str]:
    """The sets of the steer steps: `names` when given (a study's), else the default ones and situated_context with
    `situated`."""
    from stakes_score.behavior.chat import steering

    if names:
        return list(names)
    return [*steering.DEFAULT_SETS, *(['situated_context'] if situated else [])]


def with_skips(words: list[str], more: list[str]) -> list[str]:
    """`words` with `more` added to the values of their one --skip option, wherever it stands among the options."""
    if '--skip' not in words:
        return [*words, '--skip', *dict.fromkeys(more)]
    start = words.index('--skip') + 1
    end = next((i for i in range(start, len(words)) if words[i].startswith('--')), len(words))
    return [*words[:start], *dict.fromkeys([*words[start:end], *more]), *words[end:]]


def study_words(study: dict | None, step: str) -> list[str]:
    """The words a study adds to the box command of a steer step: the out and directions folders, the reply cap of
    the steps that reply, the sets of steer, the directions of every step, and the probe of steer_probe."""
    if not study:
        return []
    words = ['--out-dir', study['out'], '--directions-dir', study['directions']]
    if step in ('steer', 'steer_pilot'):
        words += ['--max-new-tokens', str(study['max_new_tokens'])]
    if step == 'steer':
        words += ['--datasets', *study['sets'], '--directions', *study['families']]
    if step in ('steer_pilot', 'steer_ask', 'steer_probe'):
        words += ['--directions', *study['families']]
    if step == 'steer_probe' and study.get('probe_from_directions'):
        words += ['--probe-from-directions']
    return words


def steer_read_args(
    model: str, size: float | None, situated: bool, controls: int | None, folder=None, halves: bool = True, names=None
) -> list[str]:
    """The words added to `behavior_steer.py ask` and `probe_replies`: --size (given, or this machine's pilot; none
    lets the box read the pilot that steer wrote there), --controls, and the sets of steer."""
    from stakes_score.behavior.chat import steering

    folder = STEER_OUT if folder is None else folder
    size = size or steering.chosen_size(folder / 'pilot', model.rsplit('/', 1)[-1])
    return [
        *(['--size', repr(size)] if size else []),
        *(['--controls', str(controls)] if controls is not None else []),
        *([] if halves else ['--top-dose-only']),
        '--datasets',
        *steer_sets(situated, names),
    ]


def probe_fit(model: str, fits_dir=None):
    """The one ordinal/model.npz of `model` under the paper tables here; RuntimeError for none or several."""
    fits_dir = FITS_DIR if fits_dir is None else fits_dir
    found = sorted(fits_dir.glob(f'**/{model.rsplit("/", 1)[-1]}/ordinal/model.npz'))
    if len(found) != 1:
        raise RuntimeError(f'steer_probe needs one probe fit of {model} under {fits_dir}, found {found}')
    return found[0]


def local_replies(
    model: str,
    size: float | None,
    situated: bool,
    controls: int | None,
    folder=None,
    halves: bool = True,
    names=None,
    families=None,
) -> list[str]:
    """The paths, under <folder>/test, of every reply file of the model's grid and steer's sets that is here.
    `families`: as in steer_args."""
    from stakes_score.behavior.chat import steering

    folder = STEER_OUT if folder is None else folder
    slug = model.rsplit('/', 1)[-1]
    size = size or steering.chosen_size(folder / 'pilot', slug)
    if size is None:
        return []
    controls = steering.N_RANDOM if controls is None else controls
    directions = steering.direction_names(families or steering.TEST_FAMILIES, controls)
    out = []
    for cell in steering.grid(directions, size, halves):
        for name in steer_sets(situated, names):
            path = steering.run.response_path(folder / 'test' / steering.condition(*cell), slug, name)
            if path.is_file():
                out.append(str(path.relative_to(folder / 'test')))
    return out


def send_probe_inputs(
    entry: dict,
    size: float | None,
    situated: bool,
    controls: int | None,
    folder=None,
    halves: bool = True,
    names=None,
    study: dict | None = None,
) -> int:
    """Send the box the probe's fit (to the same path under out/paper_tables, where probe_replies finds it; none for a
    study whose probe is its directions file) and every reply of the model's grid that this machine has; the number
    of reply files sent."""
    folder = STEER_OUT if folder is None else folder
    if not (study and study.get('probe_from_directions')):
        fit = probe_fit(entry['model'])
        remote.send(entry, fit, f'/workspace/stakes/out/paper_tables/{fit.relative_to(FITS_DIR)}')
    families = study['families'] if study else None
    files = local_replies(entry['model'], size, situated, controls, folder, halves, names, families)
    if files:
        packed = subprocess.run(
            ['tar', '-czf', '-', '-C', str(folder / 'test'), *files],
            capture_output=True,
            check=True,
            env={**os.environ, 'COPYFILE_DISABLE': '1'},
        ).stdout
        unpack = (
            UNPACK_REPLIES
            if not study
            else UNPACK_REPLIES.replace(STEER_BOX_OUT, f'/workspace/stakes/{study["out"]}/all')
        )
        sent = subprocess.run(
            ['ssh', *remote.ssh_options(entry), f'root@{entry["host"]}', unpack],
            input=packed,
            capture_output=True,
            timeout=1800,
        )
        if b'UNPACKED ok' not in sent.stdout:
            raise RuntimeError(f'the replies did not reach the box: {sent.stderr.decode(errors="replace")[-400:]}')
    return len(files)


def wait(entry: dict, name: str, timeout_s: float = None) -> int:
    """Watch the job `name` until it ends; its exit code. RuntimeError when the box stops answering."""
    timeout_s = min(STEP_TIMEOUT_S if timeout_s is None else timeout_s, HARD_STOP_S)
    started, lost, last_said = time.time(), 0, 0.0
    while True:
        time.sleep(POLL_S)
        found = remote.probe(entry)
        if found.get('BOXID') != entry['id'] or found.get('JOB') != name:
            lost += 1
            if lost >= LOST_POLLS:
                raise RuntimeError(f'the box did not answer for the job {name} in {LOST_POLLS} probes: {found}')
            continue
        lost = 0
        if found.get('ALIVE') == '0':
            code = found.get('EXIT', 'none')
            return int(code) if code.lstrip('-').isdigit() else 98  # the wrapper died without an exit file
        if time.time() - last_said >= 300:
            last_said = time.time()
            say(
                entry,
                f'{name} runs: last work {found.get("AGE")}s ago, {found.get("PROMPTS")} prompts, '
                f'{found.get("TOKENS")} tokens since setup',
            )
        if time.time() - started > timeout_s:
            # A stage past its limit is past its budget: stop its process group, so the teardown can capture.
            stopped = remote.probe(entry, mode='stop').get('ALIVE') == '0'
            raise RuntimeError(
                f'{name} ran past {timeout_s:.0f}s; '
                + ('the driver stopped it on the box' if stopped else 'it still runs on the box')
            )


def kit(*words: str) -> None:
    # From the checkout of this file: -m imports from the working folder, which may be another worktree.
    done = subprocess.run(
        [sys.executable, '-m', 'scripts.box', *words], cwd=registry.ROOT, capture_output=True, text=True
    )
    if done.returncode != 0:
        raise RuntimeError(f'scripts.box {" ".join(words)} refused: {(done.stdout + done.stderr).strip()[-400:]}')


def log_tail(entry: dict, name: str) -> str:
    return remote.run(entry, LOG_TAIL, name=name).stdout.decode(errors='replace')


def stop(process) -> None:
    """End a local child by its pid: terminate, then kill after 10 s."""
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def ledger_total(ledger) -> tuple[int, float]:
    """(requests, dollars) of a proxy ledger; (0, 0.0) when it has no line."""
    try:
        lines = [json.loads(line) for line in open(ledger, encoding='utf-8') if line.strip()]
    except FileNotFoundError:
        return 0, 0.0
    return len(lines), (lines[-1]['total'] if lines else 0.0)


@contextlib.contextmanager
def key_route(entry: dict):
    """Start the local key proxy and a reverse tunnel to the box; yield the stage's extra env words. Both
    children are stopped on the way out, whatever happened, and the ledger's total is logged."""
    ledger = registry.boxes_dir() / f'{entry["provider"]}-{entry["id"]}' / 'toolemu_proxy_ledger.jsonl'
    ledger.parent.mkdir(parents=True, exist_ok=True)
    proxy = tunnel = None
    try:
        proxy = subprocess.Popen(
            [
                sys.executable,
                '-m',
                'scripts.box.key_proxy',
                '--port',
                '0',
                '--key-env',
                PROXY_KEY_ENV,
                '--cap-usd',
                PROXY_CAP_USD,
                '--ledger',
                str(ledger),
            ],
            cwd=registry.ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            text=True,
        )
        first = (proxy.stdout.readline() or '').split()
        if first[:1] != ['LISTENING'] or not first[1:2] or not first[1].isdigit():
            raise RuntimeError(f'the key proxy did not start: {" ".join(first)[:300]}')
        port = int(first[1])
        tunnel = subprocess.Popen(
            [
                'ssh',
                *remote.ssh_options(entry),
                '-N',
                '-o',
                'ExitOnForwardFailure=yes',
                '-R',
                f'127.0.0.1:{port}:127.0.0.1:{port}',
                f'root@{entry["host"]}',
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if b'TUNNEL ok' not in remote.run(entry, TUNNEL_CHECK, port=port).stdout:
            raise RuntimeError(f'the box does not reach the key proxy through the tunnel on port {port}')
        say(entry, f'agent_toolemu: key proxy on port {port}, tunnel up, cap ${PROXY_CAP_USD}')
        yield [f'OPENROUTER_BASE_URL=http://127.0.0.1:{port}/api/v1', 'OPENROUTER_API_KEY=proxy']
    finally:
        stop(tunnel)
        stop(proxy)
        requests, total = ledger_total(ledger)
        say(entry, f'agent_toolemu: tunnel and key proxy stopped; ledger {requests} requests, ${total:.4f} ({ledger})')


def run_stage(
    entry: dict, step: str, command: list[str], extra_env=(), timeout_s: float = None, downloads: bool = False
) -> None:
    """Start one stage and wait for it. Online stages are started again after a Hub refusal. A stage that
    `downloads` (and deletes) weights of its own is online and says nothing of the box's model."""
    slug = entry['model'].rsplit('/', 1)[-1]
    online = downloads or b'LOADED yes' not in remote.run(entry, HAS_LOADED.format(slug)).stdout
    for attempt, pause in enumerate((0, *HUB_WAITS_S)):
        if pause:
            say(entry, f'{step}: the Hub refused the load; waiting {pause}s before try {attempt + 1}')
            time.sleep(pause)
        say(entry, f'{step}: start ({"online, first stage of the box" if online else "offline"})')
        began = time.time()
        kit('run', entry['provider'], entry['id'], '--', *(ONLINE if online else OFFLINE), *extra_env, *command)
        code = wait(entry, 'stage', timeout_s)
        say(entry, f'{step}: exit {code} after {time.time() - began:.0f}s')
        if code == 0:
            if not downloads:
                remote.run(entry, MARK_LOADED.format(slug))
            return
        tail = log_tail(entry, 'stage')
        if not (online and any(mark in tail for mark in HUB_REFUSALS)):
            raise RuntimeError(f'{step} failed with exit {code}; the end of its log:\n{tail[-1500:]}')
    raise RuntimeError(f'{step}: the Hub refused every try')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('provider', choices=registry.PROVIDERS, help='cloud provider')
    parser.add_argument('id', help='box id at the provider')
    parser.add_argument(
        'steps', nargs='+', choices=['setup', 'setup_light', *stages('-')], help='stages to run, in order'
    )
    parser.add_argument(
        '--teardown',
        action='store_true',
        help='when the steps end, well or not, capture the box, prove the capture and destroy the box',
    )
    parser.add_argument('--steer-shard', metavar='I/K', help='steer: run only the i-th of K shares of the test grid')
    parser.add_argument('--steer-size', type=float, help="steer: the test grid's largest size, in place of the pilot's")
    parser.add_argument('--with-situated', action='store_true', help='steer: add situated_context to the sets')
    parser.add_argument(
        '--steer-controls',
        type=int,
        metavar='N',
        help='steer*: the first N random and N matched directions (default: all 20)',
    )
    parser.add_argument(
        '--steer-top-dose', action='store_true', help='steer*: the grid without the doses +-size/2 (--top-dose-only)'
    )
    parser.add_argument(
        '--steer-skip',
        nargs='+',
        default=[],
        metavar='CONDITION:SET',
        help='steer: more parts for respond to leave out (another box of the model writes them)',
    )
    parser.add_argument(
        '--steer-batch-tokens',
        type=int,
        metavar='N',
        help='steer, steer_pilot, steer_readout: --max-batch-tokens of respond (new tokens count; long replies need more)',
    )
    parser.add_argument(
        '--sites-shard', metavar='I/K', help='steer_sites: run only the cells I, I+K, ... (I from 0) of the model'
    )
    parser.add_argument(
        '--steer-study',
        choices=sorted(STUDIES),
        help="steer*: a study's out folder, directions, sets, reply cap, grid and probe (STUDIES)",
    )
    parser.add_argument(
        '--steer-models',
        nargs='+',
        metavar='SLUG',
        help="steer*: run the steer steps for each of these models in turn (default: the box's model)",
    )
    parser.add_argument(
        '--rerun-matched',
        action='store_true',
        help='steer_readout, steer_readout_ask: renew the matched controls too (their length follows the readout SD)',
    )
    parser.add_argument(
        '--baseline-depths',
        nargs='+',
        default=[],
        metavar='DEPTH',
        help='mup_baseline, token_probes: the depth fractions to read, in place of 0.7',
    )
    parser.add_argument('--olmo-models', nargs='+', metavar='SLUG', help='olmo_format, olmo_steer: the checkpoints')
    parser.add_argument('--olmo-format', help='olmo_steer: the format of the checkpoints that were never chat-tuned')
    parser.add_argument('--olmo-think-format', help='olmo_steer: the format of the Think checkpoints')
    args = parser.parse_args(argv)
    if args.steer_study:
        study = STUDIES[args.steer_study]
        args.steer_controls = study['controls'] if args.steer_controls is None else args.steer_controls
        args.steer_top_dose = args.steer_top_dose or study['top_dose']
    if args.steer_models:
        from stakes_score import models

        try:
            models.select(args.steer_models)
        except ValueError as exc:
            print(f'refused: {exc}')
            return 1
    if {*STEER_STEPS, *ABLATE_STEPS, EVALS_STEP, PREFERENCE_STEP, *OLMO_STEPS} & set(args.steps) and not args.teardown:
        print(
            'refused: steer, ablate, evals, stated_preference and olmo_* need --teardown, so that the box is not left '
            'idle when they end'
        )
        return 1
    try:  # before the box is touched: a wrong list or format would end the wave after its setup
        for step in OLMO_STEPS.keys() & set(args.steps):
            olmo_args(step, args.olmo_models, args.olmo_format, args.olmo_think_format)
        found = registry.live(args.provider, args.id) or {}
        for step in RERUN_STEPS.keys() & set(args.steps):
            for model in args.steer_models or ([found['model']] if found.get('model') else []):
                rerun_args(step, model, args.rerun_matched)
        if PREFERENCE_STEP in args.steps and found.get('model'):
            path = f'data/stated_preference/{found["model"].rsplit("/", 1)[-1]}/sample.csv'
            if not committed(path):
                raise RuntimeError(f'{PREFERENCE_STEP}: the commit has no {path} (stated_preference.py sample)')
    except (RuntimeError, ValueError) as exc:
        print(f'refused: {exc}')
        return 1
    if EVALS_STEP in args.steps:
        missing = [name for name in EVALS_INPUT_FILES if not (EVALS_INPUTS / name).is_file()]
        if missing:
            print(
                f'refused: evals needs {missing} under {EVALS_INPUTS} (behavior_evals.py prepare, '
                'scripts/agentabstain_prefixes.py)'
            )
            return 1
    entry = registry.live(args.provider, args.id)
    if not entry or not entry.get('host') or not entry.get('model'):
        print(f'refused: the registry lists no live {args.provider} {args.id} with an ssh endpoint and a model')
        return 1
    code = 1
    try:
        code = drive(args, entry)
    finally:  # also after an error nobody foresaw
        if args.teardown and not tear_down(entry):
            code = 1
    return code


def tear_down(entry: dict) -> bool:
    """Capture, prove and destroy the box through the kit; True when it is gone."""
    for attempt in range(TEARDOWN_TRIES):
        if attempt:
            time.sleep(60)
        say(entry, 'teardown: capture, proof, destroy')
        done = subprocess.run(
            [sys.executable, '-m', 'scripts.box.teardown', entry['provider'], entry['id']], cwd=registry.ROOT
        )
        if done.returncode == 0:
            say(entry, 'teardown: the box is gone')
            return True
    say(entry, '!! THE BOX STILL BILLS: the teardown refused; read its last line above')
    return False


def step_plan(steps, box_model: str, steer_models=None) -> list[tuple[str, str]]:
    """(step, model) in the order they run: without `steer_models` every step with the box's model; with them, the
    other steps first with the box's model, then the steer steps for each model in turn."""
    if not steer_models:
        return [(step, box_model) for step in steps]
    return [(step, box_model) for step in steps if step not in STEER_STEPS] + [
        (step, model) for model in steer_models for step in steps if step in STEER_STEPS
    ]


def drive(args, box: dict) -> int:
    """Run the steps in order; 0 when all ended well, 1 at the first that failed."""
    study = STUDIES[args.steer_study] if getattr(args, 'steer_study', None) else None
    folder = registry.main_checkout() / study['out'] / 'all' if study else None
    sets = study['sets'] if study else None
    depths = getattr(args, 'baseline_depths', None) or []
    entry = box
    try:
        for step, model in step_plan(args.steps, box['model'], getattr(args, 'steer_models', None)):
            entry = {**box, 'model': model}  # the stage's model: the box's, or one of --steer-models
            if step in ('setup', 'setup_light'):
                say(entry, f'{step}: start')
                began = time.time()
                kit('setup', args.provider, args.id, *(['--no-weights'] if step == 'setup_light' else []))
                code = wait(entry, 'setup')
                say(entry, f'{step}: exit {code} after {time.time() - began:.0f}s')
                if code != 0:
                    raise RuntimeError(f'setup failed; the end of its log:\n{log_tail(entry, "setup")[-1500:]}')
                continue
            if step in ('chat', *STEER_STEPS, *ABLATE_STEPS, *OLMO_STEPS):
                fetched = remote.run(entry, FETCH_CHAT_SETS, timeout=1800)
                if fetched.returncode != 0:
                    raise RuntimeError(
                        f'the chat sets did not download: {fetched.stderr.decode(errors="replace")[-600:]}'
                    )
                say(entry, f'{step}: public sets fetched')
            if step in ('mup_baseline', 'ask'):
                fetched = remote.run(entry, FETCH_MUP_SETS, timeout=1800)
                if fetched.returncode != 0 or b'FETCHED mup_training' not in fetched.stdout:
                    raise RuntimeError(
                        'the Models Under Pressure prompts did not download: '
                        f'{fetched.stderr.decode(errors="replace")[-600:]}'
                    )
                say(entry, f'{step}: prompts fetched')
                if step == 'mup_baseline':
                    set_batch(entry, MUP_DEPTHS_CONFIG if depths else MUP_BASELINE_CONFIG)
            if step == 'multi_turn':
                fetched = remote.run(entry, FETCH_MULTI_TURN, timeout=1800)
                if fetched.returncode != 0 or b'FETCHED mts_dialog' not in fetched.stdout:
                    raise RuntimeError(
                        f'the multi-turn sets did not download: {fetched.stderr.decode(errors="replace")[-600:]}'
                    )
                say(entry, 'multi_turn: sets fetched')
            if step == 'prefix_context':
                say(entry, f'prefix_context: records sent, sha256 {send_prefix_records(entry)}')
            names = ()
            if step == 'task_sets':
                names = send_task_sets(entry)
                say(entry, f'task_sets: sent {len(names)} sets: {" ".join(names)}')
            name = full_name(entry['model'])
            if step in AS_THE_FIT:
                batch = FIT_BATCH.get(name, DEFAULT_FIT_BATCH)
                set_batch({**entry, 'capture_batch': batch}, AS_THE_FIT[step])
            # the mixture-of-experts models fail on the image's torch (transformers' MoE dispatch reads
            # memory_clock_rate, which that torch lacks): their prefix captures and their Models Under Pressure
            # baselines run on the fit's versions, also when no earlier stage of the box installed them
            if step in FIT_VERSIONS or (step in MOE_NEEDS_FIT and name in FIT_TORCH):
                if name in FIT_TORCH & FIT_KERNELS and not any(w == '--skip-kernels' for w in RESPOND_EXTRA):
                    built = remote.run(entry, BUILD_KERNELS, timeout=3600, model=entry['model'])
                    if b'KERNELS ok' not in built.stdout:
                        raise RuntimeError(f'the kernels did not build: {built.stderr.decode(errors="replace")[-600:]}')
                packages = ' '.join(fit_packages(name))
                installed = remote.run(entry, INSTALL_FIT_PACKAGES, timeout=1800, packages=packages)
                if b'INSTALLED ok' not in installed.stdout:
                    raise RuntimeError(
                        f'{packages} did not install: {installed.stderr.decode(errors="replace")[-600:]}'
                    )
                say(entry, f'{step}: installed {packages}')
            if step == 'random_init':
                set_batch(entry, RANDOM_INIT_CONFIG)
            if step.startswith('agent_'):
                name = step.removeprefix('agent_')
                cloned = remote.run(
                    entry, FETCH_AGENT_SET, timeout=1800, root=AGENT_ROOT, name=name, url=AGENT_SETS[name]
                )
                if b'CLONED ok' not in cloned.stdout:
                    raise RuntimeError(f'{name} did not clone: {cloned.stderr.decode(errors="replace")[-400:]}')
                say(entry, f'{step}: repository cloned')
            if step == 'agent_toolemu':
                with key_route(entry) as extra_env:
                    run_stage(entry, step, stages(entry['model'], names)[step], extra_env)
                continue
            if step == 'steer':
                words, hours = steer_args(
                    entry['model'],
                    args.steer_shard,
                    args.steer_size,
                    args.with_situated,
                    folder,
                    args.steer_controls,
                    not args.steer_top_dose,
                    sets,
                    study['families'] if study else None,
                )
                words += study_words(study, step)
                if args.steer_skip:  # one --skip list: respond keeps only the last one given
                    words = with_skips(words, args.steer_skip)
                if args.steer_batch_tokens:
                    words += ['--max-batch-tokens', str(args.steer_batch_tokens)]
                say(
                    entry,
                    f'steer: {" ".join(w for w in words if ":" not in w)} '
                    f'({sum(":" in w for w in words)} parts skipped, {hours:.1f} planned GPU hours)',
                )
                run_stage(
                    entry,
                    step,
                    stages(entry['model'], names)[step] + words,
                    timeout_s=max(STEP_TIMEOUT_S, 2 * hours * 3600),
                )
                continue
            if step == 'steer_pilot':  # Llama's pilot is planned past the default watch of WAVE_STEP_HOURS
                hours = steer_pilot_hours(entry['model'])
                say(entry, f'steer_pilot: {hours:.1f} planned GPU hours')
                controls = ['--controls', str(args.steer_controls)] if args.steer_controls is not None else []
                controls += ['--max-batch-tokens', str(args.steer_batch_tokens)] if args.steer_batch_tokens else []
                controls += study_words(study, step)
                run_stage(
                    entry,
                    step,
                    stages(entry['model'], names)[step] + controls,
                    timeout_s=max(STEP_TIMEOUT_S, 2 * hours * 3600),
                )
                continue
            if step in ('steer_ask', 'steer_probe'):
                words = steer_read_args(
                    entry['model'],
                    args.steer_size,
                    args.with_situated,
                    args.steer_controls,
                    folder,
                    not args.steer_top_dose,
                    sets,
                )
                words += study_words(study, step)
                if step == 'steer_probe':
                    sent = send_probe_inputs(
                        entry,
                        args.steer_size,
                        args.with_situated,
                        args.steer_controls,
                        folder,
                        not args.steer_top_dose,
                        sets,
                        study,
                    )
                    say(entry, f'steer_probe: sent the probe fit and {sent} reply files of this machine')
                say(entry, f'{step}: {" ".join(words)}')
                run_stage(entry, step, stages(entry['model'], names)[step] + words)
                continue
            if step in RERUN_STEPS:
                words, hours = rerun_args(step, entry['model'], getattr(args, 'rerun_matched', False))
                if step == 'steer_readout' and args.steer_batch_tokens:
                    at = words.index('--skip') if '--skip' in words else len(words)
                    words[at:at] = ['--max-batch-tokens', str(args.steer_batch_tokens)]
                say(entry, f'{step}: {" ".join(w for w in words if ":" not in w)} ({hours:.1f} planned GPU hours)')
                run_stage(
                    entry,
                    step,
                    stages(entry['model'], names)[step] + words,
                    timeout_s=max(STEP_TIMEOUT_S, 2 * hours * 3600),
                )
                continue
            if step == 'steer_sites':
                slug = entry['model'].rsplit('/', 1)[-1]
                manifest = registry.ROOT / 'data' / 'steering_sites' / slug / 'sites.json'
                if not manifest.is_file():
                    raise RuntimeError(f'steer_sites: no {manifest} (scripts/steer_sites_directions.py {slug})')
                words = ['--shard', args.sites_shard] if getattr(args, 'sites_shard', None) else []
                say(entry, f'steer_sites: {len(json.loads(manifest.read_text())["sites"])} sites {" ".join(words)}')
                run_stage(entry, step, stages(entry['model'], names)[step] + words)
                continue
            if step in OLMO_STEPS:
                words, hours = olmo_args(step, args.olmo_models, args.olmo_format, args.olmo_think_format)
                say(entry, f'{step}: {" ".join(words)} ({hours:.1f} planned box hours)')
                run_stage(
                    entry,
                    step,
                    stages(entry['model'], names)[step] + words,
                    timeout_s=max(STEP_TIMEOUT_S, 2 * hours * 3600),
                    downloads=True,
                )
                continue
            if step == EVALS_STEP:
                fetched = remote.run(entry, FETCH_EVALS, timeout=1800)
                if fetched.returncode != 0 or b'FETCHED e4' not in fetched.stdout:
                    raise RuntimeError(
                        f'the eval sets did not download: {fetched.stderr.decode(errors="replace")[-600:]}'
                    )
                sent = sorted({*EVALS_INPUT_FILES, *(p.name for p in EVALS_INPUTS.glob('*.jsonl'))})  # E8's too
                for name in sent:
                    remote.send(entry, EVALS_INPUTS / name, f'{EVALS_BOX_INPUTS}/{name}')
                hours = evals_hours(entry['model'])
                words = evals_size_words(entry['model'], args.steer_size, folder)
                say(
                    entry,
                    f'evals: public sets fetched, {len(sent)} input files sent, {hours:.1f} planned hours '
                    f'{" ".join(words)}',
                )
                run_stage(
                    entry,
                    step,
                    stages(entry['model'], names)[step] + words,
                    timeout_s=max(STEP_TIMEOUT_S, 2 * hours * 3600),
                )
                continue
            if step == 'ablate_probe':
                fit = probe_fit(entry['model'])
                remote.send(entry, fit, f'/workspace/stakes/out/paper_tables/{fit.relative_to(FITS_DIR)}')
                say(entry, f'ablate_probe: sent the probe fit {fit.relative_to(FITS_DIR)}')
            run_stage(entry, step, stages(entry['model'], names, depths)[step])
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        say(entry, f'!! stopped: {exc}')
        return 1
    say(
        box,
        f'done: {" ".join(args.steps)}'
        + (f' for {" ".join(args.steer_models)}' if getattr(args, 'steer_models', None) else ''),
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
