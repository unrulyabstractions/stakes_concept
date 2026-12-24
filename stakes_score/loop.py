"""Sites of a looped model, where a core of decoder blocks runs several passes per forward pass.

Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, transformers model type `inkling2_loop`) has 24
distinct blocks: a prelude 0-5, a core 6-17 that runs 3 times with shared weights, and a coda
18-23. Each pass after the first restarts from the prelude's output and reads gated messages
from the previous pass. A forward pass therefore makes 48 block applications. Its blocks are
joined by attention residuals over groups of 6 blocks, so a block's output is the sum of its
group's updates so far, not the whole residual stream.

Indexing convention. An application is one call of a decoder block, numbered from 0 in call
order within one forward pass. Passes are numbered from 1. Prelude block k is application k;
core block k on pass p is application k + (p - 1) * core_size; coda block k is application
k + (num_passes - 1) * core_size. Each capture is the block's output, as in the paper. In
Inkling 2 Mini, block 16 is a16, a28 and a40 on passes 1, 2 and 3. With
`output_hidden_states=True` transformers returns 49 states: index 0 is the embeddings and index
a + 1 is application a, except the last, which holds the normed model output instead.

A multi-site cache of a looped model stores application indices as its layers and the Loop in
its settings; activations.capture_sites captures application a as call `block(a)[1]` of block
`block(a)[0]`, counting calls from zero at every forward pass.

Layer names of a looped model, the values `RunSpec.layer` takes for it:
    a<k>              application k
    <depth>, L<k>     block floor(depth * num_layers), or block k, on its last pass
    <depth>-mean      that block averaged over its passes (hidden dims)
    <depth>-concat    that block concatenated over its passes (passes x hidden dims)
                      (also L<k>-mean and L<k>-concat)
`appendix_l` gives, as such names, the seven candidate depths of the paper's layer-sweep appendix.
"""

import math
import re
from dataclasses import dataclass
from fractions import Fraction

POOLS = ('mean', 'concat')
_NAME = re.compile(
    r'(?:a(?P<application>\d+)|(?:L(?P<block>\d+)|(?P<depth>\d*\.?\d+))'
    r'(?:-(?P<pool>mean|concat))?)'
)


@dataclass(frozen=True)
class Loop:
    """The layout of a looped model: its distinct blocks, looped core and number of passes."""

    num_layers: int  # distinct decoder blocks
    core_start: int  # first looped block
    core_end: int  # one past the last looped block
    num_passes: int

    @property
    def core_size(self):
        return self.core_end - self.core_start

    @property
    def num_applications(self):
        """Block calls in one forward pass."""
        return self.num_layers + (self.num_passes - 1) * self.core_size

    def passes(self, block):
        """How many times `block` runs in one forward pass."""
        return self.num_passes if self.core_start <= block < self.core_end else 1

    def application(self, block, pass_):
        """Application index of `block` on pass `pass_` (from 1)."""
        if not 0 <= block < self.num_layers or not 1 <= pass_ <= self.passes(block):
            raise ValueError(f'Block {block} has no pass {pass_}.')
        if block < self.core_start:
            return block
        if block >= self.core_end:
            return block + (self.num_passes - 1) * self.core_size
        return block + (pass_ - 1) * self.core_size

    def block(self, application):
        """(block, pass) of an application index."""
        if not 0 <= application < self.num_applications:
            raise ValueError(f'No application {application} in {self.num_applications}.')
        looped = application - self.core_start
        if looped < 0:
            return application, 1
        if looped >= self.num_passes * self.core_size:
            return application - (self.num_passes - 1) * self.core_size, 1
        return self.core_start + looped % self.core_size, looped // self.core_size + 1


def from_config(config):
    """The Loop of a transformers config, or None if the model does not loop."""
    text = config.get_text_config()
    if getattr(text, 'loop_num_passes', 1) <= 1:
        return None
    return Loop(text.num_hidden_layers, text.loop_layer_index_start, text.loop_layer_index_end, text.loop_num_passes)


@dataclass(frozen=True)
class Call:
    """One application of a looped model as a hook sees it: call `call` (from 1) of decoder block
    `block` in each forward pass."""

    block: int
    call: int
    application: int


def call_of(loop, name):
    """The Call that layer name `name` reads; a pooled name reads several applications and raises."""
    (application, *rest), pool = resolve(loop, name)
    if pool is not None or rest:
        raise ValueError(f'Layer name {name!r} pools several applications; a hook acts at one.')
    block, pass_ = loop.block(application)
    return Call(block, pass_, application)


class _Handles:
    def __init__(self, handles):
        self.handles = handles

    def remove(self):
        for handle in self.handles:
            handle.remove()


def register_call_hook(decoder, call, hook):
    """Register the forward hook `hook` on block `call.block` of `decoder` (a text model with
    `layers`) so that it runs at call `call.call` of every forward pass of `decoder` and at no other.
    Calls are counted from zero at every forward pass, as activations.capture_sites counts them.
    Returns a handle whose remove() takes the hook away."""
    seen = [0]

    def reset(_module, _inputs):
        seen[0] = 0

    def gated(module, inputs, output):
        seen[0] += 1
        return hook(module, inputs, output) if seen[0] == call.call else None

    return _Handles([decoder.register_forward_pre_hook(reset), decoder.layers[call.block].register_forward_hook(gated)])


def depth_block(depth, num_layers):
    """Block floor(depth * num_layers), computed exactly from the decimal string `depth`."""
    return math.floor(Fraction(depth) * num_layers)


def resolve(loop, name):
    """(application indices, pool) that layer name `name` reads; pool is None, 'mean' or
    'concat'."""
    match = _NAME.fullmatch(name)
    if match is None:
        raise ValueError(f'Unknown layer name {name!r} for a looped model.')
    if match['application'] is not None:
        application = int(match['application'])
        loop.block(application)
        return [application], None
    block = int(match['block']) if match['block'] is not None else depth_block(match['depth'], loop.num_layers)
    if not 0 <= block < loop.num_layers:
        raise ValueError(f'Layer name {name!r} is block {block}, outside [0, {loop.num_layers}).')
    if match['pool'] is None:
        return [loop.application(block, loop.passes(block))], None
    if loop.passes(block) == 1:
        raise ValueError(f'Layer name {name!r} pools block {block}, which runs once.')
    return [loop.application(block, p) for p in range(1, loop.num_passes + 1)], match['pool']


def combine(X, pool):
    """(N, hidden) or (N, passes * hidden) from the captures X (N, k, hidden) of one name."""
    if pool is None:
        if X.shape[1] != 1:
            raise ValueError('An unpooled site reads one application.')
        return X[:, 0]
    if pool == 'mean':
        return X.mean(axis=1)
    if pool == 'concat':
        return X.reshape(X.shape[0], -1)
    raise ValueError(f'Unknown pool {pool!r}; expected one of {POOLS}.')


def appendix_l(loop, depth='0.7'):
    """{option: layer name} for the Appendix L options at `depth`: the depth block on each pass,
    depth over applications, depth into the core on the last pass, and the depth block pooled
    over passes by mean and by concatenation. For Inkling 2 Mini at 0.7: a16, a28, a40, a33,
    a38, L16-mean, L16-concat."""
    block = depth_block(depth, loop.num_layers)
    core = loop.core_start + depth_block(depth, loop.core_size)
    sites = {f'physical-pass{p}': f'a{loop.application(block, p)}' for p in range(1, loop.passes(block) + 1)}
    sites['applications'] = f'a{depth_block(depth, loop.num_applications)}'
    sites['core'] = f'a{loop.application(core, loop.num_passes)}'
    sites['pooled-mean'] = f'L{block}-mean'
    sites['pooled-concat'] = f'L{block}-concat'
    return sites


def pass_cosines(X):
    """Agreement between passes, the check that the pooled mean presumes: for captures X
    (N, passes, hidden) of one block, one row per pair of passes with the mean over prompts of
    the cosine between the two captures, raw and after centering each pass over prompts."""
    import numpy as np

    X = np.asarray(X, dtype=np.float64)
    centered = X - X.mean(axis=0, keepdims=True)

    def mean_cosine(A, B):
        norms = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
        return float(np.mean(np.sum(A * B, axis=1) / norms))

    return [
        dict(
            pass_a=i + 1,
            pass_b=j + 1,
            cosine=mean_cosine(X[:, i], X[:, j]),
            centered_cosine=mean_cosine(centered[:, i], centered[:, j]),
        )
        for i in range(X.shape[1])
        for j in range(i + 1, X.shape[1])
    ]
