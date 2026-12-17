import numpy as np

from writer_size_control import draw


def test_draw_holds_the_count_of_every_level():
    levels = {f'{l}{i}': l for l in 'abc' for i in range(10)}
    kept = draw(levels, dict(a=3, b=10, c=0), np.random.default_rng(0))
    assert sorted(levels[t] for t in kept) == ['a'] * 3 + ['b'] * 10
