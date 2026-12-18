"""Exits 1 if a copy from one GPU of the box to another changes its values: a model split over the GPUs would
read garbage. On 2026-12-16 a rented box corrupted every such copy while nvidia-smi reported its link as OK."""

import itertools
import sys

import torch


def wrong(source, target, size, dtype):
    """How many of `size` random values differ after the copy, against the same copy through the CPU."""
    values = torch.randint(1, 100, (size,), device=source).to(dtype)
    direct = values.to(target)
    return int((direct != values.cpu().to(target)).sum())


def main():
    gpus = [f'cuda:{i}' for i in range(torch.cuda.device_count())]
    bad = {
        (a, b): count
        for a, b in itertools.permutations(gpus, 2)
        if (
            count := sum(
                wrong(a, b, size, dtype) for size in (4096, 8_000_000) for dtype in (torch.int64, torch.float16)
            )
        )
    }
    for (a, b), count in bad.items():
        print(f'copies from {a} to {b} changed {count} values')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
