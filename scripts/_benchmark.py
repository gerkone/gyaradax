"""Synchronized timings for the paper and component benchmarks."""

from time import perf_counter

import jax
import numpy as np


def time_calls(fn, *args, warmup=3, trials=15):
    """Return mean and standard deviation in milliseconds after warmup."""
    for _ in range(warmup):
        jax.block_until_ready(fn(*args))
    times = []
    for _ in range(trials):
        start = perf_counter()
        jax.block_until_ready(fn(*args))
        times.append((perf_counter() - start) * 1e3)
    return float(np.mean(times)), float(np.std(times))
