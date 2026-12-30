"""Inputs shared by trace generation, CUDA dispatch and the scalar reference."""

import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
N, Z, H = 48, 4, 48
TRAIN = range(51001, 51017)
TEST = range(61001, 61513)
KINDS = ("format", "build", "export", "sync")
MODES = ("clean", "drop", "outage", "reversed", "iid", "no_probe")
ARMS = ("hold", "timeout", "predict", "oldest", "empirical", "tensor", "full")
NS = "io.github.rbajaj5.workspace"
SCALE = 10000
TTL = 4
RELEASE = 9000


def inputs(seed, mode):
    """Same RNG prefix and drop tape as fleet_transfer.model.jobs."""
    rng = random.Random(seed)
    base = [(rng.randrange(Z), rng.randrange(16), rng.randint(2, 6)) for _ in range(N)]
    drop = [[rng.random() < 0.2 for _ in range(N)] for _ in range(H)]
    jobs = []
    for z, a, d in base:
        k = rng.randrange(4)
        group = 3 - k if mode == "reversed" else k
        duration = d if mode == "iid" else 1 + (d - 2) // 2 + (0, 1, 3, 4)[group]
        jobs.append((z, a, k, duration))
    if mode != "drop":
        drop = [[mode != "clean" and 9 <= tick < 24] * N for tick in range(H)]
    return jobs, drop
