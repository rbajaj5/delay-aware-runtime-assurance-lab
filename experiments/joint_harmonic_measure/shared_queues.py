"""Matched CUDA workloads: four partial reports of one service grid plus outage and oracle."""

import csv
import time

import torch

from compare import R, table
from passage import DT, exp_grid, solve
from passage_policy import BATCH, SEEDS, N, P, observe, swap_halves
from resonance import VIS

DEV = tuple(SEEDS.values())
TEST = tuple(range(910003, 990003, 10000))
FIELDS = ("old", "old_alt", "actual", "alt_actual", "f1", "f1_alt", "f2", "f3", "f4")


def views(grid, updated, gen):
    mask = torch.rand(grid.shape, device=grid.device, dtype=DT, generator=gen)
    return observe(grid, updated, mask, VIS)


def stream(seed):
    def rng(offset):
        return torch.Generator(device="cuda").manual_seed(seed + offset)

    g = rng(0)
    sensors = [rng(9000 + i) for i in range(4)]
    blocks = []
    for _ in range(1024 // BATCH):
        a = exp_grid(N, BATCH, g)
        b = exp_grid(N, BATCH, g)
        w = torch.where(
            torch.rand(a.shape, device="cuda", dtype=DT, generator=g) < P, b, a
        )
        f = views(a, w, sensors[0])
        scores = []
        for v in (a, w, f):
            scores.extend((solve(v, False), solve(swap_halves(v), False)))
        for r in sensors[1:]:
            scores.append(solve(views(a, w, r), False))
        blocks.append(torch.stack(scores, 1))
    return torch.cat(blocks)


@torch.no_grad()
def generate():
    with (R / "policy_pairs.csv").open() as file:
        old = [
            [
                float(row[k])
                for k in ("original", "actual", "alt_actual", "forecast", "alternative")
            ]
            for row in csv.DictReader(file)
            if float(row["visible"]) == VIS
        ]
    start = time.perf_counter()
    parts = []
    for i, seed in enumerate(DEV + TEST):
        x = stream(seed)
        if i < len(DEV):
            ref = torch.tensor(
                old[i * 1024 : (i + 1) * 1024], dtype=DT, device=x.device
            )
            torch.testing.assert_close(
                x[:, [0, 2, 3, 4, 5]], ref, rtol=1e-11, atol=1e-8
            )
        torch.cuda.synchronize()
        print(
            "calibration" if seed in DEV else "test",
            seed,
            round(time.perf_counter() - start, 2),
            flush=True,
        )
        parts.append(x)
    data = torch.cat(parts)
    rows = [
        {"seed": seed, "pair": i, **dict(zip(FIELDS, values, strict=True))}
        for seed, part in zip(DEV + TEST, parts, strict=True)
        for i, values in enumerate(part.tolist())
    ]
    table("shared_queues", rows)
    return data


def load(device):
    with (R / "shared_queues.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(int(r["seed"]), int(r["pair"])) for r in rows] == [
        (seed, i) for seed in DEV + TEST for i in range(1024)
    ]
    return torch.tensor(
        [[float(r[k]) for k in FIELDS] for r in rows], device=device, dtype=DT
    )


if __name__ == "__main__":
    generate()
