"""Warm GPU cost of additional features above a baseline already using (a,b)."""

import time
from pathlib import Path

import numpy as np
import torch

from forecast import save
from geometry import coordinates, distances, probability
from learn import accuracy, median, probe


def measure(width, device):
    torch.manual_seed(872 + width)
    g = torch.Generator(device=device).manual_seed(222)
    rand = lambda *s: torch.randn(64, *s, dtype=torch.double, device=device)
    z, w, c = rand(512, width), rand(12, width), rand(12)
    y = rand(512).sign()
    a, signed = coordinates(z, w, c)
    b = signed.abs()
    earlier, prev = coordinates(z + 0.01 * rand(512, width), w, c)
    prev = prev.abs()

    def meter(variant):
        out = []
        if variant.startswith("full") or variant == "strong_motion":
            a0, b0 = earlier[:, 384:], prev[:, 384:]
            at, bt = a[:, 384:], b[:, 384:]
            kl, fr = distances(a0, b0, at, bt)
            out.extend(
                [
                    median(kl),
                    median(fr) / 10,
                    median((probability(at, bt) - probability(a0, b0)).abs()) / 10,
                ]
            )
        if variant != "strong_motion":
            if variant.endswith("angle"):
                feats = torch.atan2(a, b)
            else:
                feats = probability(a, b)
                if variant.endswith("mc"):
                    feats = (
                        torch.binomial(torch.full_like(feats, 32), feats, generator=g)
                        / 32
                    )
            out.append(accuracy(probe(feats, y), y[:, 384:]))
        return out

    names = [
        "strong_motion",
        "full",
        "full_angle",
        "full_mc",
        "strong_angle",
        "strong_mc",
        "strong_hit",
    ]
    rng = np.random.default_rng(62)
    for name in names:
        meter(name)
    latencies = []
    for repeat in range(25):
        for name in rng.permutation(names):
            torch.cuda.synchronize(device)
            t = time.perf_counter()
            meter(name)
            torch.cuda.synchronize(device)
            latencies.append(
                dict(
                    width=width,
                    repeat=repeat,
                    variant=str(name),
                    microseconds_per_seed=(time.perf_counter() - t) * 1e6 / 64,
                )
            )
    return latencies


if __name__ == "__main__":
    device = torch.device("cuda:0")
    if torch.cuda.mem_get_info(device)[0] < 2**32:
        raise RuntimeError("GPU occupied")
    root = Path("results")
    measured = [r for d in (2, 8) for r in measure(d, device)]
    save(root / "timings.csv", measured)
    print(torch.cuda.get_device_name(0), len(measured))
