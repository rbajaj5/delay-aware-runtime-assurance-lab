"""Matched fresh runs to test whether sampled signs beat deterministic shrinkage."""

import json
import time
from pathlib import Path
from unittest.mock import patch

import torch

import forecast
import learn
from geometry import coordinates, probability
from run import command, sha

OUT = Path("results/extension")
N = 64


def shrink(p, y):
    # Conditional expected loss with fit-side sign noise and fixed centering.
    fit = p[:, 256:384]
    mu = fit.mean(1, keepdim=True)
    a = fit - mu
    noise = (fit * (1 - fit) / 32).sum(1)
    gram = a.mT @ a
    penalty = noise + 0.01 * (gram.diagonal(dim1=1, dim2=2) + noise)
    target = y[:, 256:384].double()
    center = target.mean(1, keepdim=True)
    w = torch.linalg.solve_ex(
        gram + torch.diag_embed(penalty.clamp_min(1e-12)),
        a.mT @ (target - center).unsqueeze(-1),
    )[0]
    return ((p[:, 384:512] - mu) @ w).squeeze(-1) + center


def augment(task, first, device):
    generator = torch.Generator(device=device).manual_seed(8000000 + first)
    score = learn.score

    # Scope the instrumentation to a single sequential call; the locked trainer stays unchanged.
    def hooked(x, y, side, p, *args):
        rows, state = score(x, y, side, p, *args)
        with torch.no_grad():
            z = learn.forward(x[:, :512], p)[0]
            a, b = coordinates(z.double(), p[4].double(), p[5].double())
            probs = probability(a, b.abs())
            signs = torch.zeros_like(a)
            for _ in range(4):
                u, v = torch.randn(
                    (2, 8, *a.shape), generator=generator, device=device, dtype=a.dtype
                )
                signs += ((a * u.abs() + b.abs() * v) > 0).sum(0)
            values = [shrink(probs, side), learn.probe(signs / 32, side)]
            for name, pred in zip(("shrink", "ratio"), values, strict=True):
                acc = learn.accuracy(pred, side[:, 384:512]).tolist()
                for row, value in zip(rows, acc, strict=True):
                    row[name] = value
        return rows, state

    with patch.object(learn, "score", hooked):
        return learn.train(task, 2, "normal", list(range(first, first + N)), device)[0]


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda:0")
    if torch.cuda.mem_get_info(device)[0] < 2**32:
        raise RuntimeError("busy device")
    manifest = OUT / "run.json"
    hashes = {
        k: sha(k)
        for k in (
            "learn.py",
            "geometry.py",
            "forecast.py",
            "FOLLOWUP.md",
            "followup.py",
        )
    }
    meta = (
        json.loads(manifest.read_text())
        if manifest.exists()
        else dict(
            hashes=hashes,
            device=torch.cuda.get_device_name(device),
            files={},
            driver=command(
                "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
            ),
        )
    )
    if hashes != meta["hashes"]:
        raise ValueError("Protocol changed")
    features = {
        k: forecast.FEATURES[k]
        for k in ("zero", "strong", "strong_motion", "full", "full_mc")
    }
    for name in ("shrink", "ratio"):
        features[name] = features["strong_motion"] + " " + name
    pairs = [
        ("full", "full_mc"),
        ("full", "ratio"),
        ("full", "shrink"),
        ("shrink", "full_mc"),
        ("full_mc", "ratio"),
        ("strong_motion", "full_mc"),
        ("strong_motion", "ratio"),
        ("zero", "full_mc"),
    ]
    with (
        patch.object(forecast, "FEATURES", features),
        patch.object(forecast, "PAIRS", pairs),
    ):
        for phase in ("dev", "test"):
            for index, task in enumerate(learn.TASKS[: 2 if phase == "dev" else 3]):
                name = f"{phase}_{task}_2_normal.csv"
                first = (60000 if phase == "dev" else 70000) + index * 1000
                if name in meta["files"]:
                    if sha(OUT / name) != meta["files"][name]["sha256"]:
                        raise ValueError("Run changed")
                    continue
                start = time.perf_counter()
                rows = augment(task, first, device)
                forecast.save(OUT / name, rows)
                meta["files"][name] = dict(
                    seconds=time.perf_counter() - start,
                    sha256=sha(OUT / name),
                    seed_start=first,
                    mc_seed=4000000 + first,
                    ratio_seed=8000000 + first,
                )
                forecast.dump(manifest, meta)
                print(name, len(rows), flush=True)
            if phase == "dev":
                forecast.dump(OUT / "frozen_2.json", forecast.fit(OUT, 2))
        forecast.evaluate(OUT)


if __name__ == "__main__":
    main()
