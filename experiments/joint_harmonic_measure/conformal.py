"""Post-hoc planar controls: recover small exit shifts, then test predictive value."""

import hashlib
import json
import math
import time

import numpy as np
import torch

from compare import MODELS, REG, SETS, R, load, matrix, summarize, table, target
from exit_law import directions, walk
from resolution_audit import reconstruct

D = torch.float64


def poisson_delta(dot, h):
    """P_h - 1 without subtracting nearly equal numbers; h is in disk radii."""
    if abs(h) >= 1:
        raise ValueError("start outside the inner disk")
    return 2 * h * (dot - h) / (1 - 2 * h * dot + h * h)


def shape(idx, pos, facets):
    """Log conformal radius, |a2|, unresolved fraction. Condition on usable draws."""
    use = (idx < facets).double()
    prob = use / use.sum(1, keepdim=True)
    dist = pos.norm(dim=-1).clamp_min(1e-100)
    logr = (prob * dist.log()).sum(1)
    vector = ((prob / dist.square()).unsqueeze(-1) * pos).sum(1)
    return logr, logr.exp() * vector.norm(dim=-1), 1 - use.mean(1)


def wedge(device):
    prev = json.loads((R / "checks.json").read_text())["epsilon"]
    old = [a for a in prev if a["n"] == 16384]
    normals = torch.tensor([[[-1, 0], [0, -1]]], device=device, dtype=D)
    b = normals.new_ones((1, 2))
    records = []
    for seed in range(64):
        u = directions(16384, 2, 192, 381600 + seed, device, D)
        idx, pos, _, _ = walk(normals, b, u, 1e-7)
        left = ((idx == 0).double() - (idx == 1).double()) / 2
        # Zero for unresolved (impute 1/2); bound its separate contribution below.
        logr, a2, missing = shape(idx, pos, 2)
        estimates = [
            (poisson_delta(u[0, :, 1], r["epsilon"]) * left).mean() for r in old
        ]
        records.append(torch.stack([*estimates, logr[0].exp(), a2[0], missing[0]]))
    x = torch.stack(records).cpu().numpy()
    rows = []
    for i, r in enumerate(old):
        e = r["epsilon"]
        truth = 2 * math.atan(e / (2 + e)) / math.pi
        val = x[:, i]
        rows.append(
            {
                "epsilon": e,
                "truth": truth,
                "poisson_mean": val.mean(),
                "poisson_sd": val.std(ddof=1),
                "poisson_zero": int((val == 0).sum()),
                "paired_sd": r["paired_sd"],
                "paired_zero": r["zero_pairs"],
                "mean_radius": x[:, -3].mean(),
                "mean_abs_a2": x[:, -2].mean(),
                "unresolved": x[:, -1].mean(),
                "missing_bound": e / (1 - e) * x[:, -1].mean(),
            }
        )
    return rows


def product_speeds(x, b):
    """Hyperbolic distances in four marked factors, then aggregate across examples."""
    if (b <= 0).any() or not torch.isfinite(x + b).all():
        raise ValueError("invalid upper half-plane coordinate")
    dx = torch.diff(x, dim=1, prepend=x[:, :1])
    db = torch.diff(b, dim=1, prepend=b[:, :1])
    prev = torch.cat((b[:, :1], b[:, :-1]), dim=1)
    d = 2 * torch.asinh(torch.hypot(dx, db) / (2 * torch.sqrt(prev * b)))
    vertical = (b.log() - prev.log()).abs()
    return {
        name: t.mean(-1).cpu().numpy() / 10
        for name, t in (
            ("average", d.mean(-1)),
            ("supremum", d.amax(-1)),
            ("vertical", vertical.amax(-1)),
        )
    }


def features(a, start, device):
    geom = torch.as_tensor(a["geom"], dtype=D, device=device)
    b = geom[..., :4]
    length = b.amin(-1)
    angle = geom[..., 24:28] * math.pi
    if (angle.abs() >= math.pi / 2).any():
        raise ValueError("saturated stored angle")
    a.update(product_speeds(b * angle.tan(), b))
    normal = reconstruct(geom.reshape(-1, 28)).reshape(*b.shape, 2)
    draws = []
    for i in range(len(geom)):
        # Shared bank within a trajectory; 4 normals from the recorded Gram.
        rays = directions(256, 2, 128, 5000000 + start + i, device, D)
        idx, pos, _, _ = walk(normal[i].flatten(0, 1), b[i].flatten(0, 1), rays, 1e-5)
        draws.append(torch.stack(shape(idx, pos, 4)))
    logr, a2, miss = torch.stack(draws, dim=1).reshape(3, *length.shape)
    if not torch.isfinite(logr + a2).all():
        raise ArithmeticError("a cell has no usable exit")
    dist = length.log()
    ratio = logr - dist

    def summary(v):
        delta = torch.diff(v, dim=1, prepend=v[:, :1])
        return torch.stack([v.mean(-1), v.std(-1), delta.abs().mean(-1)], dim=-1)

    a["distance"] = summary(dist).cpu().numpy()
    a["shape"] = torch.cat([summary(ratio), summary(a2)], dim=-1).cpu().numpy()
    return {
        "cells": dist.numel(),
        "missing": float(miss.mean()),
        "ratio_outside": float(((ratio < 0) | (ratio > math.log(2))).double().mean()),
        "coeff_outside": float((a2 > 1).double().mean()),
    }


def fit(x, y):
    x = x.reshape(-1, x.shape[-1])
    m, sd = x.mean(0), x.std(0).clip(1e-7)
    u = (x - m) / sd
    w = np.linalg.solve(
        u.T @ u + 0.01 * len(u) * np.eye(len(m)), u.T @ (y.flatten() - y.mean())
    )
    return m, sd, w, y.mean()


def error(x, y, model):
    m, sd, w, b = model
    return abs((x - m) / sd @ w + b - y)


def proximity(a):
    b = a["geom"][:, 1:-1, :, :4].astype(float)
    return (b.min(-1) / b.mean(-1)).mean(-1)


def compare(device):
    files = json.loads(REG.read_text())["runs"]
    ref = json.loads(MODELS.read_text())["1"]["geometry"]
    dev, audit, detail, summary = [], [], [], []
    strata = []
    names = {
        "base": SETS["geometry"],
        "distance": SETS["geometry"] + " distance",
        "shape": SETS["geometry"] + " distance shape",
        "average": SETS["geometry"] + " average",
        "supremum": SETS["geometry"] + " supremum",
        "vertical": SETS["geometry"] + " vertical",
    }

    def prepare(stage, task):
        key = f"{stage}_{task}_2_4_normal"
        path = R / "records" / (key + ".npz")
        info = files[key]
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha"]:
            raise ValueError(f"record mismatch: {key}")
        start = info["job"][-2]
        a = load(key)
        audit.append(dict(group=key, **features(a, start, device)))
        print(audit[-1], flush=True)
        return a, start

    for task in ("moons", "circles"):
        dev.append(prepare("dev", task)[0])
    cut = np.quantile(np.vstack([proximity(a) for a in dev]), 0.25)
    y = np.vstack([target(a, 1) for a in dev])
    models = {
        k: fit(np.vstack([matrix(a, 1, v) for a in dev]), y) for k, v in names.items()
    }

    def score(task):
        a, start = prepare("test", task)
        y = target(a, 1)
        raw = {k: error(matrix(a, 1, v), y, models[k]) for k, v in names.items()}
        errs = {k: v.mean(1) for k, v in raw.items()}
        np.testing.assert_allclose(
            raw["base"], error(matrix(a, 1, names["base"]), y, ref), atol=1e-8
        )
        near = proximity(a) <= cut
        for label, mask in [("near", near), ("other", ~near)]:
            keep = mask.any(1)
            for name in ("average", "base"):
                diff = raw[name] - raw["supremum"]
                per_seed = (diff * mask).sum(1)[keep] / mask.sum(1)[keep]
                gain, lo, hi = summarize(per_seed, np.random.default_rng(381765))
                strata.append(
                    {
                        "task": task,
                        "subset": label,
                        "cut": cut,
                        "seeds": int(keep.sum()),
                        "windows": int(mask.sum()),
                        "reference": name,
                        "model": "supremum",
                        "gain": gain,
                        "lo": lo,
                        "hi": hi,
                    }
                )
        for i in range(len(y)):
            detail.append(
                dict(task=task, seed=start + i, **{k: v[i] for k, v in errs.items()})
            )
        for left, right in (
            ("base", "distance"),
            ("distance", "shape"),
            ("base", "shape"),
            ("base", "average"),
            ("base", "supremum"),
            ("average", "supremum"),
            ("vertical", "supremum"),
        ):
            gain, lo, hi = summarize(
                errs[left] - errs[right], np.random.default_rng(381761)
            )
            summary.append(
                {
                    "task": task,
                    "reference": left,
                    "model": right,
                    "mae_ref": errs[left].mean(),
                    "mae": errs[right].mean(),
                    "gain": gain,
                    "lo": lo,
                    "hi": hi,
                }
            )

    for task in ("moons", "circles", "mixture"):
        score(task)
    return audit, detail, summary, strata


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)
    start = time.perf_counter()
    controls = wedge(device)
    print(controls[7], flush=True)
    table("poisson_wedge", controls)
    audit, detail, summary, strata = compare(device)
    table("conformal_strata", strata)
    table("conformal_audit", audit)
    table("conformal_seeds", detail)
    table("conformal", summary)
    spec = {
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "seconds": time.perf_counter() - start,
    }
    if device == "cuda":
        spec["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    (R / "conformal_run.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(spec)


if __name__ == "__main__":
    main()
