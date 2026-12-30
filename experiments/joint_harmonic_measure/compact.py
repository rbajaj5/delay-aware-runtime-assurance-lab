"""Exploratory: swap in a four-number deterministic summary after primary evaluation."""

import json

import numpy as np
import torch

from compare import DET, MODELS, load, matrix, summarize, table, target
from exit_law import directions, law, rectangle, walk


def encode(p, label):
    rng = np.random.default_rng(9304)
    proj = rng.normal(size=(4, 32)) / 2
    f = np.cos(2 * (p @ proj) + rng.uniform(0, 2 * np.pi, 32))
    return np.concatenate(
        [f.mean(2), (f * (2 * label.astype(float) - 1)[..., None]).mean(2)], 2
    )


def soft(a):
    b = a["geom"][..., :4].astype(float)
    u = np.exp(-b / b.mean(-1, keepdims=True))
    a["soft"] = encode(u / u.sum(-1, keepdims=True), a["label"])
    return matrix(a, 1, DET + " soft")


def cross_info(a):
    # Held-out classifier information (log score), conditional on coarse angle.
    # Each held-out example receives its own prediction from the other 15.
    p = a["prob"].astype(float)
    y = a["label"].astype(float)
    tag = (a["geom"][..., -4:].mean(-1) > 0).astype(float)

    def H(group):
        same = (group[..., None] == group[..., None, :]).astype(float)
        same *= 1 - np.eye(16)
        label = (2 * y - 1)[..., None]
        total = same @ p
        correct = (total + label * (same @ (label * p))) / 2
        return (p * np.log((correct + 0.5) / (total + 1))).sum(-1).mean(-1)

    def nofacet(group):
        same = (group[..., None] == group[..., None, :]).astype(float)
        same *= 1 - np.eye(16)
        hit = y[..., None] == y[..., None, :]
        return np.log(((same * hit).sum(-1) + 0.5) / (same.sum(-1) + 1)).mean(-1)

    return [(H(g) - nofacet(g)).mean(0) for g in [tag * 0, tag]]


def forecast():
    rng = np.random.default_rng(3398)
    dev = [load(f"dev_{task}_2_4_normal") for task in ["moons", "circles"]]
    x = np.vstack([soft(a) for a in dev])
    x = x.reshape(-1, x.shape[-1])
    y = np.vstack([target(a, 1) for a in dev]).ravel()
    center = x.mean(0)
    sd = x.std(0).clip(1e-7)
    u = (x - center) / sd
    w = np.linalg.solve(u.T @ u + 0.01 * len(u) * np.eye(len(sd)), u.T @ (y - y.mean()))
    f = json.loads(MODELS.read_text())["1"]
    rows = []
    info = []
    for task in ["moons", "circles", "mixture"]:
        a = load(f"test_{task}_2_4_normal")
        np.testing.assert_allclose(
            a["exit"], encode(a["prob"].astype(float), a["label"])
        )
        x = soft(a)
        pred = (x - center) / sd @ w + y.mean()
        ref = abs(pred - target(a, 1)).mean(1)
        mu, sigma, b, inter = f["matched"]
        candidate = (matrix(a, 1, DET + " exit") - mu) / sigma @ b + inter
        e = abs(candidate - target(a, 1)).mean(1)
        gain, lo, hi = summarize(ref - e, rng)
        rows.append(
            dict(task=task, soft=ref.mean(), exits=e.mean(), gain=gain, lo=lo, hi=hi)
        )
        mi, cmi = cross_info(a)
        info.extend(
            dict(task=task, step=10 * j, side=mi[j], conditional=cmi[j])
            for j in range(13)
        )
    table("compact", rows)
    table("held_out_info", info)


def variance():
    # Unchanged and perturbed geometry under matched vs independent paths.
    n = torch.tensor(
        [[[1.0, 0], [-1, 0], [0, 1], [0, -1]]], device="cuda", dtype=torch.float64
    )
    b = n.new_tensor([[0.6, 1.4, 1, 1], [0.59, 1.41, 1, 1], [0.6, 1.4, 1, 1]])
    rows = []
    for k in range(64):
        u = directions(2 * 4096, 2, 120, 91045 + k, n.device, n.dtype)
        q = torch.stack([u[:, :4096], u[:, :4096], u[:, 4096:]], 1)
        f = law(walk(n.expand(3, -1, -1), b, q)[0], 4)[:, 0].cpu().numpy()
        rows.append(
            dict(
                rep=k,
                exact=rectangle(0.41)[0] - rectangle()[0],
                paired=f[1] - f[0],
                independent=f[1] - f[2],
            )
        )
    table("coupling", rows)


if __name__ == "__main__":
    forecast()
    variance()
