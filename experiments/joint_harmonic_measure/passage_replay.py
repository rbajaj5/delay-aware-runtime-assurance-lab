"""Recover the illustrative CUDA pair; check it against the released batch and a FIFO oracle."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from passage import DT, SEED, exp_grid, price, solve

ROOT = Path("results")
TRACE = ROOT / "passage_replay.json"


def rows():
    with (ROOT / "passage_pairs.csv").open() as f:
        data = [
            r for r in csv.DictReader(f) if int(r["n"]) == 512 and float(r["p"]) == 0.1
        ]
    assert [int(r["pair"]) for r in data] == list(range(1024))
    return np.array(
        [
            [float(r[k]) for k in ("base", "new", "old_path_repriced", "overlap")]
            for r in data
        ]
    )


def metrics(data):
    t, u, v, s = data.T
    return np.column_stack([abs(u / t - 1), 1 - v / u, 1 - s])


def example(data):
    y = metrics(data)
    return int(np.argmin(np.sum(((y - y.mean(0)) / y.std(0)) ** 2, axis=1)))


def fifo(a):
    times = np.zeros(np.add(a.shape, 1))
    for i, j in np.ndindex(a.shape):
        times[i + 1, j + 1] = a[i, j] + max(times[i, j + 1], times[i + 1, j])
    i, j = a.shape
    reverse = []
    while i and j:
        reverse.append(i - 1)
        if times[i - 1, j] >= times[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return times[1:, 1:], reverse[::-1]


def verify(t):
    data = rows()
    assert t["pair"] == example(data)
    a, b = np.array(t["paths"])
    assert np.all(np.isin(np.diff([a, b]), [0, 1]))
    assert len(a) == 1023 and np.array_equal(
        [a[0], b[0], a[-1], b[-1]], [0, 0, 511, 511]
    )
    np.testing.assert_allclose(
        [*np.sum(t["costs"], axis=1), np.mean(a == b)],
        data[t["pair"]],
        atol=1e-8,
        rtol=1e-11,
    )
    assert t["costs"][0][:8] == [
        t["corner"][i][k - i] for k, i in enumerate(t["paths"][0][:8])
    ]
    assert len(t["changed"]) == 512**2 and set(t["changed"]) == {"0", "1"}


@torch.no_grad()
def main():
    n, batch = 512, 64
    data = rows()
    pair = example(data)
    g = torch.Generator(device="cuda").manual_seed(SEED + n)
    for _ in range(pair // batch + 1):
        w = exp_grid(n, batch, g)
        fresh = exp_grid(n, batch, g)
        change = torch.rand(w.shape, generator=g, device="cuda", dtype=DT) < 0.1
    v = torch.where(change, fresh, w)
    score, a = solve(w)
    after, b = solve(v)
    outcome = torch.stack((score, after, price(v, a), (a == b).double().mean(0)), 1)
    off = pair // batch * batch
    np.testing.assert_allclose(
        outcome.cpu().numpy(), data[off : off + batch], rtol=1e-11, atol=1e-8
    )
    j = pair % batch
    paths = [s[:, j].tolist() for s in (a, b)]
    for matrix, path in zip([w, v], paths, strict=True):
        assert fifo(matrix[:, :, j].cpu().numpy())[1] == path
    costs = [
        matrix[p, np.arange(1023) - p, j].tolist()
        for matrix, p in [(w, paths[0]), (v, paths[1]), (v, paths[0])]
    ]
    trace = {
        "pair": pair,
        "paths": paths,
        "costs": costs,
        "corner": w[:8, :8, j].tolist(),
        "changed": "".join(map(str, change[:, :, j].int().flatten().tolist())),
    }
    verify(trace)
    TRACE.write_text(json.dumps(trace, separators=(",", ":")) + "\n", encoding="utf-8")
    print(
        "pair",
        pair,
        "shared",
        sum(a == b)[j].item(),
        "resampled",
        trace["changed"].count("1"),
    )
    print(
        "First ten original steps",
        paths[0][:10],
        "max offset",
        np.max(abs(2 * np.array(paths) - np.arange(1023))),
    )
    print("finish, original; updated; old chain under update", np.sum(costs, axis=1))


if __name__ == "__main__":
    main()
