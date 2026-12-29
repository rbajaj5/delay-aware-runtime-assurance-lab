"""Queue-aware monitoring for short circular arcs containing 3, 4 or 8 drones."""

import argparse
import csv
import json
import sys
from itertools import combinations
from time import perf_counter

import numpy as np
import torch

import scale as s

K = (3, 4, 8)
ALARM = 1.70
LIMIT = 1.60
ARMS = ("current", "queue", "blocks", "pair_only", "no_halo")
MODULE = sys.modules[__name__]


def spans(x):
    """Physical score, independent of forecast slot order. Returns metres."""
    n = x.shape[-1]
    length = n * s.STEP
    a = ((x + s.STEP * torch.arange(n, device=x.device)) % length).sort(-1).values
    ring = torch.cat((a, a[..., : max(K) - 1] + length), -1)
    return torch.stack([(ring[..., k - 1 : k - 1 + n] - a).amin(-1) for k in K], -1)


def metrics(initial, h, worst):
    per_tick = h[..., : len(K)]
    low = torch.minimum(initial, per_tick.amin(0))
    bound = low.new_tensor([(k - 1) * LIMIT for k in K])
    fail = (low < bound).any(-1)
    return dict(
        crowded=fail.long(),
        group_only=(fail & (worst >= s.old.LIMIT)).long(),
        group_ticks=(per_tick < bound).any(-1).sum(0),
        extra_alarms=h[..., -1].sum(0).long(),
        **{f"span{k}": low[..., j] for j, k in enumerate(K)},
    )


def full(ahead):
    pair = s.STEP + ahead.roll(-1, -1) - ahead
    first = pair.amin(-1) - s.old.HEADROOM
    x = ahead[:2]
    ref = first[:2]
    for k in K:
        span = s.STEP + (x.roll(1 - k, -1) - x) / (k - 1)
        ref = torch.minimum(ref, span.amin(-1) - ALARM)
    return ref, first


def block_reports(x, width):
    z = x.unflatten(-1, (-1, width))
    ext = torch.cat((z, z[..., : max(K) - 1].roll(-1, -2)), -1)
    sent = []
    for k in (2, *K):
        gap = s.STEP + (ext[..., k - 1 : k - 1 + width] - z) / (k - 1)
        threshold = s.old.HEADROOM if k == 2 else ALARM
        sent.append(gap - threshold)
    return sent


def slack(ahead, width):
    """Fixed design slots. A single scalar per block controls a fleet-wide latch."""
    ref, first = full(ahead)
    # Both the full block implementation and a deliberately truncated variant.
    gaps = block_reports(ahead[[2, 4]], width)
    sent = [
        torch.stack((g[0].amin(-1), g[1, ..., : width - k + 1].amin(-1)))
        for k, g in zip((2, *K), gaps)
    ]
    reports = torch.stack(sent).amin(0)
    blocks, missing = reports.amin(-1)
    return torch.stack((*ref, blocks, first[3], missing)), first < 0


def test():
    # Enumerate every unordered tuple on small rings, including non-slot order and wrap.
    rng = np.random.default_rng(509)
    for n in (10, 12, 16):
        pos = rng.uniform(0, n * s.STEP, (6, n))
        pos[0, :3] = [n * s.STEP - 0.25, 0, 0.5]
        actual = spans(torch.from_numpy(pos - np.arange(n) * s.STEP)).numpy()
        for i, k in enumerate(K):
            pts = np.sort(pos[:, list(combinations(range(n), k))], axis=-1)
            gaps = np.diff(pts, axis=-1, append=pts[..., :1] + n * s.STEP)
            np.testing.assert_allclose(
                actual[:, i], n * s.STEP - gaps.max((-2, -1)), atol=1e-10
            )
    x = torch.zeros((5, 2, 64), dtype=torch.float64)
    for i, mid in enumerate((0, 32)):
        x[:, i, mid - 1] = 0.5
        x[:, i, mid + 1] = -0.5
    margin, pair = slack(x, 32)
    assert (margin[:3] < 0).all() and (margin[3:] > 0).all() and not pair.any()
    assert (spans(x)[..., 0] < 2 * LIMIT).all() and (s.spacing(x) > s.old.LIMIT).all()
    print("Exhaustive subset checks and both boundary witnesses passed.", flush=True)


def run(device, check):
    test()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rows = []
    logs = []
    with np.load(s.HERE / "episodes.npz") as source:
        for a, n in enumerate(s.SIZES):
            for b, f in enumerate(s.DRIVES):
                for c, lag in enumerate(s.LAGS):
                    res, err, _ = s.simulate(n, s.SEEDS, lag, f, device, groups=MODULE)
                    data = {k: v.cpu().numpy() for k, v in res.items()}
                    for key in (
                        "violation",
                        "minimum",
                        "backup",
                        "unsafe",
                        "triggers",
                        "rms",
                    ):
                        np.testing.assert_allclose(
                            data[key][3], source[key][a, b, c, 1], atol=1e-7, rtol=1e-7
                        )
                    data["error"] = err.cpu().numpy()
                    assert data["error"].max() < 1e-7
                    for key, v in data.items():
                        if key != "error":
                            np.testing.assert_allclose(v[1], v[2], atol=1e-7, rtol=1e-7)
                            if lag == 0:
                                np.testing.assert_allclose(
                                    v[0], v[1], atol=1e-7, rtol=1e-7
                                )
                    logs.append(data)
                    for j, name in enumerate(ARMS):
                        row = {
                            "n": n,
                            "wind": f,
                            "lag": lag,
                            "arm": name,
                            "seeds": len(s.SEEDS),
                        }
                        for key in (
                            "violation",
                            "crowded",
                            "group_only",
                            "group_ticks",
                            "backup",
                            "extra_alarms",
                            "alarm_diff",
                            "backup_diff",
                        ):
                            row[key] = int(data[key][j].sum())
                        for k in K:
                            row[f"crowded{k}"] = int(
                                (data[f"span{k}"][j] < LIMIT * (k - 1)).sum()
                            )
                        for key in ("violation", "crowded"):
                            row[key + "_saved_vs_pairs"] = int(
                                (data[key][j] < data[key][3]).sum()
                            )
                            row[key + "_lost_vs_pairs"] = int(
                                (data[key][j] > data[key][3]).sum()
                            )
                        rows.append(row)
                    print(
                        n,
                        f,
                        lag,
                        "pair",
                        data["violation"].sum(1),
                        "groups",
                        data["crowded"].sum(1),
                        flush=True,
                    )
    dims = (len(s.SIZES), len(s.DRIVES), len(s.LAGS))
    arrays = {
        key: np.stack([d[key] for d in logs]).reshape(*dims, *logs[0][key].shape)
        for key in logs[0]
    }
    stats = {
        "seconds": perf_counter() - start,
        "device": device,
        "torch": torch.__version__,
        "k": K,
        "arms": ARMS,
        "scores_m": [LIMIT * (k - 1) for k in K],
        "alarm_m_per_interval": ALARM,
        "shared_design": "settings.json",
        "max_errors": arrays["error"].reshape(-1, 5).max(0).tolist(),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }
    print(stats)
    if check:
        with np.load(s.HERE / "groups.npz") as ref:
            for key, v in arrays.items():
                np.testing.assert_allclose(v, ref[key], atol=1e-7, rtol=1e-7)
        return
    np.savez_compressed(s.HERE / "groups.npz", **arrays)
    (s.HERE / "groups.json").write_text(json.dumps(stats, indent=2) + "\n")
    with (s.HERE / "groups.csv").open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    run(args.device, args.check)
