"""Finite exponential tandem queues. Run separately from the frozen learning study."""

import json
import time

import numpy as np
import torch

from compare import R, summarize, table

SEED = 381210
SIZES = (32, 128, 512)
N_PAIRS = 1024
SLAB_GRID = 64
SLAB_PAIRS = 8192
DT = torch.float64


def solve(w, trace=True):
    """w[i,j,b] is service time. Process antidiagonals; prefer i-1 at an interior tie."""
    n, m, batch = w.shape
    if n != m or n < 1:
        raise ValueError("need a square queue grid")
    rev = w.flip(1)
    parent = torch.empty_like(w, dtype=torch.bool) if trace else None
    prev = w.new_full((n + 2, batch), -torch.inf)
    cur = prev.clone()
    prev[1] = 0
    for k in range(2 * n - 1):
        lo, hi = max(0, k - n + 1), min(n, k + 1)
        up, left = prev[lo:hi], prev[lo + 1 : hi + 1]
        values = rev.diagonal(n - 1 - k, 0, 1).T
        cur[lo + 1 : hi + 1] = values + torch.maximum(up, left)
        if trace:
            parent.diagonal(n - 1 - k, 0, 1).T.copy_(up >= left)
        cur[hi + 1] = -torch.inf
        prev, cur = cur, prev
    score = prev[n].clone()
    if not trace:
        return score
    lane = torch.arange(batch, device=w.device)
    i = torch.full_like(lane, n - 1)
    path = torch.empty((2 * n - 1, batch), device=w.device, dtype=torch.long)
    for k in range(2 * n - 2, -1, -1):
        path[k] = i
        i = i - parent[i, n - 1 - k + i, lane].long()
    return score, path


def price(w, path):
    k = torch.arange(len(path), device=w.device)[:, None]
    return w[path, k - path, torch.arange(w.shape[2], device=w.device)].sum(0)


def exp_grid(n, batch, g):
    return torch.empty((n, n, batch), device=g.device, dtype=DT).exponential_(
        generator=g
    )


def resample(n, device, pairs=N_PAIRS):
    """Common uniforms give nested resampling sets. Old and new marginal laws coincide."""
    g = torch.Generator(device=device).manual_seed(SEED + n)
    batch = min(1024, 2**24 // (n * n))
    ps = [0.0, 0.01, 0.05, 0.1, n ** (-1 / 3), 0.5, 1.0]
    raw = []
    for start in range(0, pairs, batch):
        a = exp_grid(n, min(batch, pairs - start), g)
        b = exp_grid(n, a.shape[2], g)
        u = torch.rand(a.shape, generator=g, device=device, dtype=DT)
        t, path = solve(a)
        total = a.sum((0, 1))
        block = []
        for p in ps:
            w = torch.where(u < p, b, a)
            new, route = solve(w)
            old_price = price(w, path)
            overlap = (path == route).double().mean(0)
            block.append(torch.stack((t, new, old_price, overlap, total), dim=1))
        raw.append(torch.stack(block).cpu().numpy())
    data = np.concatenate(raw, axis=1)
    rng = np.random.default_rng(SEED + n)
    rows, detail = [], []
    for p, sample in zip(ps, data):
        t, new, old, overlap, total = sample.T
        miss = (new - old) / new
        change = abs(new - t) / t
        if miss.min() < -1e-10 or (not p and not np.all(overlap == 1)):
            raise AssertionError("trace does not maximize the service sum")
        row = {
            "n": n,
            "p": p,
            "pairs": pairs,
            "corr": np.corrcoef(t, new)[0, 1],
            "mean_time": t.mean(),
            "var_time": t.var(ddof=1),
        }
        for key, vals in (
            ("overlap", overlap),
            ("relative_change", change),
            ("missed_fraction", miss),
            ("less_half_shared", overlap < 0.5),
        ):
            for suffix, value in zip(("", "_lo", "_hi"), summarize(vals, rng)):
                row[key + suffix] = value
        rows.append(row)
        detail.extend(
            {
                "n": n,
                "p": p,
                "pair": i,
                "base": v[0],
                "new": v[1],
                "old_path_repriced": v[2],
                "overlap": v[3],
                "work": v[4],
            }
            for i, v in enumerate(sample)
        )
    return rows, detail, workload(n, data[0, :, 0], data[0, :, 4])


def workload(n, t, total):
    # E[T | sum W] = E[T] sum W / n^2 for independent unit exponentials.
    def share(v):
        return v.mean(-1) ** 2 / (n * n * v.var(axis=-1, ddof=1))

    rng = np.random.default_rng(SEED + n + 780)
    lo, hi = np.quantile(
        share(t[rng.integers(len(t), size=(4000, len(t)))]), [0.025, 0.975]
    )
    return {
        "n": n,
        "pairs": len(t),
        "implied_share": share(t),
        "lo": lo,
        "hi": hi,
        "sample_corr_squared": np.corrcoef(t, total)[0, 1] ** 2,
    }


def block_ids(n, k, device="cpu"):
    ix = torch.arange(n, device=device)
    return (ix[:, None] + ix[None, :]) * k // (2 * n - 1)


def projection(x):
    """Pairs x blocks x replicas; each replica pair shares only the named block."""
    v = x - x.mean(axis=0)
    return (v[..., 0] * v[..., 1]).mean(0).sum() / np.square(v).mean()


def projection_ci(x, rng):
    vals = []
    for _ in range(20):
        z = x[rng.integers(0, len(x), size=(50, len(x)))]
        v = z - z.mean(axis=1, keepdims=True)
        vals.extend(
            (v[..., 0] * v[..., 1]).mean(1).sum(1) / np.square(v).mean((1, 2, 3))
        )
    return [projection(x), *np.quantile(vals, [0.025, 0.975])]


def block_test(device, n=SLAB_GRID, pairs=SLAB_PAIRS):
    """Pick-freeze. Independent pairs across blocks. Fixed path is an additive control."""
    rows = []
    for k in (1, 2, 4, 8, 16):
        g = torch.Generator(device=device).manual_seed(SEED + 1000 + k)
        blocks = block_ids(n, k, device)
        obs = []
        for start in range(0, pairs, 4096 // k):
            count = min(pairs - start, 4096 // k) * k
            a, b = exp_grid(n, count, g), exp_grid(n, count, g)
            j = torch.arange(count, device=device) % k
            b = torch.where(blocks[..., None] == j, a, b)

            def outcomes(w):
                fixed = w[0].sum(0) + w[1:, -1].sum(0)
                return torch.stack((solve(w, False), fixed), dim=-1)

            obs.append(
                torch.stack([outcomes(a), outcomes(b)], dim=1)
                .reshape(-1, k, 2, 2)
                .cpu()
                .numpy()
            )
        samples = np.concatenate(obs)
        for i, name in enumerate(("last passage", "fixed path")):
            val, low, high = projection_ci(
                samples[..., i], np.random.default_rng(SEED + k)
            )
            rows.append(
                {
                    "n": n,
                    "blocks": k,
                    "pairs_per_block": pairs,
                    "statistic": name,
                    "additive_share": val,
                    "lo": low,
                    "hi": high,
                }
            )
    return rows


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)
    start = time.perf_counter()
    rows, details, totals = [], [], []
    for n in SIZES:
        r, d, work = resample(n, device)
        rows.extend(r)
        details.extend(d)
        totals.append(work)
        print(n, round(time.perf_counter() - start, 2), flush=True)
    table("passage", rows)
    table("passage_pairs", details)
    table("passage_work", totals)
    table("passage_blocks", block_test(device))
    spec = {
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "seed": SEED,
        "dtype": str(DT),
        "sizes": SIZES,
        "pairs": N_PAIRS,
        "slab_n": SLAB_GRID,
        "pairs_per_slab": SLAB_PAIRS,
        "seconds": time.perf_counter() - start,
    }
    if device == "cuda":
        spec["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    (R / "passage_run.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(spec)


if __name__ == "__main__":
    main()
