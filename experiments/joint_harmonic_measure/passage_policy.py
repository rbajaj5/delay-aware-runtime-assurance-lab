"""Pre-release queue assurance with costly review; all offered jobs are served.

Run from this directory with python passage_policy.py. No neural study data needed.
"""

import json
import time

import numpy as np
import torch

from compare import R, table
from passage import DT, SEED, exp_grid, price, solve
from passage_replay import rows

N, BATCH, PAIRS = 512, 64, 1024
SEEDS = {"replay": SEED + N, "fresh": SEED + N + 1000000}
VIS = (0.0, 0.5, 1.0)
DEADLINES = (2000, 2020, 2040)
COSTS = ((1, 2), (0, 0), (3, 6), (5, 10))
P = 0.1
PRIMARY = ("fresh", 0.5, 2020, 1, 2)
ARMS = ("fifo", "old_path", "original", "hold_only", "queue", "always")
BOOT = 4000


def swap_halves(w):
    if w.shape[0] % 2:
        raise ValueError("need two equally sized blocks")
    return w.roll(w.shape[0] // 2, 0)


def observe(old, updated, reports, visibility):
    return torch.where(reports < visibility, updated, old)


def decide(arm, original, old_path, forecast, alternative, deadline, review, hold):
    """No actual execution times in this interface. Alternative only used on a hold."""
    off = torch.zeros_like(original, dtype=torch.bool)
    if arm == "fifo":
        return off, off
    trigger = {
        "old_path": old_path,
        "original": original,
        "hold_only": forecast,
        "queue": forecast,
        "always": forecast,
    }[arm]
    held = ~off if arm == "always" else trigger + review > deadline
    swap = held & (alternative < forecast) if arm != "hold_only" else off
    return held, swap


def execute(arm, held, swap, actual, alt_actual, review, hold):
    cost = (review if arm != "fifo" else 0) + hold * held.to(DT)
    return torch.where(swap, alt_actual, actual) + cost


def stats(base, finish, held, swap, d, draws):
    # Each resampled row retains both arms. Throughput = total jobs / total time.
    saved = (base > d) & (finish <= d)
    harmed = (base <= d) & (finish > d)
    net = saved.astype(float) - harmed

    def bounds(vals):
        return np.quantile(vals, [0.025, 0.975]).tolist()

    def pct_change(a, b):
        return 100 * (a / b - 1)

    lo, hi = bounds(100 * net[draws].mean(1))
    tlo, thi = bounds(pct_change(base[draws].mean(1), finish[draws].mean(1)))
    return {
        "n": len(base),
        "misses": int((finish > d).sum()),
        "miss_pct": 100 * (finish > d).mean(),
        "held": int(held.sum()),
        "swapped": int(swap.sum()),
        "saved": int(saved.sum()),
        "harmed": int(harmed.sum()),
        "net_pp": 100 * net.mean(),
        "net_lo": lo,
        "net_hi": hi,
        "mean_finish": finish.mean(),
        "jobs_per_1000": N * 1000 / finish.mean(),
        "throughput_pct": pct_change(base.mean(), finish.mean()),
        "throughput_lo": tlo,
        "throughput_hi": thi,
        "mean_late": np.maximum(0, finish - d).mean(),
        "p95_finish": np.quantile(finish, 0.95),
    }


def batches(cohort):
    g = torch.Generator(device="cuda").manual_seed(SEEDS[cohort])
    report_rng = torch.Generator(device="cuda").manual_seed(SEEDS[cohort] + 9000)
    retained = rows() if cohort == "replay" else None
    for offset in range(0, PAIRS, BATCH):
        a = exp_grid(N, BATCH, g)
        b = exp_grid(N, BATCH, g)
        changed = torch.rand(a.shape, device="cuda", dtype=DT, generator=g) < P
        reports = torch.rand(a.shape, device="cuda", dtype=DT, generator=report_rng)
        w = torch.where(changed, b, a)
        original, path = solve(a)
        actual, updated_path = solve(w)
        if retained is not None:
            test = torch.stack(
                (
                    original,
                    actual,
                    price(w, path),
                    (path == updated_path).double().mean(0),
                ),
                1,
            )
            np.testing.assert_allclose(
                test.cpu().numpy(),
                retained[offset : offset + BATCH],
                atol=1e-8,
                rtol=1e-11,
            )
        alt_actual = solve(swap_halves(w), False)
        for vis in VIS:
            seen = observe(a, w, reports, vis)
            old_path = price(seen, path)
            forecast = (
                original if vis == 0 else actual if vis == 1 else solve(seen, False)
            )
            alternative = alt_actual if vis == 1 else solve(swap_halves(seen), False)
            if not torch.all(old_path <= forecast + 1e-8):
                raise AssertionError("path cost cannot exceed maximum")
            yield (
                vis,
                torch.stack(
                    [original, old_path, forecast, alternative, actual, alt_actual], 1
                ),
            )
        if offset % 256 == 0:
            print(cohort, offset + BATCH, flush=True)


@torch.no_grad()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required to reproduce the paired simulation")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    results = []
    cases = []
    rng = np.random.default_rng(73191)
    for cohort in SEEDS:
        buffers = {v: [] for v in VIS}
        for vis, b in batches(cohort):
            buffers[vis].append(b)
        draws = rng.integers(0, PAIRS, (BOOT, PAIRS), dtype=np.int32)
        for vis in VIS:
            batch = torch.cat(buffers[vis])
            orig, path, f, alt, actual, alternate = batch.T
            array = batch.cpu().numpy()
            detail = [
                dict(
                    cohort=cohort,
                    visible=vis,
                    pair=i,
                    **dict(
                        zip(
                            (
                                "original",
                                "old_path",
                                "forecast",
                                "alternative",
                                "actual",
                                "alt_actual",
                            ),
                            row,
                            strict=True,
                        )
                    ),
                )
                for i, row in enumerate(array)
            ]
            for d in DEADLINES:
                for review, hold in COSTS:
                    if (review, hold) != COSTS[0] and d != 2020:
                        continue
                    for arm in ARMS:
                        pause, switch = decide(arm, orig, path, f, alt, d, review, hold)
                        finish = execute(
                            arm, pause, switch, actual, alternate, review, hold
                        )
                        outputs = torch.stack([finish, pause, switch], 1).cpu().numpy()
                        end, wait, swap = outputs.T
                        row = dict(
                            cohort=cohort,
                            visible=vis,
                            deadline=d,
                            review=review,
                            hold=hold,
                            arm=arm,
                            **stats(array[:, 4], end, wait, swap, d, draws),
                        )
                        results.append(row)
                        if d == 2020 and (review, hold) == COSTS[0]:
                            for r, (v, h, s) in zip(detail, outputs, strict=True):
                                r[arm + "_finish"] = v
                                r[arm + "_held"] = int(h)
                                r[arm + "_swap"] = int(s)
                            print(
                                cohort,
                                vis,
                                arm,
                                row["misses"],
                                row["saved"],
                                row["harmed"],
                                round(row["throughput_pct"], 3),
                                flush=True,
                            )
            cases.extend(detail)
    torch.cuda.synchronize()
    spec = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "seconds_including_bootstrap": time.perf_counter() - start,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "service_seeds": SEEDS,
        "report_seed_offset": 9000,
        "bootstrap_seed": 73191,
        "bootstrap_draws": BOOT,
        "n": N,
        "pairs": PAIRS,
        "batch": BATCH,
        "p": P,
        "visibility": VIS,
        "deadlines": DEADLINES,
        "review_hold": COSTS,
        "primary": PRIMARY,
        "service": "unit exponential",
        "dtype": str(DT),
    }
    table("policy_pairs", cases)
    table("policy_summary", results)
    main_pairs = [r for r in cases if (r["cohort"], r["visible"]) == PRIMARY[:2]]

    # Contrast against schedulers with the same fallback, not just the FIFO null.
    def ends(arm):
        return np.array([r[arm + "_finish"] for r in main_pairs])

    paired_draws = np.random.default_rng(324).integers(0, PAIRS, (BOOT, PAIRS))
    extra = []
    for comparator in ("original", "always"):
        diff = (
            (ends(comparator) > PRIMARY[2]).astype(float) - (ends("queue") > PRIMARY[2])
        ) * 100
        lo, hi = np.quantile(diff[paired_draws].mean(1), [0.025, 0.975])
        extra.append(
            {"comparator": comparator, "net_pp": diff.mean(), "lo": lo, "hi": hi}
        )
    table("policy_contrasts", extra)
    (R / "policy_run.json").write_text(
        json.dumps(spec, indent=2) + "\n", encoding="utf-8"
    )
    print(spec, flush=True)


if __name__ == "__main__":
    main()
