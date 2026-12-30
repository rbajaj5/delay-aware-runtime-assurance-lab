"""Separate dependence in the forecasts from dependence in the pre-threshold noise."""

import json
import math
import time

import torch

from compare import R, table
from resonance import (
    BOOT,
    DT,
    REVIEW,
    SIGMAS,
    TARGET,
    VOTES,
    WIDTH,
    D,
    N,
    auc_fpr,
    bounds,
    hist_scores,
    outcomes,
    rule,
)
from shared_queues import DEV, TEST, load

RHOS = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
SCENES = ("shared", "four", "outage", "current")
REPEATS = 64
NOISE_SEED = 101501
BOOT_SEED = 101502
LIMIT = len(DEV) * 1024
FIXED = 2


def inputs(a, name):
    old, old_alt, true, true_alt, f, alt, f2, f3, f4 = a.T
    if name == "four":
        reports = torch.stack([f, f2, f3, f4], dim=1)
    elif name == "shared":
        reports = f[:, None]
    elif name == "outage":
        f, alt = old, old_alt
        reports = f[:, None]
    elif name == "current":
        f, alt = true, true_alt
        reports = true[:, None]
    else:
        raise ValueError(name)
    # Only the trigger changes in the four-feed comparison: dispatch uses feed 1.
    return reports + REVIEW - D, torch.stack([f, alt, true, true_alt], dim=1)


def mix(common, private, rho):
    return math.sqrt(rho) * common + math.sqrt(1 - rho) * private


def vote(margins, z, sd):
    a = margins.repeat_interleave(VOTES // margins.shape[1], dim=1)
    return (a[:, None, :] + sd * z > 0).sum(2)


def prob(s, cut, tie):
    # Integrate uniform tie breaking instead of injecting another random draw.
    return ((s > cut).double() + (s == cut).double() * tie).mean(1)


def histogram(s):
    h = torch.zeros((len(s), VOTES + 1), dtype=DT, device=s.device)
    return h.scatter_add_(1, s, torch.ones_like(s, dtype=DT))


def weak_draws(y, seed):
    g = torch.Generator(device=y.device).manual_seed(seed)
    weights = []
    for b in (False, True):
        n = int((y == b).sum())
        idx = torch.randint(n, (BOOT, n), generator=g, device=y.device)
        w = torch.zeros((BOOT, n), device=y.device, dtype=DT)
        weights.append(w.scatter_add_(1, idx, torch.ones_like(idx, dtype=DT)))
    return weights


def boot_auc(s, y, weights):
    h = histogram(s)
    hs = torch.stack([weights[int(b)] @ h[y == b] for b in (False, True)], dim=1)
    return auc_fpr(hs)[0]


def performance(q, yes, no, y):
    end = q * yes + (1 - q) * no
    miss = q * (yes > D) + (1 - q) * (no > D)
    return {
        "tpr": q[y].mean().item(),
        "fpr": q[~y].mean().item(),
        "miss_pct": 100 * miss.mean().item(),
        "jobs_per_1000": N * 1000 / end.mean().item(),
    }, miss


def scorecard(s, raw, y, weak):
    ans = {}
    for label, subset in (("weak", weak), ("all", torch.ones_like(weak))):
        h = hist_scores(s[subset], y[subset], "raw" if raw else "votes")
        auc, tpr = auc_fpr(h)
        ans[label + "_auc"] = auc.item()
        ans[label + "_tpr10"] = tpr.item()
    return ans


def test_scene(name, a, common, private, release_draws, examples):
    margins, x = inputs(a, name)
    m = margins[LIMIT:]
    truth = x[:, 2] + REVIEW > D
    y = truth[LIMIT:]
    weak = m[:, 0].abs() <= WIDTH
    yes = outcomes(
        x[LIMIT:], torch.ones((len(y), 1), device=y.device, dtype=torch.bool)
    ).flatten()
    no = x[LIMIT:, 2] + REVIEW
    weights = weak_draws(y[weak], BOOT_SEED + 1)
    ref = vote(margins, private, 0)
    zero_auc = boot_auc(ref[LIMIT:][weak], y[weak], weights)
    calibrated = rule(ref[:LIMIT], truth[:LIMIT])
    _, zero_miss = performance(prob(ref[LIMIT:], *calibrated), yes, no, y)
    base = vote(margins, private, FIXED)
    locked = rule(base[:LIMIT], truth[:LIMIT])
    summary = []
    for rho in RHOS:
        z = mix(common, private, rho)
        for sd in SIGMAS:
            s = vote(margins, z, sd)
            threshold = rule(s[:LIMIT], truth[:LIMIT])
            u = s[LIMIT:]
            rates, miss = performance(prob(u, *threshold), yes, no, y)
            frozen, _ = performance(prob(u, *locked), yes, no, y)
            majority, _ = performance(prob(u, VOTES // 2, 0), yes, no, y)
            row = {
                "scene": name,
                "rho": rho,
                "sd": sd,
                "weak_n": int(weak.sum()),
                "weak_late": int(y[weak].sum()),
                "cut": threshold[0],
                "tie": threshold[1],
                **scorecard(u, False, y, weak),
                **rates,
                **{"locked_" + k: v for k, v in frozen.items()},
                **{"majority_" + k: v for k, v in majority.items()},
                "unanimous": ((u[weak] == 0) | (u[weak] == VOTES))
                .double()
                .mean()
                .item(),
            }
            summary.append(row)
            if sd == FIXED:
                auc_delta = boot_auc(u[weak], y[weak], weights) - zero_auc
                miss_delta = ((miss - zero_miss)[release_draws].mean(1)) * 100
                row["auc_delta_lo"], row["auc_delta_hi"] = bounds(auc_delta)
                row["miss_delta_lo"], row["miss_delta_hi"] = bounds(miss_delta)
                if name == "shared":
                    idx = int((m[:, 0] + 1).abs().argmin())
                    snapshots = (m[idx, 0] + sd * z[LIMIT + idx, :16] > 0).int()
                    examples.append(
                        {
                            "seed": TEST[idx // 1024],
                            "pair": idx % 1024,
                            "margin": m[idx, 0].item(),
                            "rho": rho,
                            "bits": snapshots.tolist(),
                        }
                    )
    raw = margins.mean(1, keepdim=True)
    raw_cut = rule(raw[:LIMIT], truth[:LIMIT])
    raw_score = raw[LIMIT:]
    controls = []
    for label, q in (
        ("numerical", prob(raw_score, *raw_cut)),
        ("original", (m[:, 0] > 0).double()),
    ):
        rates, _ = performance(q, yes, no, y)
        diagnostic = scorecard(
            raw_score if label == "numerical" else (m[:, :1] > 0).long(),
            label == "numerical",
            y,
            weak,
        )
        controls.append({"scene": name, "arm": label, **diagnostic, **rates})
    return summary, controls


@torch.no_grad()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Use CUDA for this experiment")
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    x = load("cuda")
    g = torch.Generator(device=x.device).manual_seed(NOISE_SEED)
    private = torch.randn(
        (len(x), REPEATS, VOTES), dtype=DT, device=x.device, generator=g
    )
    common = torch.randn((len(x), REPEATS, 1), dtype=DT, device=x.device, generator=g)
    bg = torch.Generator(device=x.device).manual_seed(BOOT_SEED)
    n = len(x) - LIMIT
    draws = torch.randint(n, (BOOT, n), generator=bg, device=x.device)
    result = []
    controls = []
    examples = []
    for name in SCENES:
        rows, refs = test_scene(name, x, common, private, draws, examples)
        result.extend(rows)
        controls.extend(refs)
        print(name, "weak AUC, recall at 10%, calibrated misses %", flush=True)
        for row in [rows[0]] + [r for r in rows if r["sd"] == FIXED]:
            print(
                row["rho"],
                row["sd"],
                *(round(row[k], 4) for k in ("weak_auc", "all_tpr10", "miss_pct")),
                flush=True,
            )
    small = [r.copy() for r in result if r["sd"] == FIXED]
    for r in result:
        for k in list(r):
            if "_delta_" in k:
                del r[k]
    table("correlation_sweep", result)
    table("correlation_primary", small)
    table("correlation_controls", controls)
    torch.cuda.synchronize()
    spec = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "queue_dev_seeds": DEV,
        "queue_test_seeds": TEST,
        "report_offsets": [9000, 9001, 9002, 9003],
        "fixed_sd": FIXED,
        "rho": RHOS,
        "sds": SIGMAS,
        "weak_radius": WIDTH,
        "n_test": n,
        "repeats": REPEATS,
        "votes": VOTES,
        "fpr_target": TARGET,
        "noise_seed": NOISE_SEED,
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_reps": BOOT,
        "alarm_run_s": time.perf_counter() - start,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "examples": examples,
    }
    (R / "correlation_run.json").write_text(
        json.dumps(spec, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
