"""Noise before a queue deadline threshold. Run from this directory on CUDA."""

import csv
import json
import time

import torch

from compare import R, table
from passage import DT, exp_grid, solve
from passage_policy import BATCH, PRIMARY, N, P, execute, observe, swap_halves

_, VIS, D, REVIEW, HOLD = PRIMARY
SEEDS = (510003, 520003, 530003, 540003)
SIGMAS = (0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)
WIDTH, REPS, VOTES = 5, 16, 32
TARGET = 0.10
BOOT = 3000
SENSOR = (610003, 620003)
COLS = ("forecast", "alternative", "actual", "alt_actual")


def calibration():
    with (R / "policy_pairs.csv").open() as f:
        a = [
            [float(r[k]) for k in COLS]
            for r in csv.DictReader(f)
            if float(r["visible"]) == VIS
        ]
    assert len(a) == 2048
    return torch.tensor(a, device="cuda", dtype=DT)


def fresh(seeds=SEEDS):
    # New service and observation streams. All methods see these same potential outcomes.
    buf = []
    for seed in seeds:
        g = torch.Generator(device="cuda").manual_seed(seed)
        r = torch.Generator(device="cuda").manual_seed(seed + 9000)
        for _ in range(1024 // BATCH):
            old = exp_grid(N, BATCH, g)
            b = exp_grid(N, BATCH, g)
            w = torch.where(
                torch.rand(old.shape, device="cuda", dtype=DT, generator=g) < P, b, old
            )
            f = observe(
                old, w, torch.rand(old.shape, device="cuda", dtype=DT, generator=r), VIS
            )
            buf.append(
                torch.stack(
                    [
                        solve(grid, False)
                        for grid in (f, swap_halves(f), w, swap_halves(w))
                    ],
                    1,
                )
            )
        torch.cuda.synchronize()
        print("Completed queue stream", seed, flush=True)
    return torch.cat(buf)


def signals(x, seed):
    g = torch.Generator(device=x.device).manual_seed(seed)
    z = torch.randn((len(x), REPS, VOTES), generator=g, device=x.device, dtype=DT)
    tie = torch.rand(z.shape[:2], generator=g, device=x.device, dtype=DT)
    margin = x[:, 0] + REVIEW - D
    late = x[:, 2] + REVIEW > D
    return margin, late, z, tie


def score(margin, z, kind, sigma):
    if kind == "raw":
        return margin[:, None].expand(-1, REPS)
    if kind == "staggered":
        # Deterministic comparators at midpoints spanning the weak band.
        cuts = (
            torch.arange(VOTES, device=z.device, dtype=DT) + 0.5
        ) * 2 * WIDTH / VOTES - WIDTH
        return (margin[:, None] > cuts).sum(1, keepdim=True).expand(-1, REPS)
    bit = margin[:, None, None] + sigma * z > 0
    if kind == "single":
        return bit[:, :, 0].long()
    return bit.sum(2)


def auc_fpr(hist):
    # Rows [negative,positive], last dimension in ascending score order.
    neg, pos = hist.double().unbind(-2)
    neg = neg / neg.sum(-1, keepdim=True)
    pos = pos / pos.sum(-1, keepdim=True)
    auc = (pos * (neg.cumsum(-1) - neg / 2)).sum(-1)
    higher = neg.flip(-1).cumsum(-1).flip(-1) - neg
    fraction = ((TARGET - higher) / neg.clamp_min(1e-14)).clamp(0, 1)
    return auc, (pos * fraction).sum(-1)


def hist_scores(s, y, kind):
    if kind == "raw":
        _, s = torch.unique(s, sorted=True, return_inverse=True)
        bins = int(s.max().item()) + 1
    else:
        bins = VOTES + 1
    return torch.bincount(
        (s + bins * y[:, None]).flatten(), minlength=2 * bins
    ).reshape(2, bins)


def roc(s, y, margin, kind):
    out = {}
    for title, g in [
        ("all", margin.isfinite()),
        ("weak", margin.abs() <= WIDTH),
        ("below", (margin >= -WIDTH) & (margin <= 0)),
    ]:
        a, t = auc_fpr(hist_scores(s[g], y[g], kind))
        out[title + "_auc"] = a.item()
        out[title + "_tpr10"] = t.item()
    return out


def rule(s, y):
    # Allow fractional ties so the development FPR target is identical, in expectation.
    b = s[~y].flatten().double()
    t = b.sort(descending=True).values[int(TARGET * len(b))]
    p = ((TARGET * len(b) - (b > t).sum()) / (b == t).sum()).clamp(0, 1)
    return t.item(), p.item()


def monitor(s, tie, cut, prob):
    return (s > cut) | ((s == cut) & (tie < prob))


def outcomes(x, alarm):
    f, b, w, v = x.T
    swap = alarm & (b < f)[:, None]
    return execute("queue", alarm, swap, w[:, None], v[:, None], REVIEW, HOLD)


def report(x, alarm, y):
    end = outcomes(x, alarm)
    late = (end > D).double().mean(1)
    return {
        "tpr": alarm[y].double().mean().item(),
        "fpr": alarm[~y].double().mean().item(),
        "holds": alarm.double().sum(0).mean().item(),
        "misses": late.sum().item(),
        "miss_pct": 100 * late.mean().item(),
        "jobs_per_1000": N * 1000 / end.mean().item(),
    }, end


def methods():
    return [("raw", 0), ("staggered", 0)] + [
        (k, s) for k in ("single", "votes") for s in SIGMAS
    ]


def calibrate():
    x = calibration()
    m, y, z, _tie = signals(x, SENSOR[0])
    fitted = {}
    for k, s in methods():
        a = score(m, z, k, s)
        fitted[k, s] = (rule(a, y), roc(a, y, m, k)["weak_auc"])
    best = max(SIGMAS, key=lambda s: fitted["votes", s][1])
    return fitted, best


def bounds(x):
    return torch.quantile(
        x, torch.tensor([0.025, 0.975], dtype=DT, device=x.device)
    ).tolist()


def contrasts(chosen, comparators, x, m, y):
    # Paired bootstrap: keep all dither trials of each independent queue together.
    a, alarm, end = chosen
    g = torch.Generator(device=x.device).manual_seed(88021)
    weak = m.abs() <= WIDTH
    indicators = torch.zeros((len(a), VOTES + 1), device=x.device, dtype=DT)
    indicators.scatter_add_(1, a, torch.ones_like(a, dtype=DT))
    zero = torch.zeros_like(indicators)
    zero.scatter_(1, (m > 0).long()[:, None] * VOTES, REPS)
    counts = torch.stack((indicators, zero), 1).flatten(1)

    def weights(n):
        ids = torch.randint(n, (BOOT, n), generator=g, device=x.device)
        w = torch.zeros((BOOT, n), device=x.device, dtype=DT)
        return w.scatter_add_(1, ids, torch.ones_like(ids, dtype=DT))

    sample = []
    raw = []
    ranks = torch.unique(m[weak], sorted=True)
    for b in (False, True):
        mask = weak & (y == b)
        h = counts[mask]
        w = weights(len(h))
        sample.append((w @ h).reshape(BOOT, 2, VOTES + 1))
        idx = torch.searchsorted(ranks, m[mask]).expand(BOOT, -1)
        raw.append(w.new_zeros((BOOT, len(ranks))).scatter_add_(1, idx, w))
    auc, _ = auc_fpr(torch.stack(sample, 2))
    raw_auc, _ = auc_fpr(torch.stack(raw, 1))
    out = {
        "weak_auc_vs_zero_ci": bounds(auc[:, 0] - auc[:, 1]),
        "weak_auc_vs_raw_ci": bounds(auc[:, 0] - raw_auc),
    }
    for key, mask in (("miss", m.isfinite()), ("tpr", y), ("fpr", ~y)):
        w = weights(int(mask.sum()))
        for tag, (base_alarm, base_end) in comparators.items():
            diff = (
                ((end > D).double() - (base_end > D).double())
                if key == "miss"
                else alarm.double() - base_alarm.double()
            )
            delta = diff.mean(1)[mask] * 100
            out[tag + "_" + key + "_pp"] = delta.mean().item()
            out[tag + "_" + key + "_ci"] = bounds((w @ delta) / len(delta))
    return out


@torch.no_grad()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    fitted, best = calibrate()
    print("Locked vote noise", best, flush=True)
    x = fresh()
    m, y, z, tie = signals(x, SENSOR[1])
    results = []
    detail = [
        dict(seed=SEEDS[i // 1024], pair=i % 1024, **dict(zip(COLS, row, strict=True)))
        for i, row in enumerate(x.cpu().tolist())
    ]
    default = (m > 0)[:, None].expand(-1, REPS)
    default_metrics, default_end = report(x, default, y)
    comparators = {"vs_default": (default, default_end)}
    for k, s in methods():
        (cut, p), dev = fitted[k, s]
        a = score(m, z, k, s)
        alarm = monitor(a, tie, cut, p)
        r, end = report(x, alarm, y)
        row = {
            "kind": k,
            "sigma": s,
            "dev_weak_auc": dev,
            "cut": cut,
            "tie_rate": p,
            **roc(a, y, m, k),
            **r,
        }
        if k != "raw":
            fixed, _ = report(x, a > (0 if k == "single" else VOTES // 2), y)
            row.update({"fixed_" + name: val for name, val in fixed.items()})
        else:
            row.update({"fixed_" + name: val for name, val in default_metrics.items()})
        results.append(row)
        if k == "votes" or k == "raw":
            print(
                k,
                s,
                *(
                    round(row[h], 4)
                    for h in (
                        "weak_auc",
                        "all_auc",
                        "weak_tpr10",
                        "tpr",
                        "fpr",
                        "misses",
                    )
                ),
                flush=True,
            )
        if k == "votes" and s == best:
            chosen = a, alarm, end
        if k in ("raw", "staggered") or (k == "votes" and s in (0, best)):
            tag = k if k in ("raw", "staggered") else "bit" if s == 0 else "dither"
            if tag != "dither":
                comparators["vs_" + tag] = (alarm, end)
            for d, aa, act in zip(
                detail,
                alarm.int().sum(1).tolist(),
                (end > D).int().sum(1).tolist(),
                strict=True,
            ):
                d[tag + "_holds"] = aa
                d[tag + "_misses"] = act
    ci = contrasts(chosen, comparators, x, m, y)
    for d, counts in zip(detail, chosen[0].tolist(), strict=True):
        d["votes"] = " ".join(map(str, counts))
    torch.cuda.synchronize()
    spec = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "elapsed_s": time.perf_counter() - start,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "n": N,
        "batch": BATCH,
        "redraw_p": P,
        "visibility": VIS,
        "deadline": D,
        "review": REVIEW,
        "hold": HOLD,
        "test_seeds": SEEDS,
        "report_offset": 9000,
        "dither_seeds": SENSOR,
        "bootstrap_seed": 88021,
        "bootstrap": BOOT,
        "repeats": REPS,
        "bits": VOTES,
        "target_fpr": TARGET,
        "weak_radius": WIDTH,
        "selected_sigma": best,
        "queues": len(y),
        "late_without_hold": int(y.sum()),
        "weak": int((m.abs() <= WIDTH).sum()),
        "weak_late": int(y[m.abs() <= WIDTH].sum()),
        "default": default_metrics,
        **ci,
    }
    print(json.dumps(spec), flush=True)
    table("resonance", results)
    table("resonance_pairs", detail)
    (R / "resonance_run.json").write_text(
        json.dumps(spec, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
