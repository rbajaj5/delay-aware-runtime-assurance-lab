"""Large-ring closed loop. No dense feedback matrix or matrix of pair distances."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "swarm_rta"))
import swarm as old

DT, STEP, T = old.DT, old.STEP, old.T
WIDTH = 32
SIZES = (256, 2048, 16384)
LAGS = (0, 2, 4, 8)
DRIVES = (1, 2)
SEEDS = tuple(range(92001, 92033))
ARMS = ("current", "queue", "blocks", "no_border", "mean")
C, Q, B, D, M = range(5)


def tape(seeds, n, device):
    raw = torch.stack(
        [
            torch.randn(
                T + 2,
                n,
                generator=torch.Generator().manual_seed(s),
                dtype=torch.float64,
            )
            for s in seeds
        ]
    ).to(device)
    t = torch.arange(T, device=device)
    rel = (torch.arange(n, device=device) - ((t - 25) // 2)[:, None]) % n
    wind = ((rel == 0).double() - (rel == 1).double()) * ((t >= 25) & (t < 57))[:, None]
    return (
        0.05 * raw[:, 0],
        0.08 * raw[:, 1],
        0.30 * raw[:, 2:] + (2.5 + raw[:, 0, 0].sigmoid())[:, None, None] * wind,
    )


def nominal(x, v, k):
    flux = k * (x.roll(-1, -1) - x)
    return (flux - flux.roll(1, -1) - 1.8 * x - 1.6 * v).clamp(-old.UMAX, old.UMAX)


def spacing(x):
    # Independent score: angular order can differ from command slot order.
    n = x.size(-1)
    a = (x + STEP * torch.arange(n, device=x.device)) % (n * STEP)
    a = a.sort(-1).values
    gaps = a.roll(-1, -1) - a
    gaps[..., -1] += n * STEP
    radius = n * STEP / (2 * math.pi)
    return 2 * radius * torch.sin(gaps.amin(-1) / (2 * radius))


def report(predicted, width):
    # The last slot of each group needs its successor from the next group.
    z = predicted.unflatten(-1, (-1, width))
    inside = STEP + z[..., 1:] - z[..., :-1]
    border = STEP + z[..., 0].roll(-1, -1) - z[..., -1]
    within = inside.amin(-1)
    return torch.minimum(within, border), within, (inside.sum(-1) + border) / width


def transport(dx, dv, lag):
    # Propagate a one-step measurement innovation through lag pending steps.
    r = 1.0 - old.DRAG * DT
    power = r**lag
    return dx + (DT * r * (1.0 - power) / (1.0 - r)) * dv, power * dv


def simulate(n, seeds, lag, forcing, device, width=WIDTH, record=False, groups=None):
    """Reference arms replay FIFO; reduced arms use one forecast update."""
    x, v, wind = tape(seeds, n, device)
    wind *= forcing
    k = torch.where(torch.arange(n, device=device) % 2 == 0, 3.5, 0.3).double()
    count = getattr(groups, "COUNT", len(ARMS))
    x, v = (z.expand(count, -1, -1).clone() for z in (x, v))
    pipe = [torch.zeros_like(x) for _ in range(lag)]
    # Initially all pending commands are zero.
    zx, zv = old.predict(x[B:], v[B:], [u[B:] for u in pipe])
    worst = spacing(x)
    if groups:
        initial = groups.spans(x)
        history = []
    latch = torch.zeros_like(worst, dtype=torch.int32)
    differences, logs, traces = [], [], []
    for tick in range(T):
        u = nominal(x, v, k)
        # Only the two reference arms loop through the pending commands.
        rx, rv = old.predict(x[:B], v[:B], [cmd[:B] for cmd in pipe])
        xp, vp = torch.cat((rx, zx)), torch.cat((rv, zv))
        # Current-state arm forecasts its alarm from now, but uses the same
        # predicted backup law as all other arms, as in the parent experiment.
        ax, av = old.step(torch.cat((x[:1], xp[1:])), torch.cat((v[:1], vp[1:])), u)
        ahead = ax + old.COAST * av
        if groups:
            alarm_gap, pair_alarm = groups.slack(ahead, width)
            alarm = alarm_gap < 0
        else:
            base = STEP + ahead[:B].roll(-1, -1) - ahead[:B]
            minima, within, means = report(ahead[B:], width)
            alarm_gap = torch.cat(
                (
                    base.amin(-1),
                    torch.stack(
                        (minima[0].amin(-1), within[1].amin(-1), means[2].amin(-1))
                    ),
                )
            )
            alarm = alarm_gap < old.HEADROOM
        latch = torch.where(alarm, old.LATCH, latch - 1).clamp_min(0)
        override = latch > 0
        backup = (-6 * xp - 4 * vp).clamp(-old.UMAX, old.UMAX)
        submit = torch.where(override[..., None], backup, u)
        pipe.append(submit)
        applied = pipe.pop(0)
        nx, nv = old.step(x[B:], v[B:], applied[B:])
        x, v = old.step(x, v, applied + wind[:, tick])
        # Only the measured post-step innovation enters the next forecast.
        ex, ev = transport(x[B:] - nx, v[B:] - nv, lag)
        zx, zv = old.step(zx, zv, submit[B:])
        zx, zv = zx + ex, zv + ev
        gap = spacing(x)
        if groups:
            history.append(
                torch.cat((groups.spans(x), (alarm & ~pair_alarm).unsqueeze(-1)), -1)
            )
        worst = torch.minimum(worst, gap)
        logs.append(
            torch.stack(
                (alarm.double(), override.double(), gap, (x * x).mean(-1), alarm_gap),
                -1,
            )
        )
        differences.append(
            torch.stack(
                (
                    (xp[Q] - xp[B]).abs().amax(-1),
                    (vp[Q] - vp[B]).abs().amax(-1),
                    (x[Q] - x[B]).abs().amax(-1),
                    (submit[Q] - submit[B]).abs().amax(-1),
                    (alarm_gap[Q] - alarm_gap[B]).abs(),
                ),
                -1,
            )
        )
        if record:
            traces.append(
                torch.stack((x[:, 0], v[:, 0], submit[:, 0], applied[:, 0]), -1)
            )
    log = torch.stack(logs)
    result = {
        "violation": (worst < old.LIMIT).long(),
        "minimum": worst,
        "unsafe": (log[..., 2] < old.LIMIT).sum(0),
        "backup": log[..., 1].sum(0).long(),
        "triggers": log[..., 0].sum(0).long(),
        "rms": log[..., 3].mean(0).sqrt(),
        "alarm_diff": (log[..., 0] != log[:, Q : Q + 1, :, 0]).sum(0),
        "backup_diff": (log[..., 1] != log[:, Q : Q + 1, :, 1]).sum(0),
    }
    error = torch.stack(differences).amax(0)
    if groups:
        h = torch.stack(history)
        result.update(groups.metrics(initial, h, worst))
        log = torch.cat((log, h), -1)
    trace = (torch.stack(traces), log[:, :, 0]) if record else None
    return result, error, trace


def reference(device):
    # Match all original interleaved, intact C/Q runs for these delays.
    with np.load(HERE.parent / "swarm_rta" / "episodes.npz") as f:
        for lag in LAGS:
            data, err, _ = simulate(24, range(71001, 71257), lag, 1, device, width=8)
            for key, prior in (
                ("violation", "violated"),
                ("minimum", "min_m"),
                ("backup", "override_ticks"),
                ("unsafe", "unsafe_ticks"),
                ("triggers", "trigger_ticks"),
                ("rms", "rms_m"),
            ):
                target = f[prior][old.LAGS.index(lag), 0, 1, [4, 2]]
                np.testing.assert_allclose(
                    data[key][:2].cpu().numpy(), target, rtol=1e-7, atol=1e-7
                )
            assert (err < 1e-7).all()
    print("Original 24-drone metrics match (4 delays, 2 arms, 256 seeds).", flush=True)


def run(device, check):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    reference(device)
    arrays, errors, rows = {}, [], []
    start = perf_counter()
    for n in SIZES:
        for forcing in DRIVES:
            for lag in LAGS:
                d, err, _ = simulate(n, SEEDS, lag, forcing, device)
                values = {k: v.cpu().numpy() for k, v in d.items()}
                errors.append(err.cpu().numpy())
                for k, v in values.items():
                    arrays.setdefault(k, []).append(v)
                fails = values["violation"]
                assert (
                    not values["alarm_diff"][B].any()
                    and not values["backup_diff"][B].any()
                )
                assert np.array_equal(fails[B], fails[Q])
                for j, arm in enumerate(ARMS):
                    rows.append(
                        {
                            "n": n,
                            "wind": forcing,
                            "lag": lag,
                            "arm": arm,
                            "seeds": len(SEEDS),
                            "failures": int(fails[j].sum()),
                            "rescued_vs_queue": int((fails[j] < fails[Q]).sum()),
                            "harmed_vs_queue": int((fails[j] > fails[Q]).sum()),
                            "alarm_mismatches": int(values["alarm_diff"][j].sum()),
                            "backup_mismatches": int(values["backup_diff"][j].sum()),
                            "mean_min_m": round(float(values["minimum"][j].mean()), 8),
                            "mean_unsafe_ticks": values["unsafe"][j].mean(),
                            "backup_percent": round(
                                100 * values["backup"][j].mean() / T, 5
                            ),
                            "mean_rms_m": round(float(values["rms"][j].mean()), 8),
                        }
                    )
                print(n, forcing, lag, fails.sum(1), flush=True)
    elapsed = perf_counter() - start
    arrays["error"] = errors
    arrays = {
        key: np.array(vals).reshape(len(SIZES), len(DRIVES), len(LAGS), *vals[0].shape)
        for key, vals in arrays.items()
    }
    maxima = arrays["error"].reshape(-1, 5).max(0)
    assert (maxima < 1e-7).all()
    print("max errors", maxima, "seconds", elapsed, flush=True)
    if check:
        with np.load(HERE / "episodes.npz") as ref:
            for k, v in arrays.items():
                np.testing.assert_allclose(v, ref[k], rtol=1e-7, atol=1e-7)
        return
    settings = {
        "sizes": SIZES,
        "forcing": DRIVES,
        "lags": LAGS,
        "arms": ARMS,
        "seeds": SEEDS,
        "block": WIDTH,
        "ticks": T,
        "dt": DT,
        "gap_m": old.LIMIT,
        "alarm_m": old.HEADROOM,
        "seconds": elapsed,
        "max_errors": maxima.tolist(),
        "torch": torch.__version__,
        "backend": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }
    (HERE / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    np.savez_compressed(HERE / "episodes.npz", **arrays)
    with (HERE / "summary.csv").open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.device, args.check)
