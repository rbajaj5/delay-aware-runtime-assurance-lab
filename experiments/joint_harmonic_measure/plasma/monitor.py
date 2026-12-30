"""Causal warning test on saved PIC runs. No intervention in the simulated plasma."""

import argparse
import csv
import json
import time

import numpy as np
import torch

from beams import DEV, DT, LIMIT, OUT, PILOT, SAMPLE, TEST, TICKS, N

VOTES, TRIALS = 32, 6
RHOS = (0.0, 0.5, 0.9, 1.0)
SDS = (0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.09)
SENSOR, SWITCH, BUDGET = 0.007, 0.060, 0.05
LEAD, CAP, WINDOW = 4, 12, 6
SPLIT = len(DEV) * N
SEED = 812901
T = DT * SAMPLE
BOOT = 3000


def arrival(service):
    # One acquisition per tick. Work arriving at t cannot start before the last departure.
    clock = torch.arange(service.size(1), device=service.device)
    work = service.cumsum(1)
    start = (clock - work + service).cummax(1).values
    return work + start


def telemetry(a, gen):
    rand = lambda: torch.rand(a.shape, generator=gen, device=a.device)
    # Serial link: free, one-tick or five-tick service. Shared jitter, load 0.85.
    u = rand()
    service = (u < 0.45).long() + 4 * (u < 0.10).long()
    reading = (
        a + SENSOR * torch.randn(a.shape, generator=gen, device=a.device, dtype=a.dtype)
    ).clamp_min(0)
    return reading, arrival(service)


def pilot_forecast(reading, arrive):
    # Causal least squares slope of log amplitude. Only the current packet and past values.
    t = torch.arange(reading.shape[1], device=reading.device)
    age = arrive - t
    l = reading.clamp_min(SENSOR).log()
    w = torch.arange(WINDOW, device=l.device, dtype=l.dtype) - (WINDOW - 1) / 2
    slope = (l.unfold(1, WINDOW, 1) * w).sum(2) / w.square().sum()
    slope = torch.nn.functional.pad(slope, (WINDOW - 1, 0)).clamp(0, 0.18)
    return reading * torch.exp(slope * age.clamp_max(6))


def forecast(reading, arrive):
    # Matched filter used in both arms. Extrapolate only the extra wait, not the
    # fixed smoothing lag. Start with available samples, no extrapolation before six.
    w = (
        torch.arange(WINDOW, device=reading.device, dtype=reading.dtype)
        - (WINDOW - 1) / 2
    )
    s = reading.unfold(1, WINDOW, 1)
    prefix = reading[:, : WINDOW - 1].cumsum(1) / torch.arange(
        1, WINDOW, device=reading.device
    )
    smooth = torch.cat([prefix, s.mean(2)], 1)
    slope = torch.nn.functional.pad(
        (s * w).sum(2) / w.square().sum(), (WINDOW - 1, 0)
    ).clamp_min(0)
    age = (arrive - torch.arange(arrive.size(1), device=reading.device)).clamp_max(4)
    return smooth, smooth + age * slope


def onset(a):
    time = torch.arange(a.shape[1], device=a.device)
    return torch.where(a >= LIMIT, time, TICKS + 1).amin(1)


def calibrate(peak, event, discrete):
    # Smallest cutoff meeting the development episode-level false-alarm budget.
    neg = peak[:SPLIT][~event[:SPLIT]].flatten()
    k = int(len(neg) * BUDGET)
    boundary = neg.topk(k + 1).values[-1]
    if discrete:
        return boundary + 1
    return torch.nextafter(boundary, torch.full_like(boundary, float("inf")))


def measure(scores, when, cross, discrete=True):
    # scores: [episode, trial, acquisition]. All packets at a tick are available,
    # but only the freshest can trigger; never inject noise again while waiting.
    valid = when <= TICKS
    valid[:, :-1] &= when[:, 1:] > when[:, :-1]
    peak = torch.where(valid[:, None, :], scores, -1).amax(2)
    event = cross <= TICKS
    cut = calibrate(peak, event, discrete)
    alarm = (scores >= cut) & valid[:, None, :]
    first = torch.where(alarm, when[:, None, :], TICKS + 1).amin(2)
    lead = cross[:, None] - first
    values = torch.stack(
        [
            (lead >= LEAD).double(),
            lead.clamp(0, CAP) * T,
            (first <= TICKS).double(),
            (lead > 0).double(),
            (lead > CAP).double(),
        ],
        2,
    ).mean(1)
    row = {"cut": cut.item()}
    for split, sl in [("dev", slice(None, SPLIT)), ("test", slice(SPLIT, None))]:
        yes = event[sl]
        s = values[sl]
        row.update(
            {
                split + "_" + k: v
                for k, v in zip(
                    ["timely", "lead", "fpr", "before", "early"],
                    [
                        s[yes, 0].mean().item(),
                        s[yes, 1].mean().item(),
                        s[~yes, 2].mean().item(),
                        s[yes, 3].mean().item(),
                        s[yes, 4].mean().item(),
                    ],
                    strict=True,
                )
            }
        )
    return row, values[SPLIT:], first[:, 0]


def write(folder, name, rows):
    with (folder / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def intervals(y, traces, gen, folder):
    out = []
    for b, fields in [(True, [(0, "timely"), (1, "lead")]), (False, [(2, "fpr")])]:
        n = int((y == b).sum())
        idx = torch.randint(n, (BOOT, n), generator=gen, device=y.device)
        weights = torch.zeros((BOOT, n), device=y.device, dtype=torch.float64)
        weights.scatter_add_(1, idx, torch.ones_like(idx, dtype=weights.dtype))
        pairs = [
            ("aware bit", "blind bit"),
            ("aware value", "blind value"),
            ("blind bit", "fresh bit"),
        ]
        if "fixed value" in traces:
            pairs.extend(
                [
                    ("aware value", "fixed value"),
                    ("aware bit", "fixed bit"),
                    ("aware value", "raw value"),
                ]
            )
        for rho in RHOS:
            pairs.extend(
                [
                    (f"aware vote {rho}", "aware bit"),
                    (f"aware vote {rho}", "aware value"),
                    (f"aware vote {rho}", f"blind vote {rho}"),
                ]
            )
        for i, name in fields:
            diffs = torch.stack(
                [(traces[k] - traces[r])[y == b, i] for k, r in pairs], 1
            )
            qs = torch.quantile(
                weights @ diffs / n,
                torch.tensor([0.025, 0.975], device=y.device, dtype=weights.dtype),
                dim=0,
            )
            for (k, r), mean, (lo, hi) in zip(
                pairs, diffs.mean(0).tolist(), qs.T.tolist(), strict=True
            ):
                out.append(
                    {
                        "metric": name,
                        "arm": k,
                        "reference": r,
                        "delta": mean,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    write(folder, "contrasts", out)


@torch.no_grad()
def main(pilot=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    folder = OUT / "pilot" if pilot else OUT
    data = np.load(folder / "fields.npz")
    np.testing.assert_array_equal(
        data["seeds"], np.repeat(DEV + (PILOT if pilot else TEST), N)
    )
    a = torch.as_tensor(data["amplitude"], device="cuda")
    base = SEED if pilot else SEED + 5000

    def gen(i):
        return torch.Generator(device="cuda").manual_seed(base + i)

    read, arr = telemetry(a, gen(0))
    clock = torch.arange(a.size(1), device=a.device).expand_as(arr)
    if pilot:
        blind, queue = read, pilot_forecast(read, arr)
    else:
        blind, queue = forecast(read, arr)
    cross = onset(a)
    y = cross[SPLIT:] <= TICKS
    truth = cross.cpu().numpy()
    age = arr - clock
    arms = {"fresh": (blind, clock), "blind": (blind, arr), "aware": (queue, arr)}
    if not pilot:
        arms["fixed"] = (forecast(read, clock + 4)[1], arr)
        arms["raw"] = (read, arr)
        arms["pilot"] = (pilot_forecast(read, arr), arr)

    def rand(n, g):
        return torch.randn(
            (len(a), TRIALS, TICKS + 1, n), device=a.device, generator=gen(g)
        )

    private, common = rand(VOTES, 1), rand(1, 2)
    rows = []
    selected = {}
    traces = {}
    times = {}

    def save(key, row, z, first):
        selected[key] = row
        traces[key] = z
        times[key] = first[SPLIT:].cpu().numpy()

    for arm, (x, when) in arms.items():
        for kind in ["value", "bit"]:
            score = (
                x[:, None, :]
                if kind == "value"
                else ((x >= SWITCH).long() * VOTES)[:, None, :]
            )
            stat, z, first = measure(score, when, cross, kind == "bit")
            row = dict(arm=arm, kind=kind, rho="", sd=0, **stat)
            rows.append(row)
            save(arm + " " + kind, row, z, first)
        for rho in RHOS:
            znoise = (1 - rho) ** 0.5 * private + rho**0.5 * common
            opts = []
            for sd in SDS[1:]:
                scores = (sd * znoise >= SWITCH - x.float()[:, None, :, None]).sum(3)
                stat, z, first = measure(scores, when, cross)
                row = dict(arm=arm, kind="vote", rho=rho, sd=sd, **stat)
                rows.append(row)
                opts.append((row, z, first))
            best = max(
                opts, key=lambda z: (z[0]["dev_timely"], z[0]["dev_lead"], -z[0]["sd"])
            )
            save(f"{arm} vote {rho}", *best)
        print(arm, round(time.perf_counter() - start, 2), flush=True)
    write(folder, "sweep", rows)
    write(folder, "selected", list(selected.values()))
    intervals(y, traces, gen(3), folder)
    # Save per-run expectations, identifying trial zero separately for the replay.
    per = {
        "event_tick": truth[SPLIT:],
        "arrival": arr[SPLIT:].cpu().numpy(),
        "reading": read[SPLIT:].cpu().numpy(),
        "projection": queue[SPLIT:].cpu().numpy(),
    }
    for key, z in traces.items():
        per[key] = z.cpu().numpy()
        per[key + " first"] = times[key]
    np.savez_compressed(folder / "paired.npz", **per)
    idx = np.flatnonzero(truth[SPLIT:] <= TICKS)
    # Select by order statistic of true crossing only; no warning outcome is used.
    example = int(idx[np.argsort(truth[SPLIT:][idx], kind="stable")[len(idx) // 2]])
    clips = {}
    for rho in RHOS:
        key = f"aware vote {rho}"
        j = SPLIT + example
        noise = (1 - rho) ** 0.5 * private[j, 0] + rho**0.5 * common[j, 0]
        bits = selected[key]["sd"] * noise >= SWITCH - queue[j].float()[:, None]
        clips[key] = bits.int().tolist()
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "seed": base,
        "sd_sensor": SENSOR,
        "switch": SWITCH,
        "lead_ticks": LEAD,
        "cap_ticks": CAP,
        "target": BUDGET,
        "trials": TRIALS,
        "bootstrap": BOOT,
        "dev": SPLIT,
        "test": len(y),
        "events": int(y.sum()),
        "test_age_ticks_mean": age[SPLIT:].double().mean().item(),
        "test_age_ticks_p95": torch.quantile(age[SPLIT:].double(), 0.95).item(),
        "example": example,
        "cross": int(truth[SPLIT + example]),
        "example_votes": clips,
        "gpu_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "seconds": time.perf_counter() - start,
    }
    (folder / "run.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print({k: v for k, v in report.items() if k != "example_votes"})
    for k, r in selected.items():
        print(
            k,
            r["sd"],
            round(r["cut"], 4),
            *(round(r["test_" + v], 4) for v in ("timely", "lead", "fpr")),
            int(times[k][example]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    main(parser.parse_args().pilot)
