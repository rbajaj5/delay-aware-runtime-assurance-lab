"""Local paired test of switching ATIF-derived check priorities, not permissions."""

import argparse
import hashlib
import json
from statistics import mean

import torch

from workload import ROOT, SCALE, TEST, H, N, Z, inputs

FRESH = range(71001, 72025)
MODES = (
    "outage",
    "reversed",
    "iid",
    "flip_after_3",
    "restore_after_3",
    "clean",
    "no_probe",
)
ARMS = (
    "cp",
    "amp",
    "oldest",
    "switch",
    "fallback",
    "no_reaction",
    "quarter",
    "pooled",
    "compressed",
    "early_only",
    "probe_only",
)
LABELS = (
    "checks",
    "cleared",
    "violations",
    "overlap",
    "switches",
    "alternate_checks",
    "busy_short",
    "idle_blocked",
)
BOOT = 4000


def load():
    def read(name):
        return (ROOT / name).read_bytes().replace(b"\r\n", b"\n")

    base = read("results.json")
    extra = read("amp_pilot.json")
    original, pilot = map(json.loads, (base, extra))
    assert hashlib.sha256(base).hexdigest() == pilot["source_sha256_lf"]
    assert not set(FRESH).intersection(
        original["fit"]["train_seeds"] + original["seeds"] + pilot["test_seeds"]
    )
    tables = [
        original["fit"]["tables"]["tensor"],
        pilot["tables"]["amp"],
        pilot["tables"]["no_reaction"],
    ]
    return (
        original,
        pilot,
        tables,
        [hashlib.sha256(b).hexdigest() for b in (base, extra)],
    )


def workload(seed, mode):
    if mode not in ("flip_after_3", "restore_after_3"):
        return inputs(seed, mode)
    jobs, drop = inputs(seed, "outage")
    rev, _ = inputs(seed, "reversed")
    used = [0] * Z
    for i in sorted(range(N), key=lambda i: (jobs[i][1], i)):
        z = jobs[i][0]
        if (used[z] >= 3) == (mode == "flip_after_3"):
            jobs[i] = rev[i]
        used[z] += 1
    return jobs, drop


def paired(x, y, draws):
    d = torch.tensor(x, dtype=torch.float64) - torch.tensor(y, dtype=torch.float64)
    boot = d[draws].sum(1).double() / len(d)
    ci = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=torch.double))
    return {
        "delta": float(d.double().mean()),
        "lo": float(ci[0]),
        "hi": float(ci[1]),
        "wins": int((d > 0).sum()),
        "ties": int((d == 0).sum()),
        "losses": int((d < 0).sum()),
    }


def gate(alt, n, advantage):
    # Advantage is accumulated CP loss minus AMP loss; no access to job times.
    return torch.where((n >= 2) & (advantage.abs() > 0.02 * n), advantage > 0, alt)


def pick(valid, priority, ids):
    selected = priority.masked_fill(~valid, -1).argmax(-1, keepdim=True)
    return valid & (ids == selected)


def simulate(batch, mode, tables, device):
    # A, B, N: policies, matched schedules, personal agents.
    jobs, drop = zip(*batch)
    z, arrival, kind, duration = torch.tensor(jobs, device=device).unbind(-1)
    seen_t = ~torch.tensor(drop, device=device)
    b = len(batch)
    ids = torch.arange(N, device=device)
    inc = z[:, :, None] == torch.arange(Z, device=device)
    ranks = (arrival * N + ids)[:, :, None]
    slot = torch.arange(len(ARMS), device=device)[:, None, None]
    table = torch.tensor(tables, device=device)
    pool = table[0].sum(0)
    start = torch.full((len(ARMS), b, N), -1, device=device)
    held = torch.zeros_like(start, dtype=torch.bool)
    last = torch.zeros_like(start)
    alt = torch.zeros_like(start[:, :, :1], dtype=torch.bool)
    n = torch.zeros_like(alt, dtype=torch.float64)
    adv = torch.zeros_like(n)
    totals = torch.zeros(len(ARMS), b, len(LABELS), dtype=torch.int64, device=device)
    audit = []
    history = []
    fixed = ARMS.index("oldest")
    switch = ARMS.index("switch")
    for t in range(H):
        before = held
        age = t - start
        ix = age.clamp(0, 7)
        prev = last.clamp(0, 7)
        cp, amp, no_reaction = table[:, kind, prev, ix].unbind(0)
        pooled = pool[prev, ix]
        # A positive affine rescaling keeps exact ties. Quarter strength
        # uses integer scores proportional to .25*CP + .75*mean_type(CP).
        quarter = 4 * cp + 3 * pooled
        old = alt
        alt = gate(alt, n, adv)
        priorities = (
            cp,
            amp,
            age,
            torch.where(alt, amp, cp),
            torch.where(alt, age, cp),
            no_reaction,
            quarter,
            pooled,
            # Four times (0.5 + 0.25 * (p - 0.5)), in basis points.
            cp + 15000,
            torch.where(alt, amp, cp),
            torch.where(alt, amp, cp),
        )
        priority = torch.stack([p[i] for i, p in enumerate(priorities)])

        # The routine report is the only pre-check observation.
        live = (start >= 0) & (age < duration)
        seen = seen_t[:, t, :]
        held = torch.where(seen, live, before)
        ready = (start < 0) & (arrival <= t)
        waiting = (inc & ready[..., None]).any(-2)
        wants = waiting.gather(-1, z.expand(len(ARMS), -1, -1))
        valid = held & ~seen & wants
        check = pick(valid, priority, ids)
        if mode == "no_probe":
            check = torch.zeros_like(check)
        free = check & ~live
        held = held & ~free

        # Compare counterfactual one-check choices on an independent,
        # fixed oldest-first trajectory. Hidden truth is for scoring only.
        if 9 <= t < 24 and mode not in ("clean", "no_probe"):
            v = valid[fixed]
            truly_free = ~live[fixed]
            c = pick(v, cp[fixed], ids)
            a = pick(v, amp[fixed], ids)
            good_c = (c & truly_free).any(1)
            good_a = (a & truly_free).any(1)
            best_age = age[fixed].masked_fill(~v, -1).amax(1, keepdim=True)
            at_oldest = age[fixed] == best_age

            def by_model(
                chosen, score, at_oldest=at_oldest, truly_free=truly_free, v=v
            ):
                s = score[fixed].double() / SCALE
                return [
                    (chosen & at_oldest).any(1).double(),
                    (chosen & (kind < 2)).any(1).double(),
                    ((s - truly_free.double()).square() * v).sum(1),
                ]

            audit.append(
                torch.stack(
                    [
                        v.any(1),
                        v.sum(1),
                        (c != a).any(1),
                        good_c,
                        good_a,
                        good_c & ~good_a,
                        good_a & ~good_c,
                        *by_model(c, cp),
                        *by_model(a, amp),
                    ],
                    -1,
                )
            )
            history.append(
                torch.stack(
                    [
                        check[switch].any(1),
                        alt[switch, :, 0],
                        free[switch].any(1),
                        free[0].any(1),
                        free[1].any(1),
                    ],
                    -1,
                )
            )

        # Update losses for *next* tick. No labels for unprobed missing owners.
        observed = before & (seen | check)
        # Follow-up ablations with identical probes: which labels can
        # influence later priorities? Never change the reservation guard.
        feedback = observed.clone()
        feedback[ARMS.index("early_only")] &= t < 9
        feedback[ARMS.index("probe_only")] &= check[ARMS.index("probe_only")]
        target = torch.where(observed & ~live, SCALE, 0)
        change = ((cp - target).square() - (amp - target).square()) * feedback
        adv = 0.8 * adv + change.sum(-1, keepdim=True).double() / (SCALE * SCALE)
        n = 0.8 * n + feedback.sum(-1, keepdim=True)
        last = torch.where(observed & live, age, last)

        occupied = (inc & held[..., None]).any(-2)
        eligible = inc & ready[..., None] & ~occupied[..., None, :]
        first = torch.where(eligible, ranks, (H + 1) * N).amin(-2, keepdim=True)
        granted = (eligible & (ranks == first)).any(-1)
        start = torch.where(granted, t, start)
        held = held | granted
        occupancy = (inc & (live | granted)[..., None]).sum(-2)
        concurrent = occupancy > 1
        conflict = (inc & granted[..., None] & concurrent[..., None, :]).any(-1)
        dynamic = (
            (slot == switch)
            | (slot == ARMS.index("fallback"))
            | (slot >= ARMS.index("early_only"))
        )
        totals += torch.stack(
            [
                check.sum(-1),
                free.sum(-1),
                conflict.sum(-1),
                concurrent.sum(-1),
                ((old != alt) & dynamic).sum(-1),
                (check & alt & dynamic).sum(-1),
                (check & live & (kind < 2)).sum(-1),
                (waiting & occupied & (occupancy == 0)).sum(-1),
            ],
            -1,
        )
    perf = dict(zip(LABELS, totals.unbind(-1)))
    perf.update(
        completed=((start >= 0) & (start + duration <= H)).sum(-1),
        wait=(torch.where(start >= 0, start, H) - arrival).sum(-1),
    )
    assert not (perf["violations"] | perf["overlap"]).any()
    assert torch.equal(start[0], start[ARMS.index("compressed")])
    if mode in ("clean", "no_probe"):
        assert (start == start[:1]).all()
    else:
        assert (perf["checks"] == 15).all()
    metrics = {
        arm: {key: col[i].tolist() for key, col in perf.items()}
        for i, arm in enumerate(ARMS)
    }
    out = {
        "metrics": metrics,
        "means": {
            arm: {k: mean(v) for k, v in row.items()} for arm, row in metrics.items()
        },
    }
    if audit:
        cols = [
            "choices",
            "candidates",
            "different",
            "cp_free",
            "amp_free",
            "cp_only",
            "amp_only",
            "cp_oldest",
            "cp_first_two",
            "cp_squared_error",
            "amp_oldest",
            "amp_first_two",
            "amp_squared_error",
        ]
        entries = torch.stack(audit).sum(0)
        out["matched_states"] = dict(zip(cols, entries.sum(0).tolist()))
        out["per_seed_free_delta"] = (entries[:, 4] - entries[:, 3]).int().tolist()
        out["gate_per_tick_9_23"] = torch.stack(history).double().mean(1).tolist()
    return out


def main(device):
    torch.set_num_threads(4)
    original, pilot, tables, hashes = load()
    # Reproduce the old schedules first. Compare all common aggregate fields by seed.
    for mode in ("outage", "reversed"):
        m = simulate([workload(s, mode) for s in TEST], mode, tables, device)["metrics"]
        for a, source in [
            ("cp", original["modes"][mode]["metrics"]["tensor"]),
            ("oldest", original["modes"][mode]["metrics"]["oldest"]),
            ("amp", pilot["modes"][mode]["per_seed"]["amp"]),
            ("no_reaction", pilot["modes"][mode]["per_seed"]["no_reaction"]),
        ]:
            for key in ("completed", "wait", "checks", "cleared", "violations"):
                assert m[a][key] == source[key], (mode, a, key)
    print("Prior schedules match", flush=True)
    draws = torch.randint(
        len(FRESH), (BOOT, len(FRESH)), generator=torch.Generator().manual_seed(109)
    )
    results = {"seeds": list(FRESH), "sha256_lf": hashes, "conditions": {}}
    for mode in MODES:
        row = simulate([workload(s, mode) for s in FRESH], mode, tables, device)
        results["conditions"][mode] = row
        m = row["metrics"]
        row["paired"] = {
            a + "-" + b: paired(m[a]["completed"], m[b]["completed"], draws)
            for a in ("switch", "fallback", "amp")
            for b in (
                "cp",
                "amp",
                "oldest",
                "no_reaction",
                "switch",
                "early_only",
                "probe_only",
            )
            if a != b
        }
        print(
            mode,
            {a: round(info["completed"], 3) for a, info in row["means"].items()},
            flush=True,
        )
    # Resample the seed, keeping both scenarios together.
    mix = {
        a: [
            (x + y) / 2
            for x, y in zip(
                *(
                    results["conditions"][key]["metrics"][a]["completed"]
                    for key in ("outage", "reversed")
                )
            )
        ]
        for a in ARMS
    }
    results["balanced"] = {
        "means": {a: mean(v) for a, v in mix.items()},
        "paired": {
            a + "-" + b: paired(mix[a], mix[b], draws)
            for a in ("switch", "fallback")
            for b in ("cp", "amp", "oldest", "switch")
            if a != b
        },
    }
    filename = ROOT / "queue_switch.json"
    if device == "cuda":
        results["device"] = torch.cuda.get_device_name()
        results["torch"] = str(torch.__version__)
        filename.write_bytes(
            (json.dumps(results, separators=(",", ":")) + "\n").encode()
        )
    else:
        gpu = json.loads(filename.read_bytes())
        assert gpu["balanced"] == results["balanced"]
        for mode, row in results["conditions"].items():
            for key in (
                "metrics",
                "paired",
                "gate_per_tick_9_23",
                "per_seed_free_delta",
            ):
                assert row.get(key) == gpu["conditions"][mode].get(key), (mode, key)
        print("Matched all CUDA per-run metrics and decisions summarized by tick.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    main(parser.parse_args().device)
