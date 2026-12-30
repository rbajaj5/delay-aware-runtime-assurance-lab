"""Matched personal-agent dispatch. No ATIF SDK needed after calibration."""

import argparse
import hashlib
import json
import platform
import sys
from statistics import mean

import torch

from workload import (
    ARMS,
    KINDS,
    MODES,
    RELEASE,
    ROOT,
    SCALE,
    TEST,
    TRAIN,
    TTL,
    H,
    N,
    Z,
    inputs,
)

sys.path.insert(0, str(ROOT.parent / "fleet_transfer"))
from model import FIT_SEED, RANK, fit

MAX = 7
MASK_SEED = 178
STEPS = 300


def train(device):
    source = (ROOT / "calibration.json").read_bytes().replace(b"\r\n", b"\n")
    rows = json.loads(source)
    assert {(s, i) for s, i, _, _ in rows} == {(s, i) for s in TRAIN for i in range(N)}
    assert not set(TRAIN) & set(TEST)
    _, _, k, d = torch.tensor(rows, device=device).unbind(-1)
    a = torch.arange(MAX + 1, device=device)
    live = d[:, None] > a
    valid = (
        (
            k[:, None, None, None]
            == torch.arange(len(KINDS), device=device)[None, :, None, None]
        )
        & live[:, None, :, None]
        & (a[:, None] < a[None, :])
    )
    n = valid.sum(0)
    y = (valid & (~live[:, None, None, :])).sum(0)
    observed = (n > 0) & (
        torch.rand(n.shape, generator=torch.Generator().manual_seed(MASK_SEED)) >= 0.2
    ).to(device)
    factors = fit(n * observed, y * observed, STEPS)
    cp = torch.sigmoid(torch.einsum("kr,lr,ar->kla", *factors))
    # Same masked counts. Back off to pooled counts at matching ages, then 0.5.
    pooled = ((y * observed).sum(0) + 1) / ((n * observed).sum(0) + 2)
    empirical = torch.where(observed, (y + 1) / (n + 2), pooled)
    tables = {"tensor": cp, "empirical": empirical, "full": (y + 1) / (n + 2)}
    withheld = (n > 0) & ~observed
    info = dict(
        source_sha256=hashlib.sha256(source).hexdigest(),
        train_seeds=list(TRAIN),
        held_out_cells=int(withheld.sum()),
        supported=int((n > 0).sum()),
        rank=RANK,
        init=FIT_SEED,
        mask_seed=MASK_SEED,
        steps=STEPS,
        counts=n.tolist(),
        free=y.tolist(),
        mask=observed.tolist(),
        factors=[x.tolist() for x in factors],
        held_out_cell_mae={
            key: float((p[withheld] - y[withheld] / n[withheld]).abs().mean())
            for key, p in tables.items()
            if key != "full"
        },
        tables={key: (p * SCALE).round().long().tolist() for key, p in tables.items()},
    )
    assert all(torch.isfinite(p).all() for p in tables.values())
    return info


def plan(arm, seen, held, waiting, age, last, kind, table, probes):
    # No duration, future reports or simulator occupancy can enter this function.
    missing = held & ~seen
    allowed = missing & (waiting > 0)
    score = table[kind, last.clamp(0, MAX), age.clamp(0, MAX)]
    release = check = torch.zeros_like(held)
    if arm == "timeout":
        release = missing & (age >= TTL)
    elif arm == "predict":
        release = missing & (score >= RELEASE)
    elif probes and arm in ("tensor", "empirical", "oldest", "full"):
        key = age if arm == "oldest" else score
        choice = torch.where(allowed, key, -1).argmax(1, keepdim=True)
        check = allowed & (torch.arange(N, device=held.device) == choice)
    return release, check, score, allowed


def run(data, drop, mode, arm, table):
    dev = data.device
    zone, arrival, kind, dwell = data.unbind(-1)
    inc = zone[:, :, None] == torch.arange(Z, device=dev)
    ids = torch.arange(N, device=dev)
    ranks = (arrival * N + ids)[:, :, None]
    start = torch.full_like(zone, -1)
    last = torch.zeros_like(zone)
    held = torch.zeros_like(zone, dtype=torch.bool)
    totals = torch.zeros((len(data), 6), device=dev, dtype=torch.long)
    tape = []
    for t in range(H):
        # Only the routine channel and the chosen check expose occupancy.
        seen = ~drop[:, t]
        live = (start >= 0) & (start + dwell > t)
        held = torch.where(seen, live, held)
        age = t - start
        last = torch.where(seen & held, age, last)
        ready = (arrival <= t) & (start < 0)
        waiting = (inc & ready[:, :, None]).sum(1).gather(1, zone)
        release, check, score, allowed = plan(
            arm, seen, held, waiting, age, last, kind, table, mode != "no_probe"
        )
        clear = check & ~live
        if mode == "outage":
            tape.append(
                torch.stack(
                    [
                        torch.where(seen, live.long(), -1)[0],
                        held[0],
                        last[0],
                        torch.where(allowed, score, -1)[0],
                        check[0],
                        clear[0],
                        release[0],
                        live[0],
                    ]
                )
            )
        last = torch.where(check & live, age, last)
        held = held & ~(clear | release)
        occupied = (inc & held[:, :, None]).any(1)
        eligible = inc & ready[:, :, None] & ~occupied[:, None, :]
        best = torch.where(eligible, ranks, (H + 1) * N).amin(1, keepdim=True)
        grant = (eligible & (ranks == best)).any(2)
        start = torch.where(grant, t, start)
        held = held | grant
        actual = (inc & (live | grant)[:, :, None]).sum(1)
        failed = ((inc & grant[:, :, None]) & (actual > 1)[:, None, :]).any(2)
        totals += torch.stack(
            [
                failed.sum(1),
                (actual > 1).sum(1),
                check.sum(1),
                clear.sum(1),
                (release & live).sum(1),
                (check.sum(1) > 1).long(),
            ],
            1,
        )
    assert not totals[:, -1].any()
    metrics = dict(
        completed=((start >= 0) & (start + dwell <= H)).sum(1),
        wait=(torch.where(start >= 0, start, H) - arrival).sum(1),
        violations=totals[:, 0],
        overlap_ticks=totals[:, 1],
        checks=totals[:, 2],
        cleared=totals[:, 3],
        early_release=totals[:, 4],
    )
    if arm not in ("timeout", "predict"):
        assert not totals[:, :2].any()
    replay = {}
    if tape:
        starts = start[0].tolist()
        durations = dwell[0].tolist()
        frames = []

        def indices(row):
            return [i for i, v in enumerate(row) if v]

        for t, (report, owners, ages, scores, check, clear, release, live) in enumerate(
            torch.stack(tape).tolist()
        ):
            proposals = [
                dict(agent=i, last=ages[i], age=t - starts[i], free_bp=s)
                for i, s in enumerate(scores)
                if s >= 0 and arm in ("tensor", "predict", "empirical", "full")
            ]
            frames.append(
                dict(
                    tick=t,
                    reports=[None if a < 0 else a for a in report],
                    owners=indices(owners),
                    candidates=proposals,
                    probe=indices(check),
                    clear=indices(clear),
                    release=indices(release),
                    grants=[i for i, s in enumerate(starts) if s == t],
                    audit=dict(
                        active_before=indices(live),
                        finished_at_end=[
                            i
                            for i, s in enumerate(starts)
                            if s >= 0 and s + durations[i] == t + 1
                        ],
                    ),
                )
            )
        replay = dict(start=starts, frames=frames)
    return {k: v.tolist() for k, v in metrics.items()}, replay


def summarize(metrics):
    stats = {}
    for arm, cols in metrics.items():
        stats[arm] = {k: mean(v) for k, v in cols.items()}
        stats[arm]["any_violation"] = sum(v > 0 for v in cols["violations"])
    paired = {}
    for name in ARMS:
        if name == "tensor":
            continue
        diffs = torch.tensor(metrics["tensor"]["completed"]) - torch.tensor(
            metrics[name]["completed"]
        )
        # Same 4,000 paired resamples for each comparator.
        draws = torch.randint(
            len(diffs), (4000, len(diffs)), generator=torch.Generator().manual_seed(109)
        )
        boot = diffs[draws].float().mean(1)
        paired[name] = dict(
            delta=float(diffs.float().mean()),
            ci=torch.quantile(boot, torch.tensor([0.025, 0.975])).tolist(),
            wins=int((diffs > 0).sum()),
            ties=int((diffs == 0).sum()),
            losses=int((diffs < 0).sum()),
        )
    return dict(means=stats, tensor_minus=paired)


def main(device, check):
    torch.set_num_threads(4)
    if device == "cuda":
        assert torch.cuda.is_available()
        torch.cuda.reset_peak_memory_stats()
    file = ROOT / "results.json"
    saved = json.loads(file.read_bytes()) if check else None
    info = saved["fit"] if check else train(device)
    tables = {k: torch.tensor(v, device=device) for k, v in info["tables"].items()}
    results = dict(
        fit=info,
        seeds=list(TEST),
        parameters=dict(
            agents=N,
            workspaces=Z,
            horizon=H,
            kinds=KINDS,
            timeout=TTL,
            predict_release_bp=RELEASE,
            outage_ticks=[9, 23],
            drop_rate=0.2,
            max_checks_per_tick=1,
            bootstrap_seed=109,
            resamples=4000,
        ),
        modes={},
    )
    for mode in MODES:
        jobs, drops = zip(*(inputs(s, mode) for s in TEST))
        data = torch.tensor(jobs, device=device)
        drop = torch.tensor(drops, device=device)
        metrics = {}
        if mode == "outage":
            results["example"] = dict(seed=TEST.start, jobs=jobs[0], arms={})
        for arm in ARMS:
            metrics[arm], example = run(
                data, drop, mode, arm, tables.get(arm, tables["tensor"])
            )
            if example:
                results["example"]["arms"][arm] = example
        if mode == "clean":
            assert all(m == metrics["hold"] for m in metrics.values())
        if mode == "no_probe":
            assert all(
                metrics[a] == metrics["hold"]
                for a in ("oldest", "tensor", "empirical", "full")
            )
        block = dict(metrics=metrics, **summarize(metrics))
        results["modes"][mode] = block
        print(
            mode,
            [
                (a, round(m["completed"], 3), m["any_violation"])
                for a, m in block["means"].items()
            ],
            flush=True,
        )
        if mode in ("outage", "reversed", "iid"):
            print(block["tensor_minus"], flush=True)
    if check:
        saved.pop("environment")
        assert saved == json.loads(json.dumps(results))
        print("All per-seed results, summary statistics and replay frames agree.")
        return
    results["environment"] = dict(
        device=device,
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
        peak_allocated_bytes=torch.cuda.max_memory_allocated()
        if device == "cuda"
        else None,
    )
    print(results["environment"], info["held_out_cell_mae"])
    file.write_text(json.dumps(results, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    cli.add_argument(
        "--check",
        action="store_true",
        help="Replay saved scores without retraining or modifying results",
    )
    args = cli.parse_args()
    main(args.device, args.check)
