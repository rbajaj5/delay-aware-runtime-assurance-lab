"""Audit the retained 16-drone fleet evidence without running the physics engine."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "experiments/20261027_gpu_fleet_scaleup/evidence_v2"
PROFILES = ("timely", "lost_ack", "telemetry_outage")
POLICIES = ("timeout_only", "queue_aware")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay_events(events, pads, drones, duration):
    """Observe physical commitments independently of the controller's RELEASE."""
    pending = defaultdict(set)
    owners, assigned, finished, disarmed = {}, set(), set(), set()
    early = []
    last_time = 0
    for e in events:
        t, kind, i = e["t"], e["event"], e["drone"]
        require(last_time <= t <= duration and 0 <= i < drones, "invalid time or id")
        last_time = t
        p = i % pads
        if kind == "GRANT":
            require(e["pad"] == p and i not in assigned and p not in owners, "invalid grant")
            if pending[p]:
                early.append((t, p, i, sorted(pending[p])))
            pending[p].add(i)
            assigned.add(i)
            owners[p] = i
        elif kind == "RELEASE":
            require(owners.pop(p, None) == i, "wrong owner")
            require(e["reason"] == "TIMEOUT" or
                    (e["reason"] == "VERIFIED" and i in finished), "invalid release")
        elif kind == "FINISH":
            require(i in pending[p] and i not in disarmed, "unmatched finish")
            pending[p].remove(i)
            finished.add(i)
        elif kind == "DISARM":
            disarmed.add(i)
        else:
            require(kind in ("START", "LANDED", "DEPART") and i in pending[p],
                    "unknown or unassigned movement")
    # A later DISARM supersedes FINISHED in the simulator's final mode count.
    return early, len(finished - disarmed)


def read_trace(profile, policy):
    with gzip.open(DATA / f"{profile}_{policy}.json.gz", "rt") as f:
        return json.load(f)


def check_positions(record, trace, cfg):
    frames = trace["frames"]
    dt, pads = cfg["control_dt_s"], cfg["pad_count"]
    require(trace["events"] == record["events"], "trace/event mismatch")
    require(len(frames) == 1 + round(cfg["duration_s"] / dt), "missing samples")
    first = None
    for k, f in enumerate(frames):
        require(abs(f["t"] - k * dt) < 1e-7, "sample clock mismatch")
        require(len(f["position"]) == cfg["drone_count"], "missing drone")
        # Pad centers and zone definition from evidence_v2/source/{model,simulate}.py.
        zones = [[] for _ in range(pads)]
        for i, (x, y, z) in enumerate(f["position"]):
            require(all(map(math.isfinite, (x, y, z))), "invalid position")
            if z < 0.70:
                for p in range(pads):
                    if math.hypot(x - 5 * (p - (pads - 1) / 2), y) < 0.85:
                        zones[p].append(i)
        require(zones == f["occupancy"], "pad occupancy differs from positions")
        conflicts = sum(len(zone) > 1 for zone in zones)
        require(conflicts == f["conflict_pads"], "conflict count mismatch")
        if first is None and conflicts:
            first = f["t"]
    require((first is not None) == record["conflict_episode"], "episode conflict mismatch")
    require(frames[-1]["completed"] == record["completed"], "final count mismatch")
    return first


def summarize(data):
    cfg = data["config"]
    require((cfg["drone_count"], cfg["pad_count"]) == (16, 4), "wrong fleet")
    seeds = range(cfg["seed_start"], cfg["seed_start"] + cfg["seed_count"])
    records = {}
    for e in data["episodes"]:
        key = (e["profile"], e["policy"], e["seed"])
        require(key not in records, "duplicate episode")
        records[key] = e
    expected = {(p, a, s) for p in PROFILES for a in POLICIES for s in seeds}
    require(records.keys() == expected and len(expected) == data["nworld"], "episode coverage")
    rows = []
    for profile in PROFILES:
        for seed in seeds:
            pair = [records[profile, a, seed] for a in POLICIES]
            digest = pair[0]["input_sha256"]
            require(len(digest) == 64 and digest == pair[1]["input_sha256"], "unmatched input")
            for e in pair:
                policy = e["policy"]
                early, completed = replay_events(e["events"], cfg["pad_count"],
                                                 cfg["drone_count"], cfg["duration_s"])
                require(completed == e["completed"] and completed + e["unfinished"] == 16,
                        "final state mismatch")
                require(policy != "queue_aware" or not early, "early queue-aware grant")
                checked = seed == cfg["seed_start"]
                first = check_positions(e, read_trace(profile, policy), cfg) if checked else None
                rows.append(dict(profile=profile, seed=seed, policy=policy,
                                 early_grants=len(early), conflict=int(e["conflict_episode"]),
                                 completed=completed, unfinished=e["unfinished"],
                                 positions_checked=checked,
                                 first_conflict_s=first if first is not None else "",
                                 input_sha256=digest))
    return rows


def report(rows, aggregates):
    lines = ["profile            policy         early grants   conflict runs   mean finished"]
    require(len(aggregates) == len(PROFILES) * len(POLICIES), "aggregate coverage")
    for p in PROFILES:
        for a in POLICIES:
            group = [r for r in rows if r["profile"] == p and r["policy"] == a]
            n = len(group)
            conflicts = sum(r["conflict"] for r in group)
            early = sum(r["early_grants"] for r in group)
            mean = statistics.mean(r["completed"] for r in group)
            old = [r for r in aggregates if r["profile"] == p and r["policy"] == a]
            require(len(old) == 1 and (n, conflicts, mean) ==
                    (old[0]["n"], old[0]["conflict_episodes"], old[0]["mean_completed"]),
                    "published aggregate mismatch")
            lines.append(f"{p:18} {a:14} {early:5}          {conflicts}/{n}             {mean:5.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="write a new per-episode file, never overwrite")
    args = parser.parse_args()
    result = summarize(json.loads((DATA / "summary.json").read_text()))
    print(report(result, json.loads((DATA / "aggregates.json").read_text())))
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(result)
