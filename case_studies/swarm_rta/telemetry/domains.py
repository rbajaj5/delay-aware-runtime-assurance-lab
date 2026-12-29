"""Rebuild paired, domain-specific telemetry from sibling public repositories."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tables import SOURCE, write


def compare(rows, arms, arm_field, key, adverse, burden, inputs=()):
    pairs = defaultdict(dict)
    for r in rows:
        arm = r[arm_field]
        if arm in arms:
            cell = pairs[r[key]]
            assert arm not in cell
            cell[arm] = r
    result = []
    for cell in pairs.values():
        assert set(cell) == set(arms)
        a, b = (cell[arm] for arm in arms)
        assert all(a[k] == b[k] for k in inputs)
        result.append(
            [int(adverse(a)), int(adverse(b)), float(a[burden]), float(b[burden])]
        )
    data = np.array(result)
    assert np.isfinite(data).all()
    before, after, c0, c1 = data.T
    return {
        "n": len(data),
        "before": int(before.sum()),
        "after": int(after.sum()),
        "resolved": int((before > after).sum()),
        "introduced": int((before < after).sum()),
        "mean_before": round(c0.mean(), 6),
        "mean_after": round(c1.mean(), 6),
    }


def run(root, ball):
    entries, sources = [], []

    def read(path):
        f = root / path
        sources.append(
            {"source": path, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
        )
        with f.open(encoding="utf-8", newline="") as fp:
            return json.load(fp) if f.suffix == ".json" else list(csv.DictReader(fp))

    def save(
        study,
        profile,
        arms,
        flag,
        cost,
        records,
        adverse,
        keys,
        column="policy",
        index="seed",
    ):
        stats = compare(records, arms, column, index, adverse, cost, keys)
        entries.append(
            dict(
                study=study,
                profile=profile,
                baseline=arms[0],
                alternative=arms[1],
                adverse=flag,
                burden=cost,
                **stats,
            )
        )

    def by_profile(study, rows, arms, flag, cost, adverse, keys, column="policy"):
        for profile in sorted({r["profile"] for r in rows}):
            save(
                study,
                profile,
                arms,
                flag,
                cost,
                [r for r in rows if r["profile"] == profile],
                adverse,
                keys,
                column,
            )

    tray = read("neural-hanzi/examples/tray_handoff/evidence/summary.json")["episodes"]
    by_profile(
        "tray",
        tray,
        ("timeout", "queue_aware"),
        "drop",
        "retention_after_issue_s",
        lambda r: r["drop_episode"],
        ("input_sha256",),
    )
    garden = read("humanoid-gardening-queues/memory_study/output/summaries.json")
    by_profile(
        "water",
        garden,
        ("memory_only", "queue_aware"),
        "excess>0ml",
        "hold_time_s",
        lambda r: r["excess_ml"] > 0,
        ("input_tape_sha256",),
    )
    for r in garden:
        if r["policy"] == "queue_aware" and r["profile"] == "observation_outage":
            assert r["shortfall_ml"] == 120 and not r["task_success"]
    reach = read("humanoid-laundry-queues/output/episode_results.csv")
    by_profile(
        "reach",
        reach,
        ("independent", "coherent"),
        "peak_tilt>2deg",
        "first_reach_s",
        lambda r: float(r["max_base_tilt_deg"]) > 2,
        ("command_sha256", "delay_sha256", "force_sha256"),
        "arm",
    )
    for name in ("immediate", "delayed"):
        task = read(
            "humanoid-laundry-queues/laundry_task/output/laundry_cuda_" + name + ".json"
        )
        s = task["summary"]
        assert s["success"] and len(s["completed_skills"]) == 5
        print(
            "washer",
            name,
            s["completion_time_s"],
            "s",
            s["duplicates_blocked"],
            "blocked",
        )

    with ball.open(newline="") as f:
        basketball = list(csv.DictReader(f))
    sources.append(
        {"source": ball.name, "sha256": hashlib.sha256(ball.read_bytes()).hexdigest()}
    )
    save(
        "basketball",
        "all",
        ("tracking_separation_only", "conditioning_aware_rta"),
        "hidden_collapse",
        "hold_steps",
        basketball,
        lambda r: int(r["hidden_collapse_steps"]) > 0,
        ("minimum_commanded_scale", "commanded_shear", "commanded_rotation_rad"),
        "arm",
        "episode",
    )
    assert entries[-1]["n"] == 4096 and entries[-1]["before"] == 2992
    fleet = json.loads((SOURCE.parent / "fleet_interactions/batch.json").read_text())
    for mode, data in fleet["results"].items():
        records = [
            {
                "seed": i,
                "policy": arm,
                "conflict": n,
                "waiting_ticks": cols["waiting_ticks"][i],
            }
            for arm, cols in data.items()
            for i, n in enumerate(cols["conflict_ticks"])
        ]
        save(
            "fleet",
            mode,
            ("zero", "queue"),
            "overlap",
            "waiting_ticks",
            records,
            lambda r: r["conflict"] > 0,
            (),
        )
    write("domains.csv", entries)
    write("sources.csv", sources)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("siblings", type=Path, help="parent of the three sibling checkouts")
    p.add_argument("basketball", type=Path, help="v1 basketball_episode_results.csv")
    args = p.parse_args()
    run(args.siblings.resolve(), args.basketball.resolve())
