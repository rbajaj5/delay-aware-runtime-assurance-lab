"""Independent integer dispatcher, ATIF replay audit and workload checks."""

import hashlib
import json
import unittest
from collections import Counter, deque
from statistics import mean

from workload import (
    ARMS,
    KINDS,
    MODES,
    NS,
    RELEASE,
    ROOT,
    TEST,
    TRAIN,
    TTL,
    H,
    N,
    Z,
    inputs,
)

DATA = json.loads((ROOT / "results.json").read_bytes())
FIT = DATA["fit"]


def simulate(jobs, drop, mode, arm):
    starts = {}
    held = set()
    last = [0] * N
    queues = [
        deque(sorted((a, i) for i, (w, a, _, _) in enumerate(jobs) if w == z))
        for z in range(Z)
    ]
    checks = cleared = early_release = violations = overlap_ticks = 0
    table = FIT["tables"].get(arm, FIT["tables"]["tensor"])
    for t in range(H):
        busy = {i for i, s in starts.items() if s + jobs[i][3] > t}
        held = {i for i in held if drop[t][i]}
        for i in busy:
            if not drop[t][i]:
                held.add(i)
                last[i] = min(t - starts[i], 7)
        eligible = []
        for i in sorted(held):
            if not drop[t][i]:
                continue
            z, _, k, _ = jobs[i]
            age = t - starts[i]
            p = table[k][last[i]][min(7, age)]
            if (arm == "timeout" and age >= TTL) or (arm == "predict" and p >= RELEASE):
                early_release += int(i in busy)
                held.remove(i)
            elif queues[z] and queues[z][0][0] <= t:
                eligible.append((age if arm == "oldest" else p, -i))
        if (
            eligible
            and mode != "no_probe"
            and arm in ("oldest", "tensor", "empirical", "full")
        ):
            i = -max(eligible)[1]
            checks += 1
            if i in busy:
                last[i] = min(7, t - starts[i])
            else:
                cleared += 1
                held.remove(i)
        taken = {jobs[i][0] for i in held}
        actual = Counter(jobs[i][0] for i in busy)
        for z, q in enumerate(queues):
            if z not in taken and q and q[0][0] <= t:
                _, i = q.popleft()
                starts[i] = t
                held.add(i)
                violations += int(actual[z] > 0)
                actual[z] += 1
        overlap_ticks += sum(c > 1 for c in actual.values())
    return dict(
        completed=sum(s + jobs[i][3] <= H for i, s in starts.items()),
        wait=sum(starts.get(i, H) - job[1] for i, job in enumerate(jobs)),
        violations=violations,
        overlap_ticks=overlap_ticks,
        checks=checks,
        cleared=cleared,
        early_release=early_release,
    )


class Tests(unittest.TestCase):
    def test_scalar(self):
        for mode in MODES:
            for b, seed in enumerate(TEST):
                jobs, drop = inputs(seed, mode)
                for arm in ARMS:
                    expected = simulate(jobs, drop, mode, arm)
                    actual = {
                        k: v[b] for k, v in DATA["modes"][mode]["metrics"][arm].items()
                    }
                    self.assertEqual(expected, actual, (seed, mode, arm))

    def test_matched(self):
        self.assertFalse(set(TRAIN) & set(TEST))
        raw = (ROOT / "calibration.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), FIT["source_sha256"])
        self.assertEqual(
            json.loads(raw),
            [
                [s, i, k, d]
                for s in TRAIN
                for i, (_, _, k, d) in enumerate(inputs(s, "clean")[0])
            ],
        )
        for seed in TEST:
            jobs, drop = inputs(seed, "outage")
            for mode in ("reversed", "iid", "no_probe"):
                other, tape = inputs(seed, mode)
                self.assertEqual(drop, tape)
                self.assertEqual([r[:3] for r in jobs], [r[:3] for r in other])
        self.assertEqual(DATA["seeds"], list(TEST))

    def test_summary_and_controls(self):
        for mode, block in DATA["modes"].items():
            metrics = block["metrics"]
            for arm, m in metrics.items():
                summary = block["means"][arm]
                for k, v in m.items():
                    self.assertEqual(mean(v), summary[k])
                self.assertEqual(
                    sum(v > 0 for v in m["violations"]), summary["any_violation"]
                )
                if arm not in ("timeout", "predict"):
                    self.assertEqual(max(m["violations"] + m["overlap_ticks"]), 0)
                if (
                    mode == "clean"
                    or mode == "no_probe"
                    and arm not in ("timeout", "predict")
                ):
                    self.assertEqual(m, metrics["hold"])
                if mode == "outage" and arm in (
                    "tensor",
                    "oldest",
                    "empirical",
                    "full",
                ):
                    self.assertEqual(set(m["checks"]), {15})
                if arm != "tensor":
                    summary = block["tensor_minus"][arm]
                    diff = [
                        a - b
                        for a, b in zip(metrics["tensor"]["completed"], m["completed"])
                    ]
                    self.assertEqual(mean(diff), summary["delta"])
                    self.assertEqual(sum(v > 0 for v in diff), summary["wins"])

    def test_reconstruct(self):
        jobs, drop = inputs(TEST.start, "outage")
        for arm in ARMS:
            rows = [
                json.loads(s)
                for s in (ROOT / f"traces/{arm}.atif.jsonl").read_bytes().splitlines()
            ]
            self.assertEqual(rows[0]["meta"]["schema_version"], "ATIF-v2.0")
            frames = sorted(
                (
                    r["extension"]["data"]
                    for r in rows
                    if r["type"] == "extension" and r["extension"]["namespace"] == NS
                ),
                key=lambda f: f["tick"],
            )
            self.assertEqual(len(frames), H)
            calls = {}
            for r in rows:
                if r["type"] == "step":
                    (a,) = r["step"]["actions"]
                    i = a["arguments"]["agent"]
                    z, t, k, _ = jobs[i]
                    self.assertNotIn(i, calls)
                    self.assertEqual(
                        a["arguments"], dict(agent=i, workspace=z, job=KINDS[k])
                    )
                    self.assertEqual(int(a["start_time"][17:19]), t)
                    calls[i] = int(a["end_time"][17:19]) if a.get("output") else -1
            self.assertEqual(len(calls), N)
            active = set()
            violations = completed = 0
            for t, f in enumerate(frames):
                self.assertEqual(t, f["tick"])
                self.assertEqual(
                    f["reports"],
                    [None if drop[t][i] else int(i in active) for i in range(N)],
                )
                self.assertEqual(sorted(active), f["audit"]["active_before"])
                self.assertLessEqual(len(f["probe"]), 1)
                self.assertEqual(set(f["clear"]), set(f["probe"]) - active)
                grants = {i for i, s in calls.items() if s == t}
                self.assertEqual(sorted(grants), f["grants"])
                for i in grants:
                    violations += any(jobs[i][0] == jobs[o][0] for o in active)
                    active.add(i)
                ends = {i for i in active if calls[i] + jobs[i][3] == t + 1}
                self.assertEqual(sorted(ends), f["audit"]["finished_at_end"])
                active -= ends
                completed += len(ends)
            stats = DATA["modes"]["outage"]["metrics"][arm]
            self.assertEqual(violations, stats["violations"][0])
            self.assertEqual(completed, stats["completed"][0])
