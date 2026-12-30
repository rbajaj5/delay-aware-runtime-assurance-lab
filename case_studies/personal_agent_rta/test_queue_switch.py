"""Scalar gate cross-check. Feedback is an explicit list of returned labels."""

import json
import unittest
from collections import deque

from queue_switch import FRESH, MODES, load, workload
from workload import ROOT, SCALE, H, N, Z

RESULTS = json.loads((ROOT / "queue_switch.json").read_bytes())
MODELS = load()[2]


def reference(jobs, missing, mode, policy, trace=None):
    start = {}
    owners = {}
    last = {}
    queues = [
        deque(sorted((a, i) for i, (w, a, _, _) in enumerate(jobs) if w == z))
        for z in range(Z)
    ]
    loss = count = 0.0
    alt = False
    checks = cleared = alternate = switches = 0
    history = []
    for t in range(H):
        prev = alt
        if (
            policy not in ("cp", "oldest", "amp")
            and count >= 2
            and abs(loss) > 0.02 * count
        ):
            alt = loss > 0
        switches += int(prev != alt)
        scores = {}
        responses = []
        for z, i in owners.items():
            age = t - start[i]
            k = jobs[i][2]
            scores[i] = [tab[k][min(7, last[i])][min(7, age)] for tab in MODELS[:2]]
            if not missing[t][i]:
                responses.append((i, False))
        pending = [
            i
            for z, i in owners.items()
            if missing[t][i] and queues[z] and queues[z][0][0] <= t
        ]
        if mode != "no_probe" and pending:
            priorities = [
                (
                    t - start[i]
                    if policy == "oldest" or (alt and policy == "fallback")
                    else scores[i][int(alt or policy == "amp")],
                    -i,
                )
                for i in pending
            ]
            pick = -max(priorities)[1]
            responses.append((pick, True))
            checks += 1
            alternate += alt
            history.append((t, pick, alt))
            if trace is not None:
                # Export only after dispatch. Ground truth never enters the ranking.
                trace.append(
                    {
                        "tick": t,
                        "agent": pick + 1,
                        "alternate": alt,
                        "mass": count,
                        "gap": loss / count if count else None,
                        "candidates": [
                            {
                                "agent": i + 1,
                                "workspace": z,
                                "kind": jobs[i][2],
                                "age": t - start[i],
                                "waiting": sum(a <= t for a, _ in queues[z]),
                                "cp": scores[i][0] / SCALE,
                                "amp": scores[i][1] / SCALE,
                                "free_audit": t >= start[i] + jobs[i][3],
                            }
                            for z, i in sorted(owners.items())
                            if i in pending
                        ],
                    }
                )
        error = obs = 0
        for i, probe in responses:
            z, _, _, duration = jobs[i]
            free = t >= start[i] + duration
            if free:
                del owners[z]
                cleared += probe
            else:
                last[i] = t - start[i]
            if (
                policy == "probe_only"
                and not probe
                or policy == "early_only"
                and t >= 9
            ):
                continue
            cp, amp = scores[i]
            error += (cp - SCALE * free) ** 2 - (amp - SCALE * free) ** 2
            obs += 1
        loss = 0.8 * loss + error / (SCALE * SCALE)
        count = 0.8 * count + obs
        for z, q in enumerate(queues):
            if z not in owners and q and q[0][0] <= t:
                _, i = q.popleft()
                start[i] = t
                last[i] = 0
                owners[z] = i
    return {
        "completed": sum(t + jobs[i][3] <= H for i, t in start.items()),
        "wait": sum(start.get(i, H) - job[1] for i, job in enumerate(jobs)),
        "checks": checks,
        "cleared": cleared,
        "alternate_checks": alternate,
        "switches": switches,
    }, history


class Checks(unittest.TestCase):
    def test_observable_feedback(self):
        self.assertEqual(RESULTS["seeds"], list(FRESH))
        for mode in MODES:
            batch = RESULTS["conditions"][mode]["metrics"]
            for index, seed in enumerate(FRESH):
                jobs, mask = workload(seed, mode)
                for arm in (
                    "switch",
                    "fallback",
                    "early_only",
                    "probe_only",
                    "cp",
                    "amp",
                    "oldest",
                ):
                    m, _ = reference(jobs, mask, mode, arm)
                    self.assertEqual(
                        m, {k: batch[arm][k][index] for k in m}, (seed, mode, arm)
                    )

    def test_unprobed_owner_cannot_change_next_choice(self):
        # Four grants at tick 8, no status from tick 9. Change the hidden
        # duration of a still unprobed job, not its type, ID or grant.
        jobs = [(i % 4, 8 if i < 4 else 9, i % 4, 4) for i in range(N)]
        mask = [[9 <= t < 24] * N for t in range(H)]
        for policy in ("switch", "fallback"):
            _, picks = reference(jobs, mask, "outage", policy)
            owner = next(i for i in range(4) if i not in [p[1] for p in picks[:2]])
            changed = jobs.copy()
            changed[owner] = (*jobs[owner][:3], 1)
            _, second = reference(changed, mask, "outage", policy)
            self.assertEqual(picks[:3], second[:3])
