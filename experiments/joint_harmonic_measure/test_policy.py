"""Independent cost, pairing and counterfactual checks for the queue monitor."""

import csv
import unittest

import numpy as np
import torch

from compare import R
from passage import solve
from passage_policy import ARMS, decide, execute, observe, swap_halves
from passage_replay import fifo, rows


def records(name):
    with (R / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


class PolicyTests(unittest.TestCase):
    def test_simulated_switch_against_scalar_fifo(self):
        rng = np.random.default_rng(86)
        w = rng.exponential(size=(6, 6, 16))
        old = rng.exponential(size=w.shape)
        obs = observe(
            torch.tensor(old), torch.tensor(w), torch.tensor(rng.random(w.shape)), 0.5
        )
        for x in (obs, torch.tensor(w)):
            y = swap_halves(x)
            self.assertTrue(torch.equal(swap_halves(y), x))
            targets = [
                fifo(np.concatenate((a[3:], a[:3])))[0][-1, -1]
                for a in x.numpy().transpose(2, 0, 1)
            ]
            np.testing.assert_allclose(solve(y, False), targets)

    def test_observation_and_deadline_edges(self):
        a = torch.tensor([3.0, 8.0, 8.0])
        b = torch.tensor([6.0, 1.0, 2.0])
        seen = observe(a, b, torch.tensor([0.0, 0.5, 0.9]), 0.5)
        self.assertEqual(seen.tolist(), [6, 8, 8])
        self.assertEqual(
            observe(a, b, torch.tensor([0.0, 0.5, 0.9]), 0.0).tolist(), a.tolist()
        )
        held, swap = decide("queue", a, a, seen, torch.tensor([0.0, 8.0, 1.0]), 7, 1, 2)
        self.assertEqual(held.tolist(), [False, True, True])
        self.assertEqual(swap.tolist(), [False, False, True])
        self.assertEqual(execute("queue", held, swap, a, b, 1, 2).tolist(), [4, 11, 5])

    def test_all_released_rows_without_torch_policy(self):
        # Rebuild all outcomes in NumPy from the two possible finishes.
        blocks = {}
        for row in records("policy_pairs"):
            key = (row["cohort"], float(row["visible"]))
            blocks.setdefault(key, []).append(row)
        self.assertEqual(len(blocks), 6)
        profiles = records("policy_summary")
        self.assertEqual(len(profiles), 216)
        raw = rows()
        for (group, v), cases in blocks.items():
            self.assertEqual([int(r["pair"]) for r in cases], list(range(1024)))

            def col(k, cases=cases):
                return np.array([float(r[k]) for r in cases])

            act, flip = col("actual"), col("alt_actual")
            f, g = col("forecast"), col("alternative")
            for other in (0.0, 0.5, 1.0):
                np.testing.assert_array_equal(
                    act, [float(x["actual"]) for x in blocks[group, other]]
                )
                np.testing.assert_array_equal(
                    flip, [float(x["alt_actual"]) for x in blocks[group, other]]
                )
            if group == "replay":
                np.testing.assert_allclose(act, raw[:, 1])
            if v == 1:
                np.testing.assert_array_equal(act, f)
                np.testing.assert_array_equal(flip, g)
            if not v:
                np.testing.assert_array_equal(f, col("original"))
            for r in profiles:
                if (r["cohort"], float(r["visible"])) != (group, v):
                    continue
                arm = r["arm"]
                self.assertIn(arm, ARMS)
                d, c, h = [int(r[k]) for k in ("deadline", "review", "hold")]
                gate = {"original": col("original"), "old_path": col("old_path")}.get(
                    arm, f
                )
                wait = (gate > d - c) | (arm == "always")
                if arm == "fifo":
                    wait[:] = False
                switch = wait & (g < f) & (arm != "hold_only")
                t = np.where(switch, flip, act) + c * (arm != "fifo") + h * wait
                if d == 2020 and c == 1:
                    np.testing.assert_allclose(t, col(arm + "_finish"))
                    np.testing.assert_array_equal(wait, col(arm + "_held"))
                    np.testing.assert_array_equal(switch, col(arm + "_swap"))
                for key, val in [
                    ("misses", t > d),
                    ("held", wait),
                    ("swapped", switch),
                    ("saved", (act > d) & (t <= d)),
                    ("harmed", (act <= d) & (t > d)),
                ]:
                    self.assertEqual(int(r[key]), int(val.sum()))
                self.assertAlmostEqual(
                    float(r["jobs_per_1000"]), 512000 * len(t) / t.sum()
                )
                self.assertAlmostEqual(
                    float(r["throughput_pct"]), 100 * (act.sum() / t.sum() - 1)
                )
                self.assertAlmostEqual(
                    float(r["net_pp"]), 100 * ((act > d).mean() - (t > d).mean())
                )


if __name__ == "__main__":
    unittest.main()
