import csv
import unittest
from itertools import combinations

import numpy as np
import torch

import probe
import recall
import tables as t
from domains import compare


class Audit(unittest.TestCase):
    def setUp(self):
        flags = np.load(t.SOURCE / "challenge.npz")["double"]
        self.x = t.histogram(t.records(flags))[57]

    def test_four_bit_witnesses(self):
        # Compute all six two-way tables directly, without Fourier inversion.
        def pairs(x):
            return [
                np.bincount(t.BITS[:, i] * 2 + t.BITS[:, j], weights=x, minlength=4)
                for i, j in combinations(range(4), 2)
            ]

        with (t.HERE / "witnesses.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["event"] == "needs_both"]
        for label, target in (("low", 0), ("observed", 6), ("high", 8)):
            x = np.array([int(r[label]) for r in rows])
            np.testing.assert_array_equal(pairs(x), pairs(self.x))
            self.assertEqual(x @ t.BOTH, target)
            self.assertEqual(x @ t.COST, 1)
        a, _, c, d = t.BITS.T
        cover = (a == c) & (c != d)
        self.assertTrue((cover >= t.BOTH).all())
        self.assertEqual(self.x @ cover, 8)
        np.testing.assert_array_equal(
            4 * cover,
            1
            + (1 - 2 * a) * (1 - 2 * c)
            - (1 - 2 * a) * (1 - 2 * d)
            - (1 - 2 * c) * (1 - 2 * d),
        )

    def test_all_predicates(self):
        err = np.arange(-6, 10)
        predicates = (np.arange(65536)[:, None] >> np.arange(16)) & 1
        self.assertEqual(t.max_query_error(err), abs(predicates @ err).max())

    def test_sensitivity_and_choices(self):
        np.testing.assert_array_equal(t.WALSH.T @ t.WALSH, np.eye(16))
        self.assertEqual(np.linalg.norm(t.PAIR, 1), 11 / 4)
        np.testing.assert_array_equal(t.WALSH.T @ (t.WALSH @ self.x), self.x)
        for delta in np.eye(16, dtype=int):
            p, _ = t.selection(self.x, self.x, eps=0.1)
            q, _ = t.selection(self.x + delta, self.x, eps=0.1)
            self.assertLessEqual(np.max(abs(np.log(p / q))), 0.1 + 1e-12)

    def test_null_and_uniform_limit(self):
        r = torch.arange(1, 17, dtype=torch.float64)
        for profile in probe.PROFILES:
            self.assertTrue(
                torch.equal(probe.scales(profile, 1.0, 47, r), torch.ones_like(r))
            )
            self.assertTrue(
                torch.equal(probe.scales(profile, 2.0, 0, r), torch.ones_like(r))
            )
        x = probe.design("cpu")
        y, _, sample, *_ = probe.targets("cpu")
        pred, rows = probe.fit(x, y, "uniform", 1.0, 0.1, sample)
        self.assertEqual(pred.shape, (80, 16))
        self.assertTrue(all(r["optimum"] >= 0 for r in rows))
        self.assertTrue(all(r["rank"] <= 7 for r in rows))

    def test_drain_and_same_tick(self):
        # Two identical offers per tick. All six admitted before first completion
        # when pending commitments are ignored. No expiry.
        ids = np.zeros((6, 2, 2), dtype=int)
        life = np.ones_like(ids, dtype=float)
        for aware, expected in ((True, 1), (False, 6)):
            r = recall.simulate(ids, life, 0.346, aware, 0.0)
            self.assertEqual(r["completed"], expected)
            self.assertEqual(r["pending_duplicates"], expected - 1)
            self.assertEqual(r["after_expiry"], 0)
        # Delay longer than the observation window.
        self.assertEqual(
            recall.simulate(ids[:1], life[:1], 0.346, True, 0.0)["completed"], 1
        )

    def test_expiry_not_a_duplicate(self):
        ids = np.array([[[0, 0]], [[1, 1]], [[0, 0]]])
        r = recall.simulate(ids, np.zeros_like(ids), 0.346, True, 0.01, delay=1)
        self.assertEqual(
            (r["first_admissions"], r["after_expiry"], r["pending_duplicates"]),
            (2, 1, 0),
        )

    def test_uniform_and_reduction(self):
        r = recall.simulate(*recall.offers(0.1, n=64, ticks=80), 0.1, True, 0.01)
        self.assertAlmostEqual(r["brier_two"], r["brier_one"])
        with (t.HERE / "reduced.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertLess(abs(float(row["difference"])), 4 * float(row["mc_se"]))

    def test_poisoned_pair_rejected(self):
        rows = [{"i": 0, "a": i, "c": 0, "tape": i} for i in range(2)]
        with self.assertRaises(AssertionError):
            compare(rows, (0, 1), "a", "i", lambda r: False, "c", ["tape"])


if __name__ == "__main__":
    unittest.main()
