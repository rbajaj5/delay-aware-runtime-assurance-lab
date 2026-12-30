"""CPU verification of mechanics, causality and the saved CUDA results."""

import csv
import json
import unittest

import numpy as np
import torch

from beams import DEV, LIMIT, OUT, PILOT, TEST, TICKS, field
from compare_budget import auc, peak_score
from monitor import BUDGET, LEAD, SPLIT, arrival, forecast, onset


def rows(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class Model(unittest.TestCase):
    def test_uniform_and_sign(self):
        grid = torch.arange(64, dtype=torch.float64) * 2 * torch.pi / 64
        a, e, m = field(grid[None], 64)
        self.assertLess(float(e.abs().max()), 1e-12)
        x = grid + 0.001 * grid.sin()
        a, e, m = field(x[None], 64)
        self.assertLess(float(a @ grid.sin()), 0)
        self.assertAlmostEqual(float(m), 0.001, delta=0.00002)

    def test_clock_and_supersession(self):
        t = arrival(torch.tensor([[0, 5, 0, 1, 0, 0, 0, 0, 0, 0]]))
        self.assertEqual(t[0].tolist(), [0, 6, 6, 7, 7, 7, 7, 7, 8, 9])
        score = torch.tensor([[[1, 30, 5, 7, 7, 7, 7, 7, 8, 9]]])
        self.assertEqual(float(peak_score(score, t, torch.tensor([10]))), 5)
        self.assertEqual(float(peak_score(score, t, torch.tensor([9]))), 1)

    def test_no_future_and_hold_cap(self):
        x = torch.arange(12, dtype=torch.float64)[None, :]
        blind, a = forecast(x, x.long() + 8)
        self.assertTrue(torch.equal(forecast(x, x.long())[1], blind))
        self.assertAlmostEqual(a[0, -1].item(), 12.5)
        z = x.clone()
        z[:, 8:] = 100.0
        self.assertTrue(torch.equal(forecast(z, x.long() + 8)[1][:, :8], a[:, :8]))

    def test_crossing_and_ties(self):
        x = torch.tensor([[0.0, LIMIT, 0.14], [0.0, 0.1, 0.1]], dtype=torch.float64)
        self.assertEqual(onset(x).tolist(), [1, TICKS + 1])
        self.assertAlmostEqual(
            auc(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 3.0])).item(), 0.375
        )

    def test_numerical_checks(self):
        self.assertFalse(set(TEST) & set(PILOT + DEV))
        run = json.loads((OUT / "physics.json").read_text())
        for r in run["dispersion_checks"]:
            self.assertLess(abs(r["rate"] - r["expected"]), 0.002)
        self.assertEqual(run["label_disagreements"], 0)
        self.assertLess(run["energy_relative_peak_quantiles"][-1], 0.005)

    def test_monitor(self):
        for prefix in ("", "pilot/"):
            data = np.load(OUT / (prefix + "fields.npz"))
            a = data["amplitude"][SPLIT:]
            p = np.load(OUT / (prefix + "paired.npz"))
            cross = np.where(a >= LIMIT, np.arange(TICKS + 1), TICKS + 1).min(1)
            np.testing.assert_array_equal(cross, p["event_tick"])
            self.assertTrue((p["arrival"] >= np.arange(TICKS + 1)).all())
            y = cross <= TICKS
            for r in rows(prefix + "selected"):
                k = (r["arm"] + " " + r["kind"] + " " + r["rho"]).strip()
                v = p[k]
                self.assertLessEqual(float(r["dev_fpr"]), BUDGET + 1e-9)
                for i, name in enumerate(("timely", "lead", "fpr", "before", "early")):
                    self.assertAlmostEqual(
                        float(r["test_" + name]), v[~y if i == 2 else y, i].mean()
                    )
                if r["kind"] != "vote":
                    first = p[k + " first"]
                    np.testing.assert_array_equal(v[y, 0], cross[y] - first[y] >= LEAD)
                    np.testing.assert_array_equal(v[~y, 2], first[~y] <= TICKS)
            if not prefix:
                self.assertEqual(y.sum(), 2077)

    def test_replay(self):
        p = np.load(OUT / "replay.npz")
        example = int(p["index"])
        self.assertEqual(example, 3333)
        self.assertEqual(np.flatnonzero(p["amplitude"] >= LIMIT)[0], 30)
        self.assertEqual(p["phase"].shape, (441, 512, 2))
        self.assertTrue((p["votes"][-1].sum(1) % 32 == 0).all())
        t = p["arrival"]
        valid = np.r_[t[1:] > t[:-1], True]
        first = t[(p["votes"][1].sum(1) >= 2) & valid].min()
        self.assertEqual(
            first, np.load(OUT / "paired.npz")["aware vote 0.5 first"][example]
        )

    def test_saved_curves(self):
        r = rows("ranking")
        self.assertEqual(len(r), 41)
        self.assertEqual(len({x["last_report_auc"] for x in r if x["sd"] == "0.0"}), 1)
        matched = next(r for r in rows("same_cut") if r["arm"] == "aware")
        selected = next(
            r for r in rows("selected") if r["arm"] == "aware" and r["rho"] == "0.5"
        )
        self.assertAlmostEqual(float(matched["timely"]), float(selected["test_timely"]))


if __name__ == "__main__":
    unittest.main()
