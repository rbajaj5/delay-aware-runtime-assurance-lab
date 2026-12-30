"""Cross-check the measurement, counterfactual labels and release calculations."""

import csv
import json
import math
import unittest

import numpy as np
import torch
from scipy.stats import rankdata

from compare import R
from resonance import (
    DT,
    HOLD,
    REPS,
    REVIEW,
    TARGET,
    WIDTH,
    D,
    auc_fpr,
    monitor,
    outcomes,
    rule,
)
from resonance_check import STREAMS, mass, prob_hold


def load(name):
    with (R / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


class SensorTests(unittest.TestCase):
    def test_ties(self):
        hist = torch.tensor([[2, 6, 2], [0, 2, 8]])
        auc, recall = auc_fpr(hist)
        self.assertAlmostEqual(float(auc), 0.82)
        self.assertAlmostEqual(float(recall), 0.4)
        s = torch.ones((4, 2), dtype=DT)
        cut, p = rule(s, torch.tensor([True, True, False, False]))
        self.assertEqual(cut, 1)
        self.assertAlmostEqual(p, TARGET)
        self.assertEqual(monitor(s, torch.zeros_like(s), cut, p).sum(), 8)

    def test_probability(self):
        m = torch.tensor([-80.0, 0.0, 80.0], dtype=DT)
        pdf = mass(m, 2)
        self.assertAlmostEqual(pdf[1, 16].item(), math.comb(32, 16) / 2**32)
        t = prob_hold(pdf, 16, 0.5)
        torch.testing.assert_close(t, torch.tensor([0.0, 0.5, 1.0], dtype=DT))
        self.assertEqual(mass(m, 0)[1, 0].item(), 1.0)

    def test_actions_ignore_unseen_better_finish(self):
        x = torch.tensor([[2022, 2023, 2030, 2000], [2022, 2021, 2000, 2030]], dtype=DT)
        hold = torch.tensor([[True, False], [True, False]])
        self.assertEqual(outcomes(x, hold).tolist(), [[2033, 2031], [2033, 2001]])

    def test_saved_results(self):
        runs = load("resonance_pairs")
        metrics = load("resonance")
        meta = json.loads((R / "resonance_run.json").read_text())
        votes = [r for r in metrics if r["kind"] == "votes"]
        best = max(votes, key=lambda r: float(r["dev_weak_auc"]))
        self.assertEqual(float(best["sigma"]), meta["selected_sigma"])
        self.assertEqual(len({(r["seed"], r["pair"]) for r in runs}), 4096)
        self.assertTrue(set(meta["test_seeds"]).isdisjoint(STREAMS))

        def col(k):
            return np.array([float(r[k]) for r in runs])

        risk = col("forecast") + REVIEW - D
        late = col("actual") + REVIEW > D
        weak = np.abs(risk) <= WIDTH
        decisions = np.array([list(map(int, r["votes"].split())) for r in runs])
        self.assertEqual(decisions.shape, (len(runs), REPS))
        for mask, prefix in [
            (weak, "weak"),
            (np.ones_like(weak), "all"),
            (weak & (risk <= 0), "below"),
        ]:
            y = np.repeat(late[mask], REPS)
            n = y.sum()
            u = rankdata(decisions[mask].flatten())[y].sum() - n * (n + 1) / 2
            self.assertAlmostEqual(u / (n * (len(y) - n)), float(best[prefix + "_auc"]))
        h = col("dither_holds")
        self.assertTrue(np.all((decisions > float(best["cut"])).sum(1) <= h))
        self.assertTrue(np.all((decisions >= float(best["cut"])).sum(1) >= h))
        t = (
            np.where(
                col("alternative") < col("forecast"), col("alt_actual"), col("actual")
            )
            + REVIEW
            + HOLD
        )
        np.testing.assert_array_equal(
            h * (t > D) + (REPS - h) * late, col("dither_misses")
        )
        self.assertAlmostEqual(h[late].mean() / REPS, float(best["tpr"]))
        self.assertAlmostEqual(h[~late].mean() / REPS, float(best["fpr"]))
        self.assertAlmostEqual(col("dither_misses").sum() / REPS, float(best["misses"]))
        self.assertEqual(
            int(np.where(risk > 0, t > D, late).sum()), meta["default"]["misses"]
        )


if __name__ == "__main__":
    unittest.main()
