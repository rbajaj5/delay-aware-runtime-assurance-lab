"""Cross-check the published CUDA experiment on CPU, including both analytic limits."""

import csv
import json
import unittest

import torch

from compare import R
from resonance import DT, HOLD, REVIEW, SIGMAS, VOTES, WIDTH, D, auc_fpr
from resonance_check import STREAMS, mass, prob_hold
from shared_noise import FIXED, LIMIT, RHOS, SCENES, inputs, mix, vote
from shared_queues import DEV, TEST, load


def read_rows(name):
    with (R / f"correlation_{name}.csv").open() as file:
        rows = list(csv.DictReader(file))
    result = {(r["scene"], float(r["rho"]), float(r["sd"])): r for r in rows}
    assert len(result) == len(rows)
    return result


class SharedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = load("cpu")[LIMIT:]
        cls.sweep = read_rows("sweep")
        cls.primary = read_rows("primary")
        cls.meta = json.loads((R / "correlation_run.json").read_text())

    def test_records(self):
        self.assertTrue(set(TEST).isdisjoint(DEV + STREAMS))
        self.assertEqual(len(self.a), self.meta["n_test"])
        self.assertEqual(len(self.sweep), len(SCENES) * len(RHOS) * len(SIGMAS))
        self.assertEqual(len(self.primary), len(SCENES) * len(RHOS))
        for k, r in self.primary.items():
            self.assertEqual(k[2], FIXED)
            self.assertEqual(self.sweep[k], {j: r[j] for j in self.sweep[k]})
            ref = self.sweep[k[0], 0, 0]
            self.assertEqual(ref["miss_pct"], self.sweep[k[0], k[1], 0]["miss_pct"])
            self.assertEqual(ref["weak_auc"], self.sweep[k[0], k[1], 0]["weak_auc"])
            if k[1] == 1 and k[0] != "four":
                self.assertEqual(float(r["unanimous"]), 1)

    def test_margins_and_dispatch(self):
        one, x = inputs(self.a, "shared")
        many, x4 = inputs(self.a, "four")
        self.assertTrue(torch.equal(x, x4))
        self.assertTrue(torch.equal(many[:, :1], one))
        self.assertFalse(torch.equal(many[:, 0], many[:, 1]))
        self.assertTrue(torch.equal(inputs(self.a, "outage")[1][:, :2], self.a[:, :2]))
        self.assertTrue(torch.equal(inputs(self.a, "current")[1][:, :2], x[:, 2:]))
        self.assertEqual(float(self.sweep["current", 0, 0]["weak_auc"]), 1)
        z = torch.zeros((1, 1, VOTES))
        self.assertEqual(vote(torch.tensor([[-1.0, 0.0, 0.5, 1.0]]), z, 2).item(), 16)

    def test_noise_law(self):
        gen = torch.Generator().manual_seed(41)
        private = torch.randn((40000, 2), generator=gen, dtype=DT)
        shared = torch.randn((40000, 1), generator=gen, dtype=DT)
        for rho in RHOS:
            z = mix(shared, private, rho)
            self.assertAlmostEqual(float(torch.corrcoef(z.T)[0, 1]), rho, delta=0.015)
            self.assertAlmostEqual(float(z.std()), 1, delta=0.015)

    def test_filmed_ballots(self):
        for e in self.meta["examples"]:
            i = TEST.index(e["seed"]) * 1024 + e["pair"]
            self.assertAlmostEqual(e["margin"], self.a[i, 4].item() + REVIEW - D)
            bits = torch.tensor(e["bits"])
            self.assertEqual(bits.shape, (16, VOTES))
            if e["rho"] == 1:
                self.assertTrue((bits == bits[:, :1]).all())
            if e["rho"] == 0:
                self.assertFalse((bits == bits[:, :1]).all())

    def test_analytic_limits(self):
        m, x = inputs(self.a, "shared")
        m = m.flatten()
        f, alt, w, v = x.T
        late = w + REVIEW > D
        late_if_held = torch.where(alt < f, v, w) + REVIEW + HOLD > D
        weak = m.abs() <= WIDTH
        for rho, sd in [(0, 0), (0, FIXED), (1, FIXED)]:
            r = self.sweep["shared", rho, sd]
            if rho == 1:
                p = torch.special.ndtr(m / sd)
                pdf = torch.zeros((len(m), VOTES + 1), dtype=DT)
                pdf[:, 0], pdf[:, -1] = 1 - p, p
            else:
                pdf = mass(m, sd)
            h = torch.stack([pdf[weak & (late == b)].sum(0) for b in (False, True)])
            q = prob_hold(pdf, int(float(r["cut"])), float(r["tie"]))
            miss = 100 * (q * late_if_held + (1 - q) * late).mean().item()
            # Compare 64 finite trials to the exact expectation at the fitted cutoff.
            self.assertAlmostEqual(
                miss, float(r["miss_pct"]), delta=0.10 if sd else 1e-8
            )
            self.assertAlmostEqual(
                auc_fpr(h)[0].item(), float(r["weak_auc"]), delta=0.004 if sd else 1e-8
            )


if __name__ == "__main__":
    unittest.main()
