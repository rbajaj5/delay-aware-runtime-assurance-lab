"""CPU checks on analytic limits, coupling and public records."""

import csv
import hashlib
import json
import math
import unittest
from pathlib import Path

import numpy as np
import torch

from collect import plan, speed, wasserstein
from compare import SETS, R
from exit_law import cell, directions, law, rectangle, walk, wedge_prob
from validate import viscosity


class Joint(unittest.TestCase):
    def test_limits(self):
        a, b, c = torch.tensor([1.0, 2.0, 0.0], dtype=torch.double)
        self.assertAlmostEqual(
            wedge_prob(a, b, c).item(), 1 - 2 * math.atan(0.5) / math.pi
        )
        self.assertAlmostEqual(wedge_prob(a, b, -a).item(), 2 / 3)
        self.assertAlmostEqual(wedge_prob(a, b, a).item(), 1.0)
        self.assertAlmostEqual(sum(rectangle()), 1.0)
        self.assertAlmostEqual(rectangle(0)[0], 0.25)
        self.assertAlmostEqual(
            wedge_prob(a, b, a * 0.999999999999).item(), 1.0, places=5
        )

    def test_degenerate(self):
        w = torch.eye(2)[None]
        z = torch.zeros(1, 1, 2)
        c = torch.ones(1, 2)
        with self.assertRaises(ValueError):
            cell(z, w, c * 0)
        with self.assertRaises(ValueError):
            cell(z, w * 0, c)
        n, b = cell(z, w, c)
        self.assertTrue(torch.equal(n[0, 0], -w[0]))
        with self.assertRaises(ValueError):
            walk(w, c * 0, torch.ones(2, 1, 2))

    def test_coupled_exits(self):
        n = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.double)
        b = n.new_tensor([[1.0, 2.0]])
        u = directions(4096, 2, 112, 64, "cpu", b.dtype)
        idx = walk(n, b, u)[0]
        self.assertTrue(torch.equal(idx, walk(n, b * 5, u)[0]))
        self.assertLess(
            abs(float(law(idx, 2)[0, 0]) - (1 - 2 * math.atan(0.5) / math.pi)), 0.03
        )
        both = walk(n[:, [0, 0]], b[:, [0, 0]], u)[0]
        self.assertTrue((both == 2).all())

    def test_distances(self):
        p = torch.tensor([[1.0, 0.0]])
        q = p.flip(1)
        self.assertAlmostEqual(speed(p, p).item(), 0)
        self.assertAlmostEqual(speed(p, q).item(), math.pi / 10, places=6)
        self.assertAlmostEqual(wasserstein(p, q, p, p).item(), 1.0)
        self.assertAlmostEqual(wasserstein(p, q, p, q).item(), 0.0)

    def test_viscosity(self):
        rows = viscosity()
        y = [r["delta_from_cone"] for r in rows]
        self.assertTrue(all(a > b > 0 for a, b in zip(y, y[1:])))
        self.assertLess(max(r["residual"] for r in rows), 1e-9)
        self.assertLess(y[-1], 1e-7)

    def test_independence(self):
        self.assertFalse(any("outcome" in s for s in SETS.values()))
        seen = set()
        for stage, t, d, m, arm, start, n in plan():
            if arm != "normal":
                continue
            ids = set(range(start, start + n))
            self.assertFalse(ids & seen)
            seen.update(ids)
        self.assertEqual(len(seen), 728)

    def test_results(self):
        reg = json.loads((R / "registry.json").read_text())
        for f, v in reg["spec"]["sha"].items():
            self.assertEqual(hashlib.sha256(Path(f).read_bytes()).hexdigest(), v)
        self.assertEqual(len(reg["runs"]), 33)
        for k, rec in reg["runs"].items():
            path = R / "records" / (k + ".npz")
            if path.exists():
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(), rec["sha"]
                )
            self.assertLess(rec["censor"], 0.01)
        with (R / "seed_mae.csv").open() as f:
            seeds = list(csv.DictReader(f))
        self.assertEqual(len(seeds), 936 * 4)
        with (R / "pairs.csv").open() as f:
            comparisons = list(csv.DictReader(f))
        self.assertEqual(sum(bool(r["holm"]) for r in comparisons), 3)
        for r in comparisons:
            rows = [q for q in seeds if q["group"] == r["group"] and q["h"] == r["h"]]
            diff = [float(q[r["ref"]]) - float(q[r["added"]]) for q in rows]
            self.assertEqual(len(diff), int(r["n"]))
            self.assertAlmostEqual(np.mean(diff), float(r["mae_gain"]))
        with (R / "compact.csv").open() as f:
            for r in csv.DictReader(f):
                self.assertAlmostEqual(
                    float(r["soft"]) - float(r["exits"]), float(r["gain"])
                )


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
