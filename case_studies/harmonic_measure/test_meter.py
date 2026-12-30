"""Unit and replay checks. No GPU needed."""

import json
import math
import unittest
from pathlib import Path

import numpy as np
import torch

from forecast import FEATURES, fit, series
from geometry import coordinates, distances, exact_hits, probability
from learn import cka, make, probe, train
from run import sha


class Mathematics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        torch.set_num_threads(2)

    def test_metric(self):
        a, b, x, y = torch.tensor([1.0, 2.0, -3.0, 4.0], dtype=torch.double)
        kl, fr = distances(a, b, x, y)
        self.assertAlmostEqual(kl.item(), math.log(1 + 20 / 32))
        self.assertAlmostEqual(fr.item(), math.acosh(1 + 20 / 16) / math.sqrt(2))
        for r in [(x, y, a, b), (a * 3, b * 3, x * 3, y * 3), (a + 5, b, x + 5, y)]:
            torch.testing.assert_close(distances(*r), (kl, fr))
        self.assertEqual(distances(a, b, a, b)[0], 0)
        self.assertTrue(torch.isnan(distances(a, b, x, 0 * y)[0]))
        # Integrate log density ratio using equally spaced Cauchy quantiles.
        h = a + b * torch.tan(
            math.pi * ((torch.arange(50000, dtype=a.dtype) + 0.5) / 50000 - 0.5)
        )
        ratio = b * ((h - x) ** 2 + y * y) / (y * ((h - a) ** 2 + b * b))
        self.assertAlmostEqual(kl.item(), ratio.log().mean().item(), places=7)

    def test_hit_and_bridge_limits(self):
        a = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.double)
        self.assertEqual(probability(a, a * 0).tolist(), [0.0, 0.0, 1.0])
        self.assertEqual(probability(a, a * 0 + 1).tolist(), [0.25, 0.5, 0.75])
        with self.assertRaises(ValueError):
            probability(a, -a)
        h = exact_hits(a, torch.ones_like(a), 65536, torch.Generator().manual_seed(11))
        self.assertLess(
            ((h > 0).double().mean(1) - probability(a, a * 0 + 1)).abs().max(), 0.008
        )

    def test_gate_frame(self):
        z = torch.tensor([[[2.0, 3.0]]], dtype=torch.double)
        w = torch.tensor([[[3.0, 0.0]]], dtype=z.dtype)
        c = torch.tensor([[-3.0]], dtype=z.dtype)
        a, b = coordinates(z, w, c)
        self.assertEqual([a.item(), b.item()], [3, 1])
        with self.assertRaises(ValueError):
            coordinates(z, w * 0, c)
        for width in [2, 8]:
            z = torch.randn(4, 22, width, dtype=torch.double)
            w = torch.randn(4, 5, width, dtype=torch.double)
            c = torch.randn(4, 5, dtype=torch.double)
            a, b = coordinates(z, w, c)
            x, y = coordinates(z * 3, w / 3, c)
            torch.testing.assert_close(3 * a, x)
            torch.testing.assert_close(3 * b, y)
            torch.testing.assert_close(probability(a, b.abs()), probability(x, y.abs()))
            self.assertGreater(distances(a, b.abs(), x, y.abs())[0].median(), 0)
            torch.testing.assert_close(cka(z, 3 * z), torch.ones(4, dtype=z.dtype))

    def test_split_isolation(self):
        features = torch.randn(3, 768, 5)
        labels = torch.randn(3, 768)
        preds = probe(features, labels)
        labels[:, 384:] *= -1
        torch.testing.assert_close(preds, probe(features, labels))
        self.assertTrue(all("outcome" not in fields for fields in FEATURES.values()))
        x, y, side, *_ = make(7, "moons", 2, "shuffled_side")
        self.assertFalse(np.array_equal(y[256:512], side[256:512]))
        np.testing.assert_array_equal(y[512:], side[512:])

    def test_frozen(self):
        rows, _ = train("circles", 8, "frozen", [1, 2, 3], torch.device("cpu"), True)
        for row in rows:
            self.assertLess(row["fr"], 1e-10)
            self.assertAlmostEqual(row["hit"], row["angle"])
            self.assertLess(row["logit_error"], 1e-5)


ROOT = Path("results")


@unittest.skipUnless((ROOT / "manifest.json").exists(), "no retained sweep")
class Replay(unittest.TestCase):
    def test_extension(self):
        root = ROOT / "extension"
        if not root.exists():
            self.skipTest("primary sweep only")
        manifest = json.loads((root / "run.json").read_text())
        self.assertEqual(len(manifest["files"]), 5)
        for path, value in manifest["hashes"].items():
            self.assertEqual(sha(path), value)
        for path, block in manifest["files"].items():
            self.assertEqual(sha(root / path), block["sha256"])
            start = block["seed_start"]
            self.assertEqual(series(root / path)[0], list(range(start, start + 64)))

    def test_manifests(self):
        manifest = json.loads((ROOT / "manifest.json").read_text())
        self.assertEqual(len(manifest["blocks"]), 16)
        for path, value in manifest["spec"]["hashes"].items():
            self.assertEqual(sha(path), value)
        for path, value in manifest["files"].items():
            self.assertEqual(sha(ROOT / path), value)
        for d in (2, 8):
            frozen = json.loads((ROOT / f"frozen_{d}.json").read_text())
            for k, b in fit(ROOT, d).items():
                np.testing.assert_allclose(b["beta"], frozen[k]["beta"], atol=1e-9)

    def test_independence_and_controls(self):
        seen = set()
        for p in sorted(ROOT.glob("*_normal.csv")) + sorted(
            (ROOT / "extension").glob("*_normal.csv")
        ):
            seeds, x, y = series(p)
            self.assertEqual(len(seeds), 64)
            self.assertEqual(y.shape, (64, 11))
            self.assertFalse(set(seeds) & seen)
            seen.update(seeds)
            np.testing.assert_array_equal(x["hit"], x["angle"])
            self.assertEqual(x["excluded"].sum(), 0)
        for d in (2, 8):
            _, x, y = series(ROOT / f"test_moons_{d}_normal.csv")
            for arm in ("frozen", "shuffled_side"):
                _, c, z = series(ROOT / f"test_moons_{d}_{arm}.csv")
                if arm == "frozen":
                    self.assertEqual(abs(z).max(), 0.0)
                    self.assertEqual(c["kl"].max(), 0.0)
                else:
                    np.testing.assert_array_equal(z, y)
                    np.testing.assert_allclose(c["kl"], x["kl"], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
