"""Independent finite checks, including a brute-force path oracle."""

import csv
import itertools
import math
import unittest
from pathlib import Path

import numpy as np
import torch

from compare import R
from conformal import poisson_delta, product_speeds, shape
from passage import DT, block_ids, price, projection, solve


def read(name):
    with (R / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class Checks(unittest.TestCase):
    def test_github_math(self):
        # GitHub blocks operatorname and consumes a row break outside a math fence.
        here = Path(__file__).resolve().parent
        note = (here / "PASSAGE.md").read_text(encoding="utf-8")
        first = here.parents[1] / "case_studies/harmonic_measure/METHODS.md"
        for text in (
            note,
            (here / "METHODS.md").read_text(encoding="utf-8"),
            first.read_text(encoding="utf-8"),
        ):
            self.assertNotIn(r"\operatorname", text)
        fences = [s.split("```", 1)[0] for s in note.split("```math")[1:]]
        (matrix,) = (s for s in fences if r"\begin{pmatrix}" in s)
        body = matrix.split(r"\begin{pmatrix}")[1].split(r"\end{pmatrix}")[0]
        self.assertEqual([row.count("&") for row in body.split(r"\\")], [1, 1])

    def test_deadline_example(self):
        pairs = [
            r for r in read("passage_pairs") if r["n"] == "512" and float(r["p"]) == 0.1
        ]
        self.assertEqual(len(pairs), 1024)
        self.assertTrue(all(float(r["old_path_repriced"]) <= 2020 for r in pairs))
        self.assertEqual(sum(float(r["new"]) > 2020 for r in pairs), 329)

    def test_path_oracle(self):
        g = torch.Generator().manual_seed(567)
        for n in (1, 2, 3, 5, 7):
            w = torch.rand((n, n, 9), dtype=DT, generator=g)
            paths = []
            for choices in itertools.combinations(range(1, 2 * n - 1), n - 1):
                i = j = 0
                route = [0]
                cost = w[0, 0].clone()
                for k in range(1, 2 * n - 1):
                    i += k in choices
                    j += k not in choices
                    route.append(i)
                    cost += w[i, j]
                paths.append((cost, route))
            best, ind = torch.stack([v for v, _ in paths]).max(0)
            score, path = solve(w)
            torch.testing.assert_close(best, score)
            torch.testing.assert_close(best, solve(w, False))
            torch.testing.assert_close(best, price(w, path))
            self.assertEqual(path.T.tolist(), [paths[j][1] for j in ind.tolist()])

    def test_blocks(self):
        grid = block_ids(9, 4)
        self.assertEqual(grid[0, 0], 0)
        self.assertEqual(grid[-1, -1], 3)
        self.assertTrue(torch.equal(grid[1:, :-1], grid[:-1, 1:]))
        z = np.asarray(list(itertools.product([-1, 1], repeat=3)))
        x, y, t = z.T

        def pair(f):
            return np.stack(
                [np.stack((f(x, y), f(x, t)), 1), np.stack((f(x, y), f(t, y)), 1)], 1
            )

        self.assertAlmostEqual(projection(pair(lambda a, b: a + b)), 1)
        self.assertAlmostEqual(projection(pair(lambda a, b: a * b)), 0)

    def test_poisson(self):
        a = np.arange(4096) * 2 * math.pi / 4096
        for h in (0.0, 0.25, 2**-15, -0.4):
            f = 2 * np.arctan2(1 + np.sin(a), 1 + np.cos(a)) / math.pi
            weight = poisson_delta(np.sin(a), h)
            self.assertAlmostEqual(weight.mean(), 0)
            self.assertAlmostEqual(
                np.mean(weight * (f - 0.5)), 2 * math.atan(h / (2 + h)) / math.pi
            )
        with self.assertRaises(ValueError):
            poisson_delta(0.0, 1.0)

    def test_shape(self):
        a = torch.arange(4096, dtype=DT) * math.pi / 2048
        u = torch.exp(1j * a)
        for center in (0, 0.3, 0.7):
            z = (u + center) / (1 + center * u) - center
            logr, coeff, m = shape(
                torch.zeros((1, len(u))), torch.view_as_real(z)[None], 1
            )
            self.assertAlmostEqual(logr.item(), math.log(1 - center**2))
            self.assertAlmostEqual(coeff.item(), center)
            self.assertEqual(m.item(), 0)

    def test_product(self):
        x = torch.zeros((1, 2, 1, 4), dtype=DT)
        b = torch.ones_like(x)
        b[:, 1, :, 0] = 3
        s = product_speeds(x, b)
        self.assertAlmostEqual(s["supremum"][0, 1], math.log(3) / 10)
        self.assertAlmostEqual(s["average"][0, 1], math.log(3) / 40)
        x[:, 1, :, 1] = 7
        orig = product_speeds(x, b)
        for name, val in product_speeds(x * 3 + 5, b * 3).items():
            np.testing.assert_allclose(val, orig[name])
        self.assertGreater(orig["supremum"][0, 1], orig["vertical"][0, 1])
        with self.assertRaises(ValueError):
            product_speeds(x, b * 0)

    def test_marked_stretch(self):
        rng = np.random.default_rng(554)
        x = rng.normal(size=(128, 2, 1, 4))
        b = np.exp(rng.uniform(-3, 3, x.shape))
        q = np.stack((np.ones_like(x), x, x, x * x + b * b), axis=-1).reshape(
            x.shape + (2, 2)
        )
        q /= b[..., None, None]
        np.testing.assert_allclose(np.linalg.det(q), 1, atol=1e-10)
        # Symmetric whitening gives the extrema of the relative quadratic form.
        w = np.linalg.inv(np.linalg.cholesky(q[:, 0]))
        spec = np.linalg.eigvalsh(w @ q[:, 1] @ np.swapaxes(w, -1, -2))
        speed = product_speeds(torch.from_numpy(x), torch.from_numpy(b))
        np.testing.assert_allclose(
            np.log(spec[..., 1]).max(-1).ravel() / 10,
            speed["supremum"][:, 1],
            atol=1e-10,
        )

    def test_release(self):
        detail = read("passage_pairs")
        for r in read("passage"):
            s = [v for v in detail if v["p"] == r["p"] and v["n"] == r["n"]]
            self.assertEqual(len(s), int(r["pairs"]))
            t, u, old, overlap = np.array(
                [
                    [
                        float(v[k])
                        for k in ("base", "new", "old_path_repriced", "overlap")
                    ]
                    for v in s
                ]
            ).T
            self.assertTrue(np.all(old <= u + 1e-8))
            self.assertAlmostEqual(overlap.mean(), float(r["overlap"]))
            self.assertAlmostEqual((abs(u - t) / t).mean(), float(r["relative_change"]))
            self.assertAlmostEqual(((u - old) / u).mean(), float(r["missed_fraction"]))
        for r in read("passage_work"):
            subset = [v for v in detail if float(v["p"]) == 0 and v["n"] == r["n"]]
            t, z = np.array([[float(v["base"]), float(v["work"])] for v in subset]).T
            self.assertAlmostEqual(
                t.mean() ** 2 / int(r["n"]) ** 2 / t.var(ddof=1),
                float(r["implied_share"]),
            )
            self.assertAlmostEqual(
                np.corrcoef(t, z)[0, 1] ** 2, float(r["sample_corr_squared"])
            )
        detail = read("conformal_seeds")
        for r in read("conformal"):
            delta = [
                float(v[r["reference"]]) - float(v[r["model"]])
                for v in detail
                if v["task"] == r["task"]
            ]
            self.assertEqual(len(delta), 64)
            self.assertAlmostEqual(np.mean(delta), float(r["gain"]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
