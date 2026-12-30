"""Fit only on development trajectories. Test without fitting another forecast."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

R = Path("results")
REG = R / "registry.json"
MODELS = R / "fitted.json"
CORE = "step lr train valid validation cal margin margin10 grad cca history_cca cka trace participation leading effective"
ANG = CORE + " signed signed_med angle relu ab activation pattern"
SINGLE = ANG + " hit kl velocity angular_speed"
DET = SINGLE + " nearest ratio spread far softH softV wedges wedgeV pairangle coherence"
JOINT = " H effective_faces renyi peak velocityJ accel js hellinger tv water mi cmi"
SETS = {
    "core": CORE,
    "angle": ANG,
    "line": SINGLE,
    "geometry": DET,
    "geometry_joint": DET + JOINT,
    "geometry_speed": DET + " velocityJ",
    "geometry_null": DET + " nullspeed",
    "geometry_shuffle": DET + " relabel",
    "learned": DET + " geo",
    "matched": DET + " exit",
    "full": DET + " geo" + JOINT,
}
PAIRS = [
    ("learned", "full"),
    ("learned", "matched"),
    ("zero", "full"),
    ("geometry", "geometry_joint"),
    ("geometry", "geometry_speed"),
    ("geometry", "geometry_null"),
    ("geometry", "geometry_shuffle"),
    ("angle", "geometry_joint"),
    ("core", "geometry_joint"),
    ("line", "geometry_joint"),
    ("geometry", "learned"),
]
HORIZONS = (1, 2, 5, 10)


def table(name, rows):
    with (R / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load(key):
    with np.load(R / "records" / (key + ".npz")) as data:
        a = dict(data)
    if "geom" in a:
        # A fixed nonlinear map of every local cell, then a learned ridge readout.
        # Equal number of fitted coefficients, same aggregation and kernel bandwidth convention.
        for source, k in [("geom", "geo"), ("prob", "exit")]:
            x = a[source].astype(float)
            if k == "geo":
                x[..., :4] = np.log1p(x[..., :4])
                x[..., 14:18] = np.log1p(x[..., 14:18])
            rng = np.random.default_rng(9304)
            proj = rng.normal(size=(x.shape[-1], 32)) / np.sqrt(x.shape[-1])
            fields = np.cos(2 * (x @ proj) + rng.uniform(0, 2 * np.pi, 32))
            a[k] = np.concatenate(
                [
                    fields.mean(2),
                    (fields * (2 * a["label"].astype(float) - 1)[..., None]).mean(2),
                ],
                2,
            )
    return a


def matrix(a, h, s):
    return np.concatenate(
        [a[k][:, 1:-h].reshape(len(a["step"]), 12 - h, -1) for k in s.split()], axis=2
    )


def target(a, h):
    return (a["outcome"][:, h + 1 :] - a["outcome"][:, 1:-h]) * (10 / h)


def fit():
    arrays = [load("dev_" + t + "_2_4_normal") for t in ("moons", "circles")]
    fits = {}
    for h in HORIZONS:
        y = np.concatenate([target(a, h) for a in arrays]).flatten()
        fits[h] = {}
        for name, s in SETS.items():
            x = np.vstack([matrix(a, h, s) for a in arrays])
            x = x.reshape(-1, x.shape[-1])
            m = x.mean(0)
            sd = np.maximum(x.std(0), 1e-7)
            u = (x - m) / sd
            w = np.linalg.solve(
                u.T @ u + 0.01 * len(u) * np.eye(len(m)), u.T @ (y - y.mean())
            )
            fits[h][name] = [m.tolist(), sd.tolist(), w.tolist(), y.mean()]
    text = json.dumps(fits, separators=(",", ":"))
    if MODELS.exists() and MODELS.read_text() != text:
        raise ValueError("Refusing to replace a frozen fit")
    MODELS.write_text(text)


def summarize(delta, rng):
    n = len(delta)
    draws = delta[rng.integers(n, size=(4000, n))].mean(1)
    return [delta.mean(), *np.quantile(draws, [0.025, 0.975])]


def score():
    reg = json.loads(REG.read_text())["runs"]
    fits = json.loads(MODELS.read_text())
    rows = []
    paired = []
    seeds = []
    curves = []
    frontier = []
    rng = np.random.default_rng(9394)
    for key, r in reg.items():
        if key == "pilot" or key.startswith("dev_"):
            continue
        stage, task, d, m, arm, first, n = r["job"]
        a = load(key)
        for j in range(13):
            curves.append(
                dict(
                    group=key,
                    step=10 * j,
                    **{
                        k: a[k][:, j].mean()
                        for k in "outcome cal train valid validation velocityJ nullspeed relabel H effective_faces peak mi cmi censor".split()
                    },
                )
            )
        for h in HORIZONS:
            y = target(a, h)
            preds = {"zero": np.zeros_like(y)}
            for name, (mu, sigma, w, bias) in fits[str(h)].items():
                if m != 4 and name in ("learned", "matched", "full"):
                    continue
                preds[name] = (matrix(a, h, SETS[name]) - mu) / sigma @ w + bias
            errors = {
                k: (abs(v - y).mean(1), np.sqrt(((v - y) ** 2).mean(1)))
                for k, v in preds.items()
            }
            for k, (ma, rm) in errors.items():
                rows.append(
                    dict(group=key, h=h, name=k, n=n, mae=ma.mean(), rmse=rm.mean())
                )
            for i in range(n):
                seeds.append(
                    dict(
                        group=key,
                        h=h,
                        seed=first + i,
                        **{
                            k: errors[k][0][i] if k in errors else ""
                            for k in ["zero", *SETS]
                        },
                    )
                )
            for ref, add in PAIRS:
                if ref not in errors or add not in errors:
                    continue
                dm, dr = [x - y for x, y in zip(errors[ref], errors[add])]
                primary = (
                    stage == "test" and h == 1 and ref == "learned" and add == "full"
                )
                row = dict(
                    group=key,
                    h=h,
                    ref=ref,
                    added=add,
                    n=n,
                    mae_gain=dm.mean(),
                    rmse_gain=dr.mean(),
                    wins=int((dm > 0).sum()),
                    effect=dm.mean() / max(dm.std(ddof=1), 1e-12),
                )
                for metric, x in [("mae", dm), ("rmse", dr)]:
                    _, row[metric + "_lo"], row[metric + "_hi"] = summarize(x, rng)
                row.update(p="", holm="")
                if primary:
                    flips = rng.choice([-1.0, 1.0], size=(49999, n))
                    row["p"] = (
                        1 + (abs((flips @ dm) / n) >= abs(dm.mean())).sum()
                    ) / 50000
                paired.append(row)
            if h == 1:
                for name, level in [
                    ("zero", 0),
                    ("core", 1),
                    ("geometry", 2),
                    ("geometry_joint", 3),
                ]:
                    cost = sum(r["seconds"][:level]) * 1e3 / n / 13
                    frontier.append(
                        dict(
                            group=key,
                            d=d,
                            m=m,
                            paths=64 if level == 3 else 0,
                            method=name,
                            ms=cost,
                            mae=errors[name][0].mean(),
                            block_peak_MiB=r["peak_MiB"],
                            unresolved=r["censor"],
                        )
                    )
    primary = sorted([r for r in paired if r["p"] != ""], key=lambda r: r["p"])
    assert len(primary) == 3
    adj = 0
    for i, r in enumerate(primary):
        adj = max(adj, min(1, (3 - i) * r["p"]))
        r["holm"] = adj
        print(r)
    for r in frontier:
        r["efficient"] = not any(
            s["group"] == r["group"] and s["ms"] < r["ms"] and s["mae"] <= r["mae"]
            for s in frontier
        )
    for name, records in [
        ("errors", rows),
        ("pairs", paired),
        ("seed_mae", seeds),
        ("curves", curves),
        ("frontier", frontier),
    ]:
        table(name, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["fit", "score"])
    fit() if p.parse_args().phase == "fit" else score()
