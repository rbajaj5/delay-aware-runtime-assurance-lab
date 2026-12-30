"""Freeze only on development runs, pair errors at run level on separate tests."""

import csv
import json
from pathlib import Path

import numpy as np

BASE = "step lr train cal margin margin10"
STRONG = (
    BASE
    + " valid grad cca history_cca cka trace participation relu signed signed_med ab"
)
FEATURES = {
    "zero": "",
    "progress": "step lr",
    "loss": "step lr train valid",
    "basic": BASE,
    "basic_hit": BASE + " hit",
    "basic_angle": BASE + " angle",
    "strong": STRONG,
    "strong_hit": STRONG + " hit",
    "strong_angle": STRONG + " angle",
    "strong_mc": STRONG + " mc",
    "strong_kl": STRONG + " kl",
    "strong_velocity": STRONG + " velocity",
    "strong_motion": STRONG + " kl velocity angular_speed",
    "full": STRONG + " hit kl velocity angular_speed",
    "full_angle": STRONG + " angle kl velocity angular_speed",
    "full_mc": STRONG + " mc kl velocity angular_speed",
}
PAIRS = [
    ("basic", "basic_hit"),
    ("strong", "full"),
    ("strong", "strong_hit"),
    ("strong", "strong_kl"),
    ("strong", "strong_velocity"),
    ("strong", "strong_motion"),
    ("strong_angle", "full"),
    ("strong_angle", "strong_hit"),
    ("strong_hit", "strong_mc"),
    ("full_angle", "full"),
    ("full", "full_mc"),
    ("zero", "full"),
]


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    tmp.replace(path)


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def series(path):
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    seeds = sorted({int(row["seed"]) for row in rows})
    steps = sorted({int(row["step"]) for row in rows})
    if steps != list(range(0, max(steps) + 1, 10)):
        raise ValueError("incomplete checkpoints")
    rows.sort(key=lambda row: (int(row["seed"]), int(row["step"])))
    if [(int(r["seed"]), int(r["step"])) for r in rows] != [
        (s, t) for s in seeds for t in steps
    ]:
        raise ValueError("mismatched run")
    x = {
        k: np.array([float(r[k]) for r in rows]).reshape(len(seeds), -1)
        for k in rows[0]
    }
    # A_t is never in a design matrix, including during forecasting.
    y = np.diff(x.pop("outcome"), axis=1)[:, 1:] * 10
    return seeds, {k: v[:, 1:-1] for k, v in x.items()}, y


def design(x, name):
    return np.stack([x[f] for f in FEATURES[name].split()], axis=-1)


def fit(root, width):
    dev = [
        series(root / f"dev_{task}_{width}_normal.csv") for task in ("moons", "circles")
    ]
    y = np.concatenate([r[2] for r in dev]).reshape(-1)
    fitted = {}
    for name in FEATURES:
        if name == "zero":
            continue
        x = np.vstack(
            [
                design(d, name).reshape(-1, len(FEATURES[name].split()))
                for _, d, _ in dev
            ]
        )
        mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
        u = (x - mean) / scale
        coef = np.linalg.solve(
            u.T @ u + 0.01 * len(u) * np.eye(u.shape[1]), u.T @ (y - y.mean())
        )
        fitted[name] = dict(
            mean=mean.tolist(),
            scale=scale.tolist(),
            intercept=y.mean().item(),
            beta=coef.tolist(),
            fields=FEATURES[name],
        )
    return fitted


def predict(fit, x):
    preds = {"zero": np.zeros_like(x["step"])}
    for name, r in fit.items():
        assert r["fields"] == FEATURES[name]
        preds[name] = (design(x, name) - r["mean"]) / r["scale"] @ r["beta"] + r[
            "intercept"
        ]
    return preds


def evaluate(root):
    results, paired, runs, stops = [], [], [], []
    rng = np.random.default_rng(1518)
    for path in sorted(root.glob("test_*.csv")):
        _, task, width, arm = path.stem.split("_", 3)
        config = dict(task=task, width=int(width), arm=arm)
        seeds, x, y = series(path)
        frozen = json.loads((root / f"frozen_{width}.json").read_text())
        p = predict(frozen, x)
        boot = rng.integers(0, len(seeds), (4000, len(seeds)))
        errors = {k: np.abs(v - y).mean(1) for k, v in p.items()}
        for i, s in enumerate(seeds):
            runs.append(
                dict(**config, seed=s, **{k: float(v[i]) for k, v in errors.items()})
            )
        for name, err in errors.items():
            results.append(
                dict(
                    **config,
                    name=name,
                    n=len(seeds),
                    mae=err.mean(),
                    bias=(p[name] - y).mean(),
                    rmse=np.sqrt(np.mean((p[name] - y) ** 2)),
                )
            )
            if name in ("strong", "full", "zero"):
                halt = p[name] <= 0
                stops.append(
                    dict(
                        **config,
                        name=name,
                        stop_fraction=halt.mean(),
                        foregone_positive_pp_per_decision=np.maximum(y * 10, 0)[
                            halt
                        ].sum()
                        / y.size,
                        missed_gains=(halt & (y > 0)).mean(),
                    )
                )
        for ref, candidate in PAIRS:
            gain = errors[ref] - errors[candidate]
            lo, hi = np.quantile(gain[boot].mean(1), [0.025, 0.975])
            paired.append(
                dict(
                    **config,
                    reference=ref,
                    added=candidate,
                    gain=gain.mean(),
                    lo=lo,
                    hi=hi,
                    wins=int((gain > 0).sum()),
                    n=len(seeds),
                )
            )
    for name, rows in [
        ("mae", results),
        ("paired", paired),
        ("seed_mae", runs),
        ("stopping", stops),
    ]:
        save(root / f"{name}.csv", rows)


if __name__ == "__main__":
    evaluate(Path("results"))
