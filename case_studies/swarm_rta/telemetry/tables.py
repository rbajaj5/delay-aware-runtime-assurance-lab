"""Synthetic utility audit. Not a private release. One record = a paired schedule."""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, linprog, milp

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
BITS = np.arange(16)[:, None] >> np.arange(3, -1, -1) & 1
WALSH = (1 - 2 * (BITS @ BITS.T % 2)) / 4
PAIR = WALSH[BITS.sum(1) <= 2]
COST = (BITS[:, 2] == 0) & (BITS[:, 3] == 1)
BOTH = np.arange(16) == 14
EVENTS = {"new_failure": COST, "needs_both": BOTH}


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def records(flags):
    """One of 16 response patterns for each (setting, seed)."""
    assert flags.shape[:3] == (5, 4, 4)
    chosen = flags[..., 4:8, :]
    assert np.isin(chosen, (0, 1)).all()
    return np.einsum("i,lfais->lfas", [8, 4, 2, 1], chosen).reshape(80, -1)


def histogram(patterns):
    return np.stack([np.bincount(row, minlength=16) for row in patterns])


def bounds(x, event, basis=PAIR):
    """Sharp integer bounds with exact witnesses, not fractional feasibility."""
    target = basis @ x
    witnesses = []
    for sign in (1, -1):
        res = milp(
            sign * event.astype(float),
            integrality=np.ones(16),
            constraints=LinearConstraint(basis, target, target),
        )
        assert res.success
        w = np.rint(res.x).astype(int)
        assert (w >= 0).all() and np.array_equal(basis @ w, target)
        assert abs(w @ event - sign * res.fun) < 1e-7
        witnesses.append(w)
    return witnesses


def reconstruct(coeff, basis=PAIR):
    # Pages 20-23: minimize worst coefficient residual, then round.
    a = np.vstack([basis, -basis])
    res = linprog(
        np.eye(17)[-1],
        A_ub=np.column_stack([a, -np.ones(len(a))]),
        b_ub=np.r_[coeff, -coeff],
        bounds=(0, None),
        method="highs",
    )
    assert res.success
    return np.rint(res.x[:16]).astype(int)


def max_query_error(error):
    return np.maximum(error.clip(min=0).sum(-1), (-error).clip(min=0).sum(-1))


def private_utility(x, trials=256, seed=27100):
    rng = np.random.default_rng(seed)
    stats = []
    for eps in (0.25, 1.0, 4.0):
        full = np.rint(np.maximum(0, x + rng.laplace(0, 1 / eps, (trials, 16))))
        noisy = PAIR @ x + rng.laplace(0, len(PAIR) / (4 * eps), (trials, len(PAIR)))
        fourier = np.stack([reconstruct(c) for c in noisy])
        for method, data in (("full", full), ("pairs_lp", fourier)):
            err = max_query_error(data - x)
            stats.append(
                {
                    "epsilon": eps,
                    "event": "worst_boolean",
                    "method": method,
                    "truth": "",
                    "draws": trials,
                    "mae": err.mean(),
                    "p90": np.quantile(err, 0.9),
                    "estimated_zero": "",
                }
            )
        # A direct binary partition of the unknown-size database also costs 1.
        for label, event in EVENTS.items():
            truth = int(x @ event)
            direct = np.rint(np.maximum(0, truth + rng.laplace(0, 1 / eps, trials)))
            for method, counts in (
                ("direct", direct),
                ("full", full @ event),
                ("pairs_lp", fourier @ event),
            ):
                err = abs(counts - truth)
                stats.append(
                    {
                        "epsilon": eps,
                        "event": label,
                        "method": method,
                        "truth": truth,
                        "draws": trials,
                        "mae": err.mean(),
                        "p90": np.quantile(err, 0.9),
                        "estimated_zero": int((counts == 0).sum()),
                    }
                )
    return stats


def projection_diagnostic(x, trials=512, seed=27110):
    # No noise or DP claim here. Does a nearby halfspace preserve a rare event?
    rng = np.random.default_rng(seed)
    points = np.column_stack([2 * BITS - 1, np.ones(16)])
    normal = np.array([1, 1, 1, -1, -3])
    margin = points @ normal
    assert np.array_equal(margin >= 0, BOTH)
    rows = []
    for k in (2, 3, 4):
        signs = 2 * rng.integers(2, size=(trials, 5, k)) - 1
        guess = ((points @ signs) * (normal @ signs)[:, None, :]).sum(-1) >= 0
        rows.append(
            {
                "dim": k,
                "trials": trials,
                "true_count": x @ BOTH,
                "mean_absolute_error": abs(guess @ x - x @ BOTH).mean(),
                "mean_disagreements": (np.not_equal(guess, BOTH) @ x).mean(),
                "exactly_correct": int((guess == BOTH).all(1).sum()),
            }
        )
    return rows


def selection(fit, test, eps=1.0):
    # A finite class: select one of the four actions, not the whole distribution.
    scores = -(fit @ BITS) * eps / 2
    p = np.exp(scores - scores.max())
    p /= p.sum()
    return p, float((test @ BITS) @ p / test.sum())


def main():
    raw = records(np.load(SOURCE / "challenge.npz")["double"])
    fresh = records(np.load(SOURCE / "selection_test.npz")["wind2_violated"])
    j = np.ravel_multi_index((3, 2, 1), (5, 4, 4))
    x = histogram(raw)[j]
    print("C / CI / CQ / CQI failures", x @ BITS, "table", x)
    witness = []
    for label, event in EVENTS.items():
        lo, hi = bounds(x, event)
        print(label, "actual, bounds", x @ event, lo @ event, hi @ event)
        witness.extend(
            {
                "event": label,
                "pattern": f"{i:04b}",
                "observed": x[i],
                "low": lo[i],
                "high": hi[i],
            }
            for i in range(16)
        )
    write("witnesses.csv", witness)
    write("projection.csv", projection_diagnostic(x))
    # Every non-empty marginal of order <= 2 can be reconstructed from PAIR.
    # Compute the range across the whole stress grid, not just the movie cell.
    rows = []
    for i, table in enumerate(histogram(raw)):
        lag, fault, layout = np.unravel_index(i, (5, 4, 4))
        lo, hi = bounds(table, BOTH)
        rows.append(
            {
                "lag": (0, 1, 2, 4, 8)[lag],
                "fault": ("intact", "gain", "shift", "local")[fault],
                "layout": ("split", "interleave", "forward", "reverse")[layout],
                "observed": table @ BOTH,
                "low": lo @ BOTH,
                "high": hi @ BOTH,
            }
        )
    write("grid.csv", rows)
    write("utility.csv", private_utility(x))
    test = histogram(fresh)[j]
    rows = []
    for eps in (0.0, 0.01, 0.1, 1.0, 4.0):
        p, risk = selection(x, test, eps)
        rows.append(
            dict(
                epsilon=eps, heldout_risk=risk, **dict(zip(("C", "CI", "CQ", "CQI"), p))
            )
        )
    print("held-out failures", test @ BITS)
    write("choices.csv", rows)


if __name__ == "__main__":
    main()
