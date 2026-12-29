"""Synthetic viewing queues. No ratings, IDs or observed memory histories required."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from tables import write

M, HEAD, MASS = 380, 38, 0.346
TICKS, DELAY, N = 365 * 6, 3, 512


def calibration(path):
    """Optional local check. Only count known ratings by title, never use the rating value."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        counts = Counter(r["mid"] for r in csv.DictReader(f) if r["rtg"].strip())
    assert len(counts) == M
    return round(
        sum(sorted(counts.values(), reverse=True)[:HEAD]) / sum(counts.values()), 3
    )


def offers(mass, seed=29340, n=N, ticks=TICKS):
    rng = np.random.default_rng(seed)
    shape = (ticks, 2, n)
    hot = rng.random(shape) < mass
    items = np.where(hot, rng.integers(0, HEAD, shape), rng.integers(HEAD, M, shape))
    return items, rng.exponential(size=shape)


def simulate(items, survival, mass, aware, hazard, delay=DELAY):
    # An expiry is measured in later completions, NOT in days or requests.
    ticks, agents, n = items.shape
    assert delay > 0 and items.shape == survival.shape
    ids = np.arange(n)
    due = np.zeros((n, M), dtype=np.int64)
    pending = np.zeros_like(due)
    done, replay, clash, skipped = np.zeros((4, n), dtype=np.int64)
    errors = np.zeros(4)
    queue = [[] for _ in range(delay)]
    ttl = (
        1 + np.floor(survival / -np.log1p(-hazard)).astype(np.int64)
        if hazard
        else np.full_like(items, agents * ticks + 1)
    )
    for t in range(ticks + delay):
        slot = queue[t % delay]
        for ix, key, life in slot:
            pending[ix, key] -= 1
            done[ix] += 1
            due[ix, key] = done[ix] + life
        slot.clear()
        if t >= ticks:
            continue
        # No cross-user lock on a movie. Only the aware policy reserves it.
        if aware:
            hard = (due > done[:, None]) | (pending > 0)
            h, b = hard[:, :HEAD].sum(1), hard[:, HEAD:].sum(1)
        for a in range(agents):
            key = items[t, a]
            blocked = hard[ids, key] if aware else due[ids, key] > done
            accept = ~blocked
            duplicate = accept & (pending[ids, key] > 0)
            if aware:
                exact = 1 - mass * h / HEAD - (1 - mass) * b / (M - HEAD)
                single = 1 - (h + b) / M
                errors += [
                    np.square(exact - accept).sum(),
                    np.square(single - accept).sum(),
                    np.abs(exact - single).sum(),
                    (accept - exact).sum(),
                ]
                h += accept & (key < HEAD)
                b += accept & (key >= HEAD)
                hard[ids, key] = True
            clash += duplicate
            replay += accept & ~duplicate & (due[ids, key] > 0)
            skipped += blocked
            ix = ids[accept]
            pending[ix, key[ix]] += 1
            slot.append((ix, key[ix], ttl[t, a, ix]))
    assert not pending.any() and (done + skipped == ticks * agents).all()
    assert not aware or not clash.any()
    assert hazard or not replay.any()
    scores = ("brier_two", "brier_one", "mean_abs_probability_gap", "mean_residual_two")
    assert ((done - clash - replay) == (due > 0).sum(1)).all()
    return dict(
        viewers=n,
        offers=ticks * agents,
        completed=done.mean(),
        sd=done.std(ddof=1),
        pending_duplicates=clash.mean(),
        after_expiry=replay.mean(),
        first_admissions=(done - clash - replay).mean(),
        blocked=skipped.mean(),
        **dict(zip(scores, errors / items.size if aware else [""] * 4)),
    )


def reduced(mass, hazard, n=8192, ticks=TICKS, delay=DELAY, seed=9162):
    """Exact distributional reduction of the aware arm for the two-tier offer law."""
    rng = np.random.default_rng(seed)
    capacity = np.array([HEAD, M - HEAD])[:, None]
    probability = np.array([mass, 1 - mass])[:, None] / capacity
    remembered = np.zeros((2, n), dtype=int)
    pending = np.zeros_like(remembered)
    # Keep order within a tick. A completion can expire an earlier memory.
    queue = np.zeros((delay, 2, 2, n), dtype=bool)
    total = np.zeros(n)
    for t in range(ticks):
        for event in queue[t % delay]:
            active = event.any(0)
            pending -= event
            if hazard:
                remembered -= rng.binomial(remembered, hazard) * active
            remembered += event
        for event in queue[t % delay]:
            prob = (capacity - remembered - pending) * probability
            toss = rng.random(n)
            event[0] = toss < prob[0]
            event[1] = (toss >= prob[0]) & (toss < prob[0] + prob[1])
            pending += event
            total += event.any(0)
    # Counting admissions includes the guaranteed drain after the final offer.
    assert (remembered + pending <= capacity).all()
    return total


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--ratings", help="optional local CSV, never uploaded")
    path = args.parse_args().ratings
    if path:
        assert calibration(path) == MASS
    rows, checks = [], []
    for mass in (HEAD / M, MASS):
        items, survival = offers(mass)
        for hazard in (0.0, 0.002, 0.01, 0.04):
            for aware in (False, True):
                result = simulate(items, survival, mass, aware, hazard)
                rows.append(dict(top_mass=mass, hazard=hazard, aware=aware, **result))
            counts = reduced(mass, hazard, n=2048)
            se = np.sqrt(result["sd"] ** 2 / N + counts.var(ddof=1) / len(counts))
            checks.append(
                {
                    "top_mass": mass,
                    "hazard": hazard,
                    "viewers": len(counts),
                    "full": result["completed"],
                    "reduced": counts.mean(),
                    "difference": counts.mean() - result["completed"],
                    "mc_se": se,
                }
            )
    write("recall.csv", rows)
    write("reduced.csv", checks)


if __name__ == "__main__":
    main()
