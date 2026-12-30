"""Replay queue decisions as rotations of exact, tagged coefficient bins."""

import argparse
import hashlib
import importlib.util
import io
import json
import re
from contextlib import redirect_stdout
from functools import cache
from pathlib import Path

from test_queue_switch import FRESH, RESULTS, ROOT, reference, workload

REV = "37af4a39bb56cbfa2c639b508a5c4a94b10baa78"
BLOBS = {
    "checks/check_coefficients.py": "53dd3567dab19e278bd0057b92743b4611b56ec7",
    "experiments/check_one_law.py": "9dfd650eaec25257463021ed2f31443c402735a4",
}
SIZE = 5
TARGET = set(range(5))  # flattened (0,0,j mod 5)


def checker(repo):
    root = repo / "cycle-counts"
    for name, digest in BLOBS.items():
        b = (root / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == digest, name
    spec = importlib.util.spec_from_file_location(
        "one_law", root / "experiments/check_one_law.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pack(R, depth):
    """Expand R^j independently and retain full exponent labels, even on collisions."""
    bins = [[] for _ in range(125)]
    power = {(0, 0): 1}
    meta = []
    for j in range(1, 2 * depth + 6):
        nxt = {}
        for (u, v), c in R.items():
            for (a, b), d in power.items():
                k = a + u, b + v
                nxt[k] = nxt.get(k, 0) + c * d
        power = {k: v for k, v in nxt.items() if v}
        unit, order = j, j - 2
        while not unit % 5:
            unit //= 5
            order -= 1
        if order < depth:
            meta.append((j, unit, order))
            for (a, b), c in power.items():
                bins[25 * (a % 5) + 5 * (b % 5) + j % 5].append((j, a, b, c))
    return bins, meta


def project(bins, meta, tags):
    layers = {j: {} for j, _, _ in meta}
    for tag in tags:
        for j, a, b, c in bins[tag]:
            assert a % 5 == b % 5 == 0
            layers[j][a // 5, b // 5] = c
    return [(j, layers[j], u, o) for j, u, o in meta]


@cache
def quarter(axis, layer):
    # destination -> source. Positive turn along the selected axis.
    i = "xyz".index(axis)
    u, v = (i + 1) % 3, (i + 2) % 3
    sources = list(range(125))
    for src in range(125):
        xyz = [src // 25, src // 5 % 5, src % 5]
        if xyz[i] == layer:
            xyz[u], xyz[v] = 4 - xyz[v], xyz[u]
            x, y, z = xyz
            sources[25 * x + 5 * y + z] = src
    assert sorted(sources) == list(range(125))
    assert all(sources[sources[sources[sources[k]]]] == k for k in range(125))
    return sources


def moves(rows, arm):
    for row in rows:
        axis = ("x" if arm == "switch" else "y") if row["alternate"] else "z"
        yield axis, row["agent"] % 5


def replay(seed, mode, arm):
    rows = []
    measured, _ = reference(*workload(seed, mode), mode, arm, rows)
    saved = RESULTS["conditions"][mode]["metrics"][arm]
    assert all(v == saved[k][seed - FRESH.start] for k, v in measured.items())
    assert len(rows) == 15
    return rows


def check(repo):
    law = checker(repo)
    depth = 10
    bins, meta = pack(law.R, depth)
    original = list(law.projected(depth))
    assert all(bins[tag] for tag in TARGET)
    assert project(bins, meta, TARGET) == original
    highlights = {}
    totals = {}
    for arm in ("switch", "fallback"):
        bad = changed = 0
        for seed in FRESH:
            rows = replay(seed, "flip_after_3", arm)
            state = list(range(125))
            frames = []
            for row, (axis, layer) in zip(rows, moves(rows, arm)):
                state = [state[k] for k in quarter(axis, layer)]
                # Invert physical slots to recover the five logical addresses.
                slots = [state.index(k) for k in sorted(TARGET)]
                assert [state[s] for s in slots] == sorted(TARGET)
                missed = sum(len(bins[k]) for k in TARGET - set(state[:5]))
                bad += int(missed > 0)
                if seed == FRESH.start:
                    frames.append(
                        dict(axis=axis, layer=layer, slots=slots, missed=missed, **row)
                    )
            restored = project(bins, meta, [state[s] for s in sorted(slots)])
            assert restored == original
            changed += int(missed > 0)
            if seed == FRESH.start:
                highlights[arm] = frames
                if arm == "switch":
                    selected = restored
        totals[arm] = {
            "traces": len(FRESH),
            "pulses": len(FRESH) * 15,
            "stale_slot_misses_by_tick": bad,
            "stale_slot_misses_final": changed,
            "tagged_mismatches_final": 0,
        }

    # Re-evaluate the p-adic differences using the unpacked signal, not canned digits.
    def run(projector):
        fn = law.projected
        buf = io.StringIO()
        try:
            law.projected = projector
            with redirect_stdout(buf):
                law.run(6)
        finally:
            law.projected = fn
        return buf.getvalue()

    def unpacked(d):
        assert d == depth
        return iter(selected)

    digits = run(unpacked)
    assert digits == run(law.projected)
    levels = [
        list(map(int, x))
        for x in re.findall(
            r"r = (\d+) valuation (\d+) digit (\d+) - (\d+) = (\d+)", digits
        )
    ]
    assert len(levels) == 4
    sample = {arm: replay(71093, "reversed", arm)[0] for arm in ("cp", "amp", "oldest")}
    report = {
        "source_revision": REV,
        "cube_shape": [5, 5, 5],
        "depth": depth,
        "powers": [j for j, _, _ in meta],
        "packed_terms": sum(map(len, bins)),
        "projected_terms": sum(len(bins[k]) for k in TARGET),
        "levels_r_valuation_extra_repeat_digit": levels,
        "checker_stdout": digits,
        "totals": totals,
        "reversed_seed_71093": sample,
        "flip_seed_71001": highlights,
    }
    print(digits, totals)
    (ROOT / "cube_replay.json").write_bytes(
        (json.dumps(report, indent=2) + "\n").encode()
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cli = argparse.ArgumentParser()
    cli.add_argument("math_repo", type=Path)
    check(cli.parse_args().math_repo)
