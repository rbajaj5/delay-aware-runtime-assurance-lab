"""Example 3 as a tuple rewrite, then a separate read-only GPU regrouping audit."""

import itertools
import json

import numpy as np
import torch

import groups as g
import scale as s


def options(row):
    for j, (a, b) in enumerate(itertools.pairwise(row)):
        if isinstance(a, tuple) and a[0] == "/" and a[2] == b:
            yield row[:j] + (a[1],) + row[j + 2 :]
        if isinstance(b, tuple) and b[0] == "\\" and b[1] == a:
            yield row[:j] + (b[2],) + row[j + 2 :]


def show(c):
    if isinstance(c, str):
        return c
    op, left, right = c

    def atom(t):
        return show(t) if isinstance(t, str) else "(" + show(t) + ")"

    return atom(left) + op + atom(right)


def derivations():
    # Vishnikin & Okhotin (2025), arXiv:2505.14559, Example 3.
    p = "p"
    f = ("/", p, p)
    b = ("\\", p, p)
    initial = (("/", f, p), p, p, ("\\", p, b))
    paths = {}

    def visit(stack):
        row = stack[-1]
        if len(row) == 1:
            paths[show(row[0])] = [list(map(show, r)) for r in stack]
        else:
            for r in options(row):
                visit(stack + [r])

    visit([initial])
    assert set(paths) == {"p/p", "p\\p"}
    return paths


class Audit:
    spans = staticmethod(g.spans)
    metrics = staticmethod(g.metrics)

    def __init__(self):
        self.data = []

    def slack(self, ahead, width):
        result, pair = g.slack(ahead, width)
        reports = torch.stack(
            [t.amin(-1) for t in g.block_reports(ahead[2], width)]
        ).amin(0)
        self.data.append(reports)
        return result, pair


def regroup(f):
    rec = Audit()
    values, _, _ = s.simulate(16384, s.SEEDS, 4, f, "cuda", groups=rec)
    with np.load(s.HERE / "groups.npz") as source:
        for key, v in values.items():
            np.testing.assert_allclose(
                v.cpu().numpy(), source[key][-1, f - 1, 2], atol=1e-7, rtol=1e-7
            )
    margins = torch.stack(rec.data)
    a, b, c, d = margins.unflatten(-1, (-1, 4)).unbind(-1)

    def fold(op):
        return op(op(op(a, b), c), d), op(a, op(b, op(c, d)))

    l, r = fold(torch.minimum)
    assert torch.equal(l, r)
    ideal = margins.amin(-1)
    assert torch.equal(ideal, l.amin(-1))
    assert torch.equal((ideal < 0).sum(0), values["triggers"][2])
    left, right = fold(lambda x, y: (x + y) / 2)
    u, v = left.amin(-1), right.amin(-1)
    disagreement = (u < 0) != (v < 0)
    result = {
        "wind": f,
        "ticks": ideal.numel(),
        "full_alarms": int((ideal < 0).sum()),
        "min_flips": int(((l < 0) != (r < 0)).sum()),
        "mean_quartet_flips": int(((left < 0) != (right < 0)).sum()),
        "mean_fleet_flips": int(disagreement.sum()),
        "left_missed": int(((u >= 0) & (ideal < 0)).sum()),
        "right_missed": int(((v >= 0) & (ideal < 0)).sum()),
    }
    if disagreement.any():
        t, i = disagreement.nonzero()[0].tolist()
        j = int(torch.minimum(left[t, i], right[t, i]).argmin())
        result["witness"] = {
            "tick": t,
            "seed": s.SEEDS[i],
            "start": 4 * j,
            "margins": margins[t, i, 4 * j : 4 * j + 4].tolist(),
            "minimum": float(l[t, i, j]),
            "left": float(left[t, i, j]),
            "right": float(right[t, i, j]),
            "fleet_left": float(u[t, i]),
            "fleet_right": float(v[t, i]),
        }
    print(result, flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    data = {"derivations": derivations(), "audit": [regroup(f) for f in s.DRIVES]}
    (s.HERE / "reductions.json").write_text(json.dumps(data, indent=2) + "\n")
