"""Post-primary diagnostics; no changes to frozen fits."""

import csv
import json

import numpy as np
import torch

from compare import R, summarize, table
from exit_law import directions, law, rectangle, sync, walk


def rotation_check(device):
    t = lambda a: torch.tensor(a, dtype=torch.float64, device=device)
    n = t([[[1, 0], [-1, 0], [0, 1], [0, -1]]])
    b = t([[0.6, 1.4, 1, 1]])
    u = directions(16384, 2, 140, 987, device, b.dtype)
    f = lambda n, b, u: walk(n, b, u, 1e-6)[0]
    orig = f(n, b, u)
    rot = t([[0.8, -0.6], [0.6, 0.8]])
    assert torch.equal(orig, f(n @ rot, b, u @ rot))
    assert torch.equal(orig, f(n, 3 * b, u))
    added = f(torch.cat([n, n[:, :1]], 1), torch.cat([b, t([[1.1]])], 1), u)
    assert torch.equal(orig.masked_fill(orig == 4, 5), added)
    # The exactly duplicated face is not identifiable from contact alone.
    tie = f(torch.cat([n, n[:, :1]], 1), torch.cat([b, b[:, :1]], 1), u)
    assert (tie[orig == 0] == 5).all()
    return {
        "matched": orig.numel(),
        "rotation_disagreement": 0,
        "scale_disagreement": 0,
        "redundant_disagreement": 0,
        "duplicated_ambiguous": int((tie == 5).sum()),
    }


def precision(device):
    # Fixed nested budgets plus a simple (heuristic) allocation criterion.
    rows = []
    for case, shift in [("square", 0.4), ("near_right", 0.99)]:
        target = np.array(rectangle(shift))
        for sampling in ("independent", "antithetic"):
            for dt in [torch.float32, torch.float64]:
                n = torch.tensor(
                    [[[1, 0], [-1, 0], [0, 1], [0, -1]]], device=device, dtype=dt
                )
                b = n.new_tensor([[1 - shift, 1 + shift, 1.0, 1.0]])
                for rep in range(20):
                    trace = []
                    start = sync()
                    for k, count in enumerate([64, 256, 1024, 4096, 16384]):
                        more = count - sum(t.shape[1] for t in trace)
                        u = directions(
                            more,
                            2,
                            120,
                            40000 + 10 * rep + k,
                            device,
                            dt,
                            sampling == "antithetic",
                        )
                        trace.append(walk(n, b, u, 1e-4)[0])
                        x = law(torch.cat(trace, 1), 4)[0].cpu().numpy()
                        # Smoothed binomial plug-in error for iid only.
                        p = (x[:4] * count + 1) / (count + 2)
                        se = np.sqrt((p * (1 - p)).max() / count)
                        if sampling == "independent" and se < 0.012 and x[-1] < 0.005:
                            break
                    rows.append(
                        dict(
                            case=case,
                            method=sampling,
                            dtype=str(dt),
                            rep=rep,
                            n=count,
                            seconds=sync() - start,
                            censor=x[-1],
                            right=x[0],
                            max_error=abs(target - x[:4]).max(),
                        )
                    )
    table("adaptive", rows)


def contrasts():
    rng = np.random.default_rng(8181)
    with (R / "seed_mae.csv").open() as f:
        data = [r for r in csv.DictReader(f) if r["h"] == "1"]
    out = []
    for task in ["circles", "moons"]:

        def gain(key):
            sub = sorted(
                [r for r in data if r["group"] == key], key=lambda r: r["seed"]
            )
            return np.array([int(r["seed"]) for r in sub]), np.array(
                [float(r["learned"]) - float(r["full"]) for r in sub]
            )

        seed, ref = gain("test_" + task + "_2_4_normal")
        for arm in ["four", "sign"]:
            s, new = gain("extra_" + task + "_2_4_" + arm)
            assert np.array_equal(seed, s)
            delta, lo, hi = summarize(new - ref, rng)
            out.append(
                dict(
                    task=task,
                    law=arm,
                    gaussian=ref.mean(),
                    alternate=new.mean(),
                    difference=delta,
                    lo=lo,
                    hi=hi,
                )
            )
    table("weight_laws", out)


def attribution():
    # A separate validation square: solve Dirichlet data with a five-point
    # Laplace stencil. No artificial outer boundary in a bounded square.
    from scipy.sparse import diags, kronsum
    from scipy.sparse.linalg import spsolve

    vals = []
    for size in [10, 20, 40, 80]:
        a = diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(size - 1, size - 1))
        rhs = np.zeros((size - 1, size - 1))
        rhs[:, -1] = 1
        ans = spsolve(kronsum(a, a, format="csr"), rhs.ravel()).reshape(rhs.shape)
        vals.append(float(ans[size // 2 - 1, 7 * size // 10 - 1]))
    return dict(grids=[10, 20, 40, 80], estimated=vals, exact=rectangle()[0])


if __name__ == "__main__":
    contrasts()
    checks = rotation_check("cuda")
    checks["laplace"] = attribution()
    (R / "invariance.json").write_text(
        json.dumps(checks, indent=2) + "\n", newline="\n"
    )
    precision("cuda")
