"""Held-out momentum probes for real-valued policy outcome tables, not LLM training."""

import argparse
import math

import numpy as np
import torch

from tables import SOURCE, write

RATES = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
STEPS = 48
PROFILES = ("uniform", "two_level", "log_rank")
K = 4


def design(device):
    # Public one-hot lag, fault and layout plus pair interactions. Use a
    # reference level in each block to span 44 independent columns.
    l, f, g = np.indices((5, 4, 4)).reshape(3, -1)
    blocks = [np.eye(k)[v, 1:] for k, v in ((5, l), (4, f), (4, g))]
    cross = [
        (a[:, :, None] * b[:, None, :]).reshape(80, -1)
        for i, a in enumerate(blocks)
        for b in blocks[:i]
    ]
    x = np.column_stack([np.ones(80), *blocks, *cross])
    assert x.shape == (80, 44) and np.linalg.matrix_rank(x) == 44
    return torch.tensor(x, dtype=torch.float64, device=device)


def targets(device):
    def rates(flags):
        return torch.tensor(
            flags.reshape(80, 16, -1).mean(-1), dtype=torch.float64, device=device
        )

    train = np.load(SOURCE / "episodes.npz")["violated"][..., :16, :]
    with np.load(SOURCE / "selection_test.npz") as seen:
        return (
            rates(train[..., :128]),
            rates(train[..., 128:192]),
            rates(train[..., 192:]),
            rates(seen["wind1_violated"]),
            rates(seen["wind2_violated"]),
        )


def directions(momentum):
    u, s, vt = torch.linalg.svd(
        momentum, full_matrices=False, driver="gesvd" if momentum.is_cuda else None
    )
    return u, s, vt


def scales(profile, gamma, step, ranks):
    weight = 0.5 - 0.5 * math.cos(math.pi * min(1.0, step / 12))
    if profile == "uniform":
        return torch.ones_like(ranks)
    ramp = (
        (ranks > 1).double()
        if profile == "two_level"
        else (ranks.log() / math.log(K)).clamp_max(1.0)
    )
    return 1 + weight * (gamma - 1) * ramp


def measure(x, error, u, vt):
    # The cross terms vanish for this particular objective (right vectors
    # are orthonormal). Thus this also gives the exact simultaneous optimum.
    xu = x @ u
    slope = (xu * (error @ vt.T)).sum(0)
    curvature = xu.square().sum(0)
    return slope, curvature, (slope / curvature).clamp_min(0.0)


def fit(x, train, profile, gamma, rate, probe=None):
    w = x.new_zeros(x.shape[1], train.shape[1])
    m = torch.zeros_like(w)
    ranks = torch.arange(1, train.shape[1] + 1, dtype=x.dtype, device=x.device)
    records = []
    for step in range(STEPS):
        m = 0.9 * m + 0.1 * x.T @ (x @ w - train) / len(x)
        u, s, vt = directions(m)
        live = s > s[0] * 1e-10
        if probe is not None and step in (0, 11, 23, 47):
            err = x @ w - probe
            b, c, eta = measure(x, err, u, vt)
            eta = eta * live
            actual = 0.5 * (
                err.square().sum() - (err - x @ ((u * eta) @ vt)).square().sum()
            )
            torch.testing.assert_close(actual, (eta * b - 0.5 * eta.square() * c).sum())
            for i, vals in enumerate(
                torch.stack((s, live.double(), b, c, eta), 1).tolist()
            ):
                sigma, active, slope, curve, optimal = vals
                if not active:  # The null-space vectors are basis-dependent.
                    continue
                records.append(
                    {
                        "step": step + 1,
                        "rank": i + 1,
                        "sigma": sigma,
                        "active": int(active),
                        "slope": slope,
                        "curvature": curve,
                        "optimum": optimal,
                    }
                )
        w -= rate * (u * (scales(profile, gamma, step, ranks) * live)) @ vt
    return x @ w, records


def score(pred, test):
    return float((pred - test).square().mean().sqrt())


def run(device):
    torch.set_num_threads(2)
    x = design(device)
    train, tune, probe, base, double = targets(device)
    print(
        device,
        torch.__version__,
        torch.cuda.get_device_name() if device == "cuda" else "",
    )
    out, grid, records = [], [], []

    def evaluate(model, pred, gamma="", rate=""):
        out.append(
            {
                "model": model,
                "gamma": gamma,
                "rate": rate,
                "tuning_rmse": score(pred, tune),
                "base_rmse": score(pred, base),
                "doubled_rmse": score(pred, double),
            }
        )

    evaluate("constant_by_arm", train.mean(0).expand_as(train))
    evaluate("least_squares", x @ torch.linalg.lstsq(x, train, driver="gels").solution)
    for profile in PROFILES:
        candidates = []
        for rate in RATES:
            gamma = 1 if profile == "uniform" else 2
            pred, _ = fit(x, train, profile, gamma, rate)
            loss = score(pred, tune)
            grid.append(
                {"model": profile, "gamma": gamma, "rate": rate, "tuning_rmse": loss}
            )
            candidates.append((loss, rate))
        rate = min(candidates)[1]
        pred, data = fit(x, train, profile, gamma, rate, probe if gamma == 1 else None)
        records.extend(data)
        evaluate(profile, pred, gamma, rate)
    return out, grid, records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    results = run(args.device)
    for row in results[0]:
        print(row)
    if args.check:
        import csv

        from tables import HERE

        for name, rows in zip(("profiles", "tuning", "ranks"), results):
            with (HERE / (name + ".csv")).open() as f:
                for old, row in zip(csv.DictReader(f), rows, strict=True):
                    for k, v in row.items():
                        if isinstance(v, str):
                            assert old[k] == v
                        else:
                            # Small changes in near-null singular vectors can
                            # accumulate in the divergent high-rate grid cells.
                            tol = 5e-5 if name == "tuning" else 1e-7
                            np.testing.assert_allclose(
                                float(old[k]), v, rtol=tol, atol=1e-8
                            )
        print("Retained tables match.")
    else:
        for name, rows in zip(("profiles", "tuning", "ranks"), results):
            write(name + ".csv", rows)
