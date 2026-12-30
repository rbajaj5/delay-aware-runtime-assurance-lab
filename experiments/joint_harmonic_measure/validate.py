"""Run before training. Geometry tests, finite resolution and solver controls."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

from exit_law import directions, law, rectangle, sync, walk

OUT = Path("results")
D = torch.float64
SIZES = [64, 256, 1024, 4096, 16384]


def controls():
    yield "half_plane", [[0, -1]], [1.0], [1.0]
    yield (
        "wedge",
        [[0, -1], [-1, 0]],
        [1.0, 2.0],
        [1 - 2 * math.atan(0.5) / math.pi, 2 * math.atan(0.5) / math.pi],
    )
    yield (
        "disk",
        [],
        [],
        [0.5 + 2 * math.atan(0.5) / math.pi, 0.5 - 2 * math.atan(0.5) / math.pi],
    )
    yield "rectangle", [[1, 0], [-1, 0], [0, 1], [0, -1]], [0.6, 1.4, 1, 1], rectangle()
    yield (
        "triangle",
        [[1, 0], [-0.5, math.sqrt(0.75)], [-0.5, -math.sqrt(0.75)]],
        [1.0, 1.0, 1.0],
        [1 / 3] * 3,
    )
    for d in (3, 4):
        yield (
            f"cube_{d}",
            np.vstack([np.eye(d), -np.eye(d)]),
            [1.0] * (2 * d),
            [1 / (2 * d)] * (2 * d),
        )
    yield "redundant", [[0, -1], [0, -1]], [1.0, 2.0], [1.0, 0.0]


def control(name, N, B, p, device, steps=120):
    reps = 20
    samples = []
    d = len(N[0]) if len(N) else 2
    n, b = [torch.as_tensor(t, dtype=D, device=device)[None] for t in (N, B)]
    torch.cuda.reset_peak_memory_stats()
    begin = sync()
    for k in range(reps):
        rays = directions(16384, d, steps, 300 + k, device, D)
        if name == "disk":
            pos = rays.new_zeros(16384, 2)
            pos[:, 0] = 0.5
            for u in rays:
                rad = 1 - pos.norm(dim=1, keepdim=True)
                pos.addcmul_(u, torch.where(rad > 1e-6, rad, 0.0))
            ix = torch.where(pos.norm(dim=1) < 1 - 1e-6, 2, (pos[:, 0] < 0).long())[
                None
            ]
        else:
            ix = walk(n, b, rays, 1e-6)[0]
        samples.append(ix)
    period = sync() - begin
    samples = torch.cat(samples)
    out = []
    for count in SIZES:
        rates = law(samples[:, :count], len(p)).cpu().numpy()
        bias = rates.mean(0)[:-1] - p
        out.append(
            dict(
                domain=name,
                n=count,
                steps=steps,
                replicates=reps,
                truth=p,
                measured=rates.mean(0).tolist(),
                max_abs_bias=float(abs(bias).max()),
                trace_variance=float(rates.var(0, ddof=1).sum()),
                rmse=float(np.sqrt(((rates[:, :-1] - p) ** 2).mean())),
                censored=float(rates[:, -1].mean()),
            )
        )
    out[-1].update(
        seconds=period,
        paths_per_second=reps * 16384 / period,
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
    )
    print(
        name,
        "max abs bias",
        round(out[-1]["max_abs_bias"], 6),
        "censored",
        round(out[-1]["censored"], 6),
        flush=True,
    )
    return out


def resolution(device):
    # Quarter-plane start (1,1+epsilon), left facet. Couple exact events using the same uniform.
    eps = 2.0 ** -np.arange(1, 22, 2)
    g = torch.Generator(device=device).manual_seed(840)
    out = []
    for n in SIZES:
        u, v = torch.rand(2, 64, n, device=device, dtype=D, generator=g)
        for e in eps:
            delta = 2 * math.atan(1 + e) / math.pi - 0.5
            base = (u < 0.5).double().mean(1)
            paired = (u < 0.5 + delta).double().mean(1) - base
            independent = (v < 0.5 + delta).double().mean(1) - base
            out.append(
                dict(
                    n=n,
                    epsilon=e,
                    true_delta=delta,
                    paired=float(paired.mean()),
                    paired_sd=float(paired.std()),
                    independent_sd=float(independent.std()),
                    zero_pairs=int((paired == 0).sum()),
                    expected_changes=n * delta,
                    no_change_probability=(1 - delta) ** n,
                    exact_detect95=math.ceil(math.log(0.05) / math.log1p(-delta)),
                )
            )
    return out


def viscosity():
    # u(1)=0, u(2)=1 on a planar annulus. v=u'>0;
    # v^2/2+eps*log(v*r) = constant. Solve in v, avoiding exp(1/eps).
    x, w = np.polynomial.legendre.leggauss(64)
    out = []
    for e in 2.0 ** -np.arange(0, 21, 2):

        def integrate(C, right):
            r = 1 + (x + 1) * (right - 1) / 2
            v = np.ones_like(r)
            for _ in range(12):
                v -= (0.5 * v * v + e * np.log(v * r) - C) / (v + e / v)
            assert np.max(abs(0.5 * v * v + e * np.log(v * r) - C)) < 1e-11
            return v @ w * (right - 1) / 2

        C = brentq(lambda c: integrate(c, 2) - 1, 0.5, 0.5 + e * math.log(2))
        u = integrate(C, 1.5)
        out.append(
            dict(
                epsilon=e,
                midpoint=u,
                delta_from_cone=u - 0.5,
                residual=abs(integrate(C, 2) - 1),
            )
        )
    return out


def timed_paths(device, dt, n=32768):
    # One shared 2-D path. Independent axes make bridge survival exact here.
    g = torch.Generator(device=device).manual_seed(544)
    z = torch.tensor([2.0, 1.0], dtype=D, device=device).repeat(n, 1)
    t = torch.full((n,), -1.0, device=device, dtype=D)
    who = t.long()
    loc = t.clone()
    live = who < 0
    bridge_live = live.clone()
    for k in range(round(8 / dt)):
        dz = torch.randn(z.shape, device=device, dtype=D, generator=g) * math.sqrt(dt)
        end = z + dz
        cross = end <= 0
        prob = torch.exp(-2 * z.clamp_min(0) * end.clamp_min(0) / dt)
        bridge_live &= ~(
            cross | (torch.rand(z.shape, device=device, dtype=D, generator=g) < prob)
        ).any(1)
        hit = live & cross.any(1)
        frac, index = torch.where(cross, -z / dz, torch.inf).min(1)
        who[hit] = index[hit]
        t = torch.where(hit, dt * (k + frac), t)
        loc = torch.where(hit, (z + frac[:, None] * dz).sum(1), loc)
        live &= ~hit
        z = end
    return dict(
        dt=dt,
        endpoint_censored=float(live.double().mean()),
        bridge_censored=float(bridge_live.double().mean()),
        exact_censored=math.erf(2 / 4) * math.erf(1 / 4),
        exits=[
            dict(
                facet=label,
                conditional_median_location=float(loc[who == j].median()),
                counts_by_time=torch.histogram(
                    t[who == j].cpu(), bins=torch.tensor([0, 0.5, 1, 2, 4, 8], dtype=D)
                )[0].tolist(),
            )
            for j, label in enumerate(["left", "bottom"])
        ],
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    device = "cuda:0"
    result = dict(
        gpu=torch.cuda.get_device_name(),
        controls=[r for args in controls() for r in control(*args, device)],
        epsilon=resolution(device),
        viscosity=viscosity(),
        walks=[timed_paths(device, dt) for dt in (0.125, 0.03125, 0.0078125)],
    )
    result["longer"] = [
        r
        for args in controls()
        if args[0].startswith("cube")
        for r in control(*args, device, 384)
    ]
    assert (
        max(
            row["max_abs_bias"]
            for row in result["controls"] + result["longer"]
            if row["n"] == 16384
        )
        < 0.01
    )
    (OUT / "checks.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", newline="\n"
    )
