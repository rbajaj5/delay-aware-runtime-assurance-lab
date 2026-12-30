"""First hits of one complete line; all distances in natural units."""

import math

import torch


def coordinates(z, w, c):
    # z: runs x examples x width, w: runs x gates x width.
    norm = torch.linalg.vector_norm(w, dim=-1)
    if (norm == 0).any():
        raise ValueError("zero gate normal; undefined boundary")
    n = w / norm[..., None]
    # Fixed block 90-degree rotation J. Jn is tangent even in higher even dimensions.
    tangent = torch.stack((-n[..., 1::2], n[..., ::2]), -1).flatten(-2)
    signed = z @ n.mT + (c / norm)[:, None]
    return z @ tangent.mT, signed


def probability(a, b):
    if (b < 0).any():
        raise ValueError("negative scale")
    return torch.where(b == 0, (a > 0).to(a.dtype), 0.5 + torch.atan2(a, b) / math.pi)


def distances(a, b, x, y):
    # A point mass at b=0 is not a regular member. Do not impute finite KL.
    good = (b > 0) & (y > 0)
    r = ((a - x).square() + (b - y).square()) / (4 * b * y).masked_fill(
        ~good, float("nan")
    )
    return torch.log1p(r), math.sqrt(2) * torch.asinh(torch.sqrt(r))


def exact_hits(a, b, n, g):
    # Reflection principle in the normal coordinate; independent tangent.
    z, u = torch.randn(
        (2, len(a), n), device=a.device, generator=g, dtype=torch.float64
    )
    return a[:, None] + (b[:, None] / z.abs()) * u


def walks(device, g, n, dt, horizon=8):
    x = torch.zeros(n, device=device, dtype=torch.double)
    y = torch.ones_like(x)
    live = torch.ones_like(x, dtype=torch.bool)
    bridge_live = live.clone()
    missed = torch.zeros_like(live)
    overshoot = torch.zeros_like(x)
    for _ in range(round(horizon / dt)):
        dx, dy = torch.randn(
            (2, n), device=device, dtype=x.dtype, generator=g
        ) * math.sqrt(dt)
        nxt = y + dy
        endpoint = nxt <= 0
        bridge = torch.rand(n, device=device, dtype=x.dtype, generator=g) < torch.exp(
            -2 * y.clamp_min(0) * nxt.clamp_min(0) / dt
        )
        missed |= bridge_live & ~endpoint & bridge
        bridge_live &= ~(endpoint | bridge)
        overshoot = torch.where(live & endpoint, -nxt, overshoot)
        x = torch.where(live, x + dx, x)
        live &= ~endpoint
        y = nxt
    return dict(
        dt=dt,
        n=n,
        horizon=horizon,
        endpoint_censored=live.double().mean().item(),
        bridge_censored=bridge_live.double().mean().item(),
        analytic_censored=math.erf(1 / math.sqrt(2 * horizon)),
        missed_first_interval=missed.double().mean().item(),
        median_overshoot=overshoot[~live].median().item(),
        retained_median_abs_x=x[~live].abs().median().item(),
    )


def simulate(device, smoke):
    g = torch.Generator(device=device).manual_seed(71031)
    n = 4096 if smoke else 262144
    a = torch.tensor([-2.0, 0.0, 1.0, 3.0], device=device, dtype=torch.double)
    b = torch.tensor([0.5, 1.0, 1.0, 2.0], device=device, dtype=torch.double)
    h = exact_hits(a, b, n, g)
    result = []
    grid = torch.arange(n, device=device, dtype=torch.double) / n
    for ai, bi, hi in zip(a, b, h, strict=True):
        z = (hi - ai) / bi
        pit = 0.5 + torch.atan(z) / math.pi
        diff = pit.sort().values - grid
        q = torch.quantile(hi, hi.new_tensor([0.25, 0.5, 0.75]))
        result.append(
            dict(
                a=ai.item(),
                b=bi.item(),
                median=q[1].item(),
                half_iqr=((q[2] - q[0]) / 2).item(),
                ks=max(diff.max().item(), 1 / n - diff.min().item()),
                positive=(hi > 0).double().mean().item(),
                predicted=probability(ai, bi).item(),
                tail10=(z.abs() > 10).double().mean().item(),
                tail_theory=2 * math.atan(0.1) / math.pi,
                pit_counts=torch.histc(pit, 20, 0, 1).long().tolist(),
            )
        )
    r = torch.tensor([0, 0.5, 1, 2, 5, 10], device=device, dtype=torch.double)
    noise = exact_hits(torch.zeros_like(r), torch.ones_like(r), n, g)
    signs = (torch.arange(n, device=device) % 2) * 2 - 1
    hit = r[:, None] * signs + noise
    accuracies = (hit.sign() == signs).double().mean(1)
    return dict(
        n_per_start=n,
        seed=71031,
        calibration=result,
        sign=[
            dict(ratio=x, expected=0.5 + math.atan(x) / math.pi, observed=y)
            for x, y in zip(r.tolist(), accuracies.tolist(), strict=True)
        ],
        walks=[
            walks(device, g, 2048 if smoke else 32768, t)
            for t in (0.25, 0.0625, 0.015625)
        ],
    )
