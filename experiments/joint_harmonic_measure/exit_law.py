"""Shared-path walk on spheres, in coordinates relative to the starting point."""

import math
import time

import torch


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def directions(n, d, steps, seed, device, dtype, anti=False):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(
        (steps, n // 2 if anti else n, d), device=device, dtype=dtype, generator=g
    )
    x /= x.norm(dim=-1, keepdim=True)
    return torch.cat((x, -x), 1) if anti else x


def cell(z, w, c):
    """[batch, examples, dimension] -> outward unit normals and slacks."""
    norm = w.norm(dim=-1)
    if (norm <= 0).any():
        raise ValueError("zero normal")
    h = (z @ w.mT + c[:, None]) / norm[:, None]
    if (h == 0).any():
        raise ValueError("point on a gate; open cell undefined")
    return -(w / norm[..., None])[:, None] * h.sign()[..., None], h.abs()


def walk(normal, b, rays, tol=1e-4):
    # normal: G x m x d; b: G x m; rays: steps x n x d.
    # Measure in units of initial nearest distance, keeping epsilon scale-free.
    scale = b.amin(-1, keepdim=True)
    if (scale <= 0).any():
        raise ValueError("need strictly interior starts")
    off = (b / scale).unsqueeze(1)
    nt = normal.mT.contiguous()
    pos = b.new_zeros(len(b), rays.shape[-2], rays.shape[-1])
    for u in rays:
        r = (off - pos @ nt).amin(-1, keepdim=True)
        pos.addcmul_(u, torch.where(r > tol, r, 0.0))
    gap = off - pos @ nt
    # Charge ties, missed exits and overshoots to an unresolved category.
    val, idx = gap.min(-1)
    tie = ((gap - val.unsqueeze(-1)) <= tol).sum(-1) > 1
    valid = (val <= tol) & (val >= -tol) & ~tie
    idx = torch.where(valid, idx, b.shape[-1])
    return idx, pos * scale.unsqueeze(1), tie, val


def law(idx, m):
    counts = idx.new_zeros(len(idx), m + 1)
    counts.scatter_add_(1, idx, torch.ones_like(idx))
    return counts.double() / idx.shape[1]


def rectangle(x=0.4, y=0.0, a=1.0, b=1.0):
    """Laplace series on [-a,a] x [-b,b]; order right, left, top, bottom."""

    def side(x, y, a, b):
        return sum(
            4
            / (k * math.pi)
            * math.sin(k * math.pi * (y + b) / (2 * b))
            * math.sinh(k * math.pi * (x + a) / (2 * b))
            / math.sinh(k * math.pi * a / b)
            for k in range(1, 102, 2)
        )

    return [side(x, y, a, b), side(-x, y, a, b), side(y, x, b, a), side(-y, x, b, a)]


def wedge_prob(d1, d2, cosine):
    """Probability of side 1 when cosine is between the two outward normals."""
    sine = (1 - cosine.square()).clamp_min(0).sqrt()
    alpha = torch.acos(-cosine.clamp(-1, 1))
    theta = torch.atan2(d1 * sine, d2 + d1 * cosine)
    # Parallel limiting cases: a strip or nested half spaces.
    regular = 1 - theta / alpha.clamp_min(1e-12)
    nested = (d1 < d2).double() + 0.5 * (d1 == d2).double()
    return torch.where(
        cosine < -1 + 1e-10,
        d2 / (d1 + d2),
        torch.where(cosine > 1 - 1e-10, nested, regular),
    ).clamp(0, 1)
