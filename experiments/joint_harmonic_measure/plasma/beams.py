"""Periodic one-dimensional electrostatic particle-in-cell experiment (normalized)."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path("results")
DT, SAMPLE, TICKS = 0.05, 10, 80
CELLS, PARTICLES = 64, 2048
LIMIT = 0.12
DEV = (811201, 811202)
PILOT = tuple(range(811301, 811309))
TEST = tuple(range(814301, 814309))
N = 512
L = 2 * math.pi
REAL = torch.float64


def initial(seed, device, n=N):
    gen = torch.Generator(device=device).manual_seed(seed)
    u = torch.rand((n, 4), device=device, dtype=REAL, generator=gen)
    v = torch.where(u[:, 0] < 0.5, 0.36 + 0.58 * u[:, 1], 1.06 + 0.32 * u[:, 1])
    return torch.stack([v, 0.002 * 20 ** u[:, 2], L * u[:, 3]], 1)


def field(x, cells):
    """Deposit a unit-mean electron density and gather electron acceleration."""
    h = x * (cells / L)
    left = h.floor()
    f = h - left
    i = left.long() % cells
    j = (i + 1) % cells
    den = x.new_zeros((len(x), cells))
    den.scatter_add_(1, i, 1 - f).scatter_add_(1, j, f)
    den *= cells / x.shape[1]
    # dE/dx = 1 - n, so the nonzero Fourier coefficients are i*n_k/k.
    k = torch.arange(1, cells // 2, device=x.device, dtype=x.dtype)
    spec = torch.fft.rfft(den, norm="forward")
    e = torch.zeros_like(spec)
    e[:, 1:-1] = 1j * spec[:, 1:-1] / k
    grid = torch.fft.irfft(e, n=cells, norm="forward")
    a = -(grid.gather(1, i) * (1 - f) + grid.gather(1, j) * f)
    return a, grid, 2 * e[:, 1].abs()


@torch.no_grad()
def run(p, cells=CELLS, count=PARTICLES, sub=SAMPLE, record=False):
    """Velocity Verlet, cold quiet start with a seeded displacement on both beams."""
    assert count % 2 == 0 and cells % 2 == 0
    dt = DT * SAMPLE / sub
    v0, eps, phi = p.T
    base = (
        torch.arange(count // 2, device=p.device, dtype=p.dtype).repeat(2)
        * L
        / (count // 2)
    )
    x = (base + eps[:, None] * torch.sin(base + phi[:, None])) % L
    signs = torch.tensor([1.0, -1.0], device=p.device, dtype=p.dtype).repeat_interleave(
        count // 2
    )
    v = v0[:, None] * signs
    a, grid, amp = field(x, cells)
    history, movie = [], []
    for i in range(TICKS * sub + 1):
        if i % sub == 0:
            history.append(
                torch.stack(
                    [amp, (v.square().mean(1) + grid.square().mean(1)) / 2, v.mean(1)],
                    1,
                )
            )
        if record:
            movie.append(torch.stack([x[0], v[0]], 1))
        if i == TICKS * sub:
            break
        v += a * (dt / 2)
        x = (x + dt * v) % L
        a, grid, amp = field(x, cells)
        v += a * (dt / 2)
    return torch.stack(history, 1), torch.stack(movie) if record else None


def checks():
    # The cold dispersion root: omega^2 = v^2 + 1/2 - sqrt(1+8v^2)/2 at k=1.
    p = torch.tensor(
        [[math.sqrt(3 / 8), 0.0001, 0.3], [1.2, 0.0001, 0.3]], device="cuda", dtype=REAL
    )
    rows = []
    for m, count, sub in [(CELLS, PARTICLES, SAMPLE), (128, 4096, 20)]:
        h = run(p, m, count, sub)[0].cpu().numpy()
        tick = np.arange(24, 45)
        rate = np.polyfit(tick * DT * SAMPLE, np.log(h[0, tick, 0]), 1)[0]
        rows.append(
            {
                "cells": m,
                "particles": count,
                "dt": DT * SAMPLE / sub,
                "rate": rate,
                "expected": math.sqrt(1 / 8),
                "stable_peak": h[1, :, 0].max(),
            }
        )
        assert abs(rate - math.sqrt(1 / 8)) < 0.02 and h[1, :, 0].max() < 0.002, rows
    return rows


@torch.no_grad()
def main(pilot=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    folder = OUT / "pilot" if pilot else OUT
    folder.mkdir(parents=True, exist_ok=True)
    test = PILOT if pilot else TEST
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    sanity = checks()
    print(sanity, flush=True)
    params = []
    traces = []
    for seed in DEV + test:
        p = initial(seed, "cuda")
        h = run(p)[0]
        params.append(p.cpu().numpy())
        traces.append(h.cpu().numpy())
        print(
            seed,
            int((h[:, :, 0].amax(1) >= LIMIT).sum()),
            round(time.perf_counter() - start, 2),
            flush=True,
        )
    a = np.concatenate(traces)
    par = np.concatenate(params)
    assert np.isfinite(a).all()
    drift = np.max(np.abs(a[:, :, 1] / a[:, :1, 1] - 1), axis=1)
    # Re-run the first 64 held-out initial conditions on a refined grid.
    sl = slice(N * len(DEV), N * len(DEV) + 64)
    fine = run(torch.tensor(par[sl], device="cuda"), 128, 4096, 20)[0].cpu().numpy()

    def crossing(x):
        hit = x[:, :, 0] >= LIMIT
        return np.where(hit.any(1), hit.argmax(1), TICKS + 1)

    c, d = crossing(a[sl]), crossing(fine)
    both = (c <= TICKS) & (d <= TICKS)
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "dt": DT,
        "cells": CELLS,
        "particles": PARTICLES,
        "sample_every": SAMPLE,
        "ticks": TICKS,
        "limit": LIMIT,
        "dev": DEV,
        "test": test,
        "per_seed": N,
        "dispersion_checks": sanity,
        "energy_relative_peak_quantiles": np.quantile(drift, [0.5, 0.95, 1]).tolist(),
        "mean_velocity_abs_max": np.abs(a[:, :, 2]).max(),
        "refinement_n": len(c),
        "label_disagreements": int(((c <= TICKS) != (d <= TICKS)).sum()),
        "events_both": int(both.sum()),
        "crossing_abs_diff_ticks_mean": float(np.abs(c[both] - d[both]).mean()),
        "gpu_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "seconds": time.perf_counter() - start,
    }
    np.savez_compressed(
        folder / "fields.npz",
        parameters=par,
        amplitude=a[:, :, 0],
        seeds=np.repeat(DEV + test, N),
    )
    (folder / "physics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    main(parser.parse_args().pilot)
