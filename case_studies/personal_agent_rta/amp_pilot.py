"""Local exploratory transfer of Cheng et al. (arXiv:2612.32051), eqs. 5-12.
No claim of state evolution for masked, correlated completion counts.
Run from case_studies/personal_agent_rta with the original study installed.
"""

import argparse
import hashlib
import json
from statistics import mean
from unittest.mock import patch

import torch

from run import run
from test_personal import FIT, simulate
from workload import MODES, ROOT, SCALE, TEST, inputs

RANK, RESTARTS, STEPS, SEED = 3, 8, 6, 7
# Effective variance nu_I, not the paper's per-size constant nu.
VARIANCE = 4.0


def estimate(y, correct):
    """Superdiagonal core, Gaussian shrinkage. First axis batches random starts."""
    rng = torch.Generator().manual_seed(SEED)
    x = [
        torch.randn(RESTARTS, size, RANK, generator=rng, dtype=y.dtype).to(y.device)
        for size in y.shape
    ]
    prev = [torch.zeros_like(a) for a in x]
    jac = [torch.zeros(RESTARTS, RANK, RANK, device=y.device, dtype=y.dtype) for _ in x]
    eye = torch.eye(RANK, device=y.device, dtype=y.dtype)
    path = []
    for _ in range(STEPS):
        new_x, new_jac = [], []
        # All three updates use the same old iterates. Grams are unnormalized,
        # so the mixed-time derivative carries the complementary mode sizes.
        mixed = [a.mT @ b for a, b in zip(prev, x)]
        gram = [a.mT @ a for a in x]
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            field = torch.einsum("ijk,bjr,bkr->bir", y.permute(i, j, k), x[j], x[k])
            cov = gram[j] * gram[k] / VARIANCE
            reaction = y.size(j) * jac[j] * mixed[k] + y.size(k) * jac[k] * mixed[j]
            if correct:
                field = field - prev[i] @ reaction
            shrink = torch.linalg.inv(eye + cov)
            new_x.append((field / VARIANCE) @ shrink)
            new_jac.append(shrink)
        prev, x, jac = x, new_x, new_jac
        path.append(torch.einsum("bir,bjr,bkr->bijk", *x).sigmoid().mean(0))
    return torch.stack(path)


def compare(values, baseline):
    diff = torch.tensor(values) - torch.tensor(baseline)
    draws = torch.randint(
        len(TEST), (4000, len(TEST)), generator=torch.Generator().manual_seed(109)
    )
    lo, hi = torch.quantile(
        diff[draws].double().mean(1), torch.tensor([0.025, 0.975], dtype=torch.double)
    )
    return [mean(values) - mean(baseline), float(lo), float(hi)]


def main(device):
    torch.set_num_threads(4)
    raw = (ROOT / "results.json").read_bytes()
    data = json.loads(raw)
    assert data["seeds"] == list(TEST)
    n, y, mask = [
        torch.tensor(FIT[k], device=device) for k in ("counts", "free", "mask")
    ]
    held = (n > 0) & ~mask
    # 0 means a neutral logit in the surrogate, never a vacant workspace.
    signal = torch.where(mask, ((y.double() + 1) / (n - y + 1)).log().clamp(-4, 4), 0.0)
    paths = {k: estimate(signal, k == "amp") for k in ("amp", "no_reaction")}
    assert torch.equal(paths["amp"][0], paths["no_reaction"][0])
    assert all(torch.isfinite(path).all() for path in paths.values())
    tables = {k: (path[-1] * SCALE).round().long() for k, path in paths.items()}
    out = {
        "paper": "https://arxiv.org/abs/2612.32051",
        "source_sha256_lf": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "rank": RANK,
        "restarts": RESTARTS,
        "steps": STEPS,
        "seed": SEED,
        "nu_I": VARIANCE,
        "tables": {k: v.tolist() for k, v in tables.items()},
        "test_seeds": list(TEST),
        "mae_by_step": {
            k: (p[:, held] - y[held].double() / n[held]).abs().mean(1).tolist()
            for k, p in paths.items()
        },
        "modes": {},
    }
    print(out["device"], out["mae_by_step"], flush=True)
    for mode in MODES:
        batch = [inputs(seed, mode) for seed in TEST]
        jobs, drops = zip(*batch)
        args = [torch.tensor(v, device=device) for v in (jobs, drops)]
        refs = data["modes"][mode]["metrics"]
        scores = {}
        for name, table in tables.items():
            # Same controller and independent scalar oracle, different offline scores.
            m, _ = run(*args, mode, "tensor", table)
            assert not any(m["violations"]) and not any(m["overlap_ticks"])
            if mode == "outage":
                assert set(m["checks"]) == {15}
            if mode in ("clean", "no_probe"):
                assert m == refs["hold"]
            with patch.dict(FIT["tables"], tensor=table.tolist()):
                for b, (jobs_b, drop_b) in enumerate(batch):
                    assert simulate(jobs_b, drop_b, mode, "tensor") == {
                        k: v[b] for k, v in m.items()
                    }
            scores[name] = m
        vs = {
            k: compare(scores["amp"]["completed"], v["completed"])
            for k, v in {
                "no_reaction": scores["no_reaction"],
                **{a: refs[a] for a in ("oldest", "tensor", "full")},
            }.items()
        }
        out["modes"][mode] = {
            "per_seed": scores,
            "means": {
                a: {k: mean(v) for k, v in row.items()} for a, row in scores.items()
            },
            "amp_minus_mean_lo_hi": vs,
        }
        print(mode, [mean(m["completed"]) for m in scores.values()], vs, flush=True)
    filename = ROOT / "amp_pilot.json"
    if device == "cuda":
        filename.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    else:
        saved = json.loads(filename.read_bytes())
        assert out["tables"] == saved["tables"] and out["modes"] == saved["modes"]
        print("CPU matches all GPU scores after quantization and all episode results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    main(parser.parse_args().device)
