"""Independent queue streams, exact integration of the randomized vote rule."""

import json
import time

import torch

from compare import R, table
from resonance import (
    BOOT,
    DT,
    REVIEW,
    VOTES,
    WIDTH,
    D,
    N,
    auc_fpr,
    bounds,
    calibrate,
    fresh,
    outcomes,
)

STREAMS = tuple(710003 + i * 10000 for i in range(8))


def mass(m, sigma):
    """Probability of each possible vote count conditional on one unchanged forecast."""
    if sigma == 0:
        return torch.nn.functional.one_hot((m > 0).long() * VOTES, VOTES + 1).double()
    u = torch.special.ndtr(m[:, None] / sigma)
    k = torch.arange(VOTES + 1, device=m.device, dtype=m.dtype)
    log_c = torch.lgamma(k[-1] + 1) - torch.lgamma(k + 1) - torch.lgamma(VOTES - k + 1)
    return (log_c + torch.xlogy(k, u) + torch.xlogy(VOTES - k, 1 - u)).exp()


def prob_hold(pdf, cut, p):
    return pdf[:, cut + 1 :].sum(1) + pdf[:, cut] * p


@torch.no_grad()
def main():
    start = time.perf_counter()
    fitted, best = calibrate()
    x = fresh(STREAMS)
    m = x[:, 0] + REVIEW - D
    late = x[:, 2] + REVIEW > D
    weak = m.abs() <= WIDTH
    full = torch.ones_like(m[:, None], dtype=torch.bool)
    yes = outcomes(x, full).flatten()
    no = outcomes(x, ~full).flatten()
    arms = {}
    for k, s in [("votes", best), ("votes", 0), ("raw", 0), ("staggered", 0)]:
        (cut, p), _ = fitted[k, s]
        if k == "votes":
            pdf = mass(m, s)
            torch.testing.assert_close(pdf.sum(1), torch.ones_like(m))
            tag = "votes" if s else "bit"
            arms[tag] = (prob_hold(pdf, int(cut), p), pdf)
            if s:
                arms["majority"] = (prob_hold(pdf, VOTES // 2, 0), pdf)
        else:
            if k == "raw":
                a = m
                _, ix = torch.unique(m, sorted=True, return_inverse=True)
                hist = torch.zeros((2, int(ix.max()) + 1), dtype=DT, device=x.device)
                for b in (0, 1):
                    idx = ix[weak & (late == b)]
                    hist[b].scatter_add_(0, idx, torch.ones_like(idx, dtype=DT))
                pdf = None
            else:
                cuts = (
                    torch.arange(VOTES, device=m.device, dtype=DT) + 0.5
                ) * 2 * WIDTH / VOTES - WIDTH
                a = (m[:, None] > cuts).sum(1)
                pdf = torch.nn.functional.one_hot(a, VOTES + 1).double()
            arms[k] = ((a > cut).double() + (a == cut).double() * p, pdf)
    arms["default"] = ((m > 0).double(), arms["bit"][1])
    rows = []
    release = {}
    for name, (q, pdf) in arms.items():
        misses = q * (yes > D) + (1 - q) * (no > D)
        release[name] = misses
        h = (
            hist
            if pdf is None
            else torch.stack([pdf[weak & (late == b)].sum(0) for b in (0, 1)])
        )
        auc, t = auc_fpr(h)
        rows.append(
            {
                "arm": name,
                "n": len(q),
                "weak": int(weak.sum()),
                "weak_auc": auc.item(),
                "weak_tpr10": t.item(),
                "tpr": q[late].mean().item(),
                "fpr": q[~late].mean().item(),
                "expected_misses": misses.sum().item(),
                "miss_pct": 100 * misses.mean().item(),
                "jobs_per_1000": N * 1000 / (q * yes + (1 - q) * no).mean().item(),
            }
        )
    # Rows are paired by batch. Resample queue IDs, not noisy votes.
    g = torch.Generator(device=x.device).manual_seed(77701)
    delta = torch.stack([release["votes"] - release[r["arm"]] for r in rows], 1) * 100
    samples = []
    for start_i in range(0, BOOT, 100):
        idx = torch.randint(
            len(m), (min(100, BOOT - start_i), len(m)), device=x.device, generator=g
        )
        samples.append(delta[idx].mean(1))
    batch = torch.cat(samples)
    for i, r in enumerate(rows):
        r["votes_minus_arm_pp"] = delta[:, i].mean().item()
        r["lo"], r["hi"] = bounds(batch[:, i])
        print(r["arm"], *(round(v, 5) for v in list(r.values())[3:]), flush=True)
    table("resonance_check", rows)
    spec = {
        "streams": STREAMS,
        "seed_bootstrap": 77701,
        "bootstrap": BOOT,
        "selected_sigma": best,
        "gpu": torch.cuda.get_device_name(),
        "seconds": time.perf_counter() - start,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    (R / "resonance_check.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
