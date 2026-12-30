"""Descriptive ROC check on held-out data. No fitted cutoff here is used by the monitor."""

import json

import numpy as np
import torch

from beams import OUT, REAL, TICKS, run
from monitor import (
    BUDGET,
    LEAD,
    RHOS,
    SDS,
    SPLIT,
    SWITCH,
    TRIALS,
    VOTES,
    forecast,
    onset,
    telemetry,
    write,
)


def peak_score(score, when, cross):
    valid = when <= TICKS
    valid[:, :-1] &= when[:, 1:] > when[:, :-1]
    y = cross <= TICKS
    end = torch.where(y, cross - LEAD, TICKS)
    mask = valid & (when <= end[:, None])
    best = torch.where(mask[:, None, :], score, -1).amax(2).double()
    return best


def operating_point(score, when, cross):
    best = peak_score(score, when, cross)
    y = cross <= TICKS
    neg = best[~y].flatten()
    k = BUDGET * neg.numel()
    cut = neg.topk(int(k) + 1).values[-1]
    tie = (k - (neg > cut).double().sum()) / (neg == cut).sum()
    assert cut >= 0 and 0 <= tie <= 1
    # Single coin per run, not repeated rolls at every packet.
    p = ((best > cut).double() + (best == cut).double() * tie).mean(1)
    assert abs(float(p[~y].mean()) - BUDGET) < 1e-8
    return p[y], float(cut), float(tie)


def auc(positive, negative):
    ref = negative.flatten().sort().values
    x = positive.flatten()
    # Half credit for ties, no alarm cutoff.
    return (
        torch.searchsorted(ref, x) + torch.searchsorted(ref, x, right=True)
    ).double().mean() / (2 * len(ref))


def ranking(aware, private, common, arr, cross):
    y = cross <= TICKS
    rows = []
    # At each event deadline, sample the last delivered score. Use the same
    # deadline distribution for non-events; cycle through them in seed order.
    ix = torch.cat(
        [
            torch.where(y)[0],
            torch.where(~y)[0][
                torch.arange(int(y.sum()), device=y.device) % (~y).sum()
            ],
        ]
    )
    deadlines = (cross[y] - LEAD).repeat(2)
    latest = (arr[ix] <= deadlines[:, None]).sum(1) - 1

    def snapshot(score):
        val = score[ix, :, latest.clamp_min(0)]
        pos, neg = torch.where(latest[:, None] >= 0, val, -1).chunk(2)
        return float(auc(pos, neg))

    def save(score, label, rho, sd):
        best = peak_score(score, arr, cross)
        rows.append(
            {
                "score": label,
                "rho": rho,
                "sd": sd,
                "auc": float(auc(best[y], best[~y])),
                "last_report_auc": snapshot(score),
            }
        )

    save(aware[:, None, :], "value", "", "")
    for rho in RHOS:
        z = (1 - rho) ** 0.5 * private + rho**0.5 * common
        for sd in SDS:
            score = (sd * z >= SWITCH - aware.float()[:, None, :, None]).sum(3)
            save(score, "votes", rho, sd)
    write(OUT, "ranking", rows)


@torch.no_grad()
def main():
    meta = json.loads((OUT / "run.json").read_text())
    packets = np.load(OUT / "paired.npz")
    fields = np.load(OUT / "fields.npz")
    a = torch.tensor(fields["amplitude"], device="cuda")

    def gen(i):
        return torch.Generator(device="cuda").manual_seed(meta["seed"] + i)

    read, arr = telemetry(a, gen(0))
    read, arr = read[SPLIT:], arr[SPLIT:]
    np.testing.assert_array_equal(arr.cpu().numpy(), packets["arrival"])
    np.testing.assert_allclose(read.cpu().numpy(), packets["reading"])
    t = torch.arange(TICKS + 1, device=a.device)
    blind, aware = forecast(read, arr)
    fixed = forecast(read, (t + 4).expand_as(arr))[1]
    cross = onset(a[SPLIT:])
    j = meta["example"]

    def normal(n, i):
        return torch.randn(
            (len(a), TRIALS, TICKS + 1, n), device=a.device, generator=gen(i)
        )[SPLIT:]

    private, common = normal(VOTES, 1), normal(1, 2)
    ranking(aware, private, common, arr, cross)
    rows = []
    matched = []
    by = {}
    bits = []
    for arm, x in [("blind", blind), ("aware", aware), ("fixed", fixed), ("raw", read)]:
        for rho in (*RHOS, None):
            if rho is None:
                score = x[:, None, :]
            else:
                z = (1 - rho) ** 0.5 * private + rho**0.5 * common
                alarms = 0.01 * z >= SWITCH - x.float()[:, None, :, None]
                score = alarms.sum(3)
                if rho == 0.5:
                    valid = arr <= TICKS
                    valid[:, :-1] &= arr[:, 1:] > arr[:, :-1]
                    first = torch.where(
                        (score >= 2) & valid[:, None, :], arr[:, None, :], TICKS + 1
                    ).amin(2)
                    y = cross <= TICKS
                    matched.append(
                        {
                            "arm": arm,
                            "rho": rho,
                            "sd": 0.01,
                            "cut": 2,
                            "timely": (first[y] <= cross[y, None] - LEAD)
                            .double()
                            .mean()
                            .item(),
                            "fpr": (first[~y] <= TICKS).double().mean().item(),
                        }
                    )
                if arm == "aware":
                    bits.append(alarms[j, 0].cpu().numpy())
                    if rho != 0:
                        np.testing.assert_array_equal(
                            bits[-1], meta["example_votes"][f"aware vote {rho}"]
                        )
            p, c, b = operating_point(score, arr, cross)
            by[arm, rho] = p
            rows.append(
                {
                    "arm": arm,
                    "sd": 0 if rho is None else 0.01,
                    "rho": "" if rho is None else rho,
                    "score_cut": c,
                    "tie": b,
                    "test_fpr": BUDGET,
                    "timely": float(p.mean()),
                }
            )
    write(OUT, "equal_fpr", rows)
    write(OUT, "same_cut", matched)
    n = len(p)
    draws = torch.randint(n, (3000, n), device=a.device, generator=gen(4))
    controls = []
    for arm, rho, ref, r in [
        ("aware", 0.5, "blind", 0.5),
        ("aware", 0.5, "aware", None),
        ("aware", None, "fixed", None),
        ("aware", None, "blind", None),
    ]:
        d = by[arm, rho] - by[ref, r]
        lo, hi = torch.quantile(
            d[draws].mean(1), torch.tensor([0.025, 0.975], device=a.device, dtype=REAL)
        )
        controls.append(
            {
                "a": f"{arm} {rho}",
                "b": f"{ref} {r}",
                "delta": float(d.mean()),
                "lo": float(lo),
                "hi": float(hi),
            }
        )
    write(OUT, "equal_contrasts", controls)
    p = torch.tensor(fields["parameters"][[SPLIT + j]], device=a.device)
    h, movie = run(p, record=True)
    np.testing.assert_allclose(
        h[0, :, 0].cpu().numpy(), fields["amplitude"][SPLIT + j], atol=1e-6
    )
    np.savez_compressed(
        OUT / "replay.npz",
        index=j,
        phase=movie[:441, ::4].float().cpu().numpy(),
        amplitude=fields["amplitude"][SPLIT + j],
        votes=np.stack(bits),
        blind=blind[j].cpu().numpy(),
        aware=aware[j].cpu().numpy(),
        arrival=arr[j].cpu().numpy(),
    )
    for r in rows:
        print(r["arm"], r["rho"], round(r["timely"], 5))
    print(controls)


if __name__ == "__main__":
    main()
