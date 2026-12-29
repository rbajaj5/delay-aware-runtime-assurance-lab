"""Threshold transfer across monitor types and scales under missing reports."""

import argparse
import csv
import json

import numpy as np
import torch

import groups as g
import scale as s

WINDOWS = ((26, 34), (46, 54))
AGES = max(b - a for a, b in WINDOWS)
P = 0.99
TRAIN = tuple(range(94001, 94033))
TEST = tuple(range(96001, 96033))
ARMS = (
    "current_intact",
    "queue_intact",
    "blocks_intact",
    "ignore",
    "stale",
    "pair_transfer",
    "group_transfer",
    "always_backup",
)
LAGS = (2, 4, 8)
FORCE = (1, 2)


class Recorder:
    spans = staticmethod(g.spans)
    metrics = staticmethod(g.metrics)
    COUNT = len(ARMS)

    def __init__(self, rates=None):
        self.t = 0
        self.rates = rates
        self.audit = []

    def slack(self, ahead, width):
        ref, pair = g.full(ahead)
        reports = torch.stack([v.amin(-1) for v in g.block_reports(ahead[2:], width)])
        margins = reports.amin(0)
        if self.rates is None:
            # Fit both sources in separate closed loops: arm 2 is group; 3 is pair.
            self.audit.append(torch.stack((reports[0, 1], margins[0])))
            self.t += 1
            scores = margins.amin(-1)
            scores[1] = pair[3]
            return torch.cat((ref, scores)), pair < 0
        score = margins.amin(-1)
        age = next((self.t - a + 1 for a, b in WINDOWS if a <= self.t < b), 0)
        if age:
            # Only block zero is silent. Its margins below are used by the
            # independent auditor, never by a degraded arm's controller.
            hidden = margins[1:, :, 0]
            others = margins[1:, :, 1:].amin(-1)
            estimate = torch.stack(
                (
                    torch.full_like(others[0], torch.inf),
                    self.latest[1],
                    self.latest[2] - self.rates[0, age - 1],
                    self.latest[3] - self.rates[1, age - 1],
                    torch.full_like(others[0], -torch.inf),
                )
            )
            score[1:] = torch.minimum(others, estimate)
            # Does pair transfer collapse to the always-alarm policy here?
            assert (score[3] < 0).all()
            exact = torch.minimum(others, hidden) < 0
            self.audit.append(
                torch.stack((exact & (score[1:] >= 0), ~exact & (score[1:] < 0)))
            )
        else:
            self.latest = margins[1:, :, 0].clone()
        self.t += 1
        return torch.cat((ref, score)), pair < 0


def fit(device):
    source = []
    for f in FORCE:
        for lag in LAGS:
            r = Recorder()
            s.simulate(256, TRAIN, lag, f, device, groups=r)
            source.append(torch.stack(r.audit).cpu().numpy())
    a = np.concatenate(source, axis=2)
    # How far can a last-known margin deteriorate over an outage of this age?
    q = [np.quantile(a[:-j] - a[j:], P, axis=(0, 2, 3)) for j in range(1, AGES + 1)]
    return np.maximum.accumulate(np.maximum(0, np.array(q).T), axis=1)


def run(device, check):
    assert set(TRAIN).isdisjoint(TEST)
    coeff = fit(device)
    print("Frozen margin deductions", coeff, flush=True)
    rates = torch.tensor(coeff, device=device)
    logs = []
    rows = []
    for f in FORCE:
        for lag in LAGS:
            r = Recorder(rates)
            res, err, _ = s.simulate(16384, TEST, lag, f, device, groups=r)
            assert err.max() < 1e-7 and r.t == s.T
            assert len(r.audit) == sum(b - a for a, b in WINDOWS)
            metrics = {key: v.cpu().numpy() for key, v in res.items()}
            assert (
                not metrics["alarm_diff"][2].any()
                and not metrics["backup_diff"][2].any()
            )
            missed, extra = torch.stack(r.audit).sum(0).cpu().numpy()
            for key, val in (("missed", missed), ("unneeded", extra)):
                metrics[key] = np.pad(val, ((3, 0), (0, 0)), constant_values=-1)
            logs.append(metrics)
            for values in metrics.values():
                np.testing.assert_array_equal(values[5], values[7])
            for i, arm in enumerate(ARMS):
                row = {
                    "n": 16384,
                    "wind": f,
                    "lag": lag,
                    "arm": arm,
                    "seeds": len(TEST),
                    "missing_ticks": 0 if i < 3 else len(r.audit) * len(TEST),
                }
                for key in (
                    "violation",
                    "crowded",
                    "group_only",
                    "group_ticks",
                    "backup",
                    "alarm_diff",
                    "backup_diff",
                    "missed",
                    "unneeded",
                ):
                    row[key] = (
                        ""
                        if i < 3 and key in ("missed", "unneeded")
                        else int(metrics[key][i].sum())
                    )
                rows.append(row)
            print(
                f,
                lag,
                "violations",
                metrics["violation"].sum(1),
                "crowded",
                metrics["crowded"].sum(1),
                "misses",
                missed.sum(1),
                "extra",
                extra.sum(1),
                flush=True,
            )
    arrays = {
        key: np.stack([v[key] for v in logs]).reshape(
            len(FORCE), len(LAGS), len(ARMS), len(TEST)
        )
        for key in logs[0]
    }
    arrays["deduction"] = coeff
    if check:
        with np.load(s.HERE / "transfer.npz") as ref:
            for key, val in arrays.items():
                np.testing.assert_allclose(val, ref[key], rtol=1e-7, atol=1e-7)
        return
    meta = {
        "source": 256,
        "target": 16384,
        "source_seeds": TRAIN,
        "target_seeds": TEST,
        "windows": WINDOWS,
        "missing_block": 0,
        "wind": FORCE,
        "lags": LAGS,
        "arms": ARMS,
        "p": P,
        "discount_m": coeff.tolist(),
        "backend": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }
    (s.HERE / "transfer.json").write_text(json.dumps(meta, indent=2) + "\n")
    np.savez_compressed(s.HERE / "transfer.npz", **arrays)
    with (s.HERE / "transfer.csv").open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    run(args.device, args.check)
