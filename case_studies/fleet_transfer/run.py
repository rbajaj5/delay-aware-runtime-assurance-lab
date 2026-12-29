"""Run from this directory. CPU --check does not overwrite the CUDA record."""
import argparse
import json
import time

import numpy as np
import torch

from dispatch import POLICIES, THRESHOLD, replay
from model import HERE, MAX, TEST, jobs, train

ORIGINAL = range(23001, 23129)
COMPARISONS = [
    ("release_transfer", "queue"), ("check_transfer", "queue"),
    ("check_transfer", "check_target"), ("check_transfer", "check_scrambled"),
    ("check_transfer", "check_oldest"), ("check_transfer", "check_age"),
    ("check_transfer", "check_rotate"), ("check_transfer", "bound"),
    ("triples", "linear"), ("portfolio", "check_transfer"),
]


class Bench:
    def __init__(self):
        self.ms = []
    def begin(self):
        torch.cuda.synchronize()
        self.start = time.perf_counter_ns()
    def end(self):
        torch.cuda.synchronize()
        self.ms.append((time.perf_counter_ns()-self.start)/1e6)


def evaluate(predictions, scores, mask):
    lost, w, l, a, live = torch.stack(predictions).unbind(-1)
    ids = lost.bool()
    coords = (w[ids], l[ids].clamp_max(MAX), a[ids].clamp_max(MAX))
    truth = live[ids].float()
    unseen = ~mask[coords]
    out = dict(n=len(truth), unseen=int(unseen.sum()))
    for name, estimate in scores.items():
        diff = (estimate[coords]-truth).square()
        out[name] = dict(brier=diff.mean().item(), unseen_brier=diff[unseen].mean().item())
    return out


def paired(metrics, count):
    rng = np.random.default_rng(291)
    ix = rng.integers(count, size=(4000, count))
    out = {}
    for lhs, rhs in COMPARISONS:
        comp = {}
        for key in ("completed", "conflicts", "wait_ticks"):
            diff = np.array(metrics[lhs][key]) - metrics[rhs][key]
            comp[key] = dict(delta=float(diff.mean()),
                             ci95=np.percentile(diff[ix].mean(1), [2.5, 97.5]).tolist(),
                             positive=int((diff>0).sum()), negative=int((diff<0).sum()))
        out[f"{lhs} - {rhs}"] = comp
    return out


def run(device, check):
    torch.set_num_threads(2)
    base = json.loads((HERE.parent/"fleet_interactions"/"batch.json").read_text())
    start = time.perf_counter()
    scores, mask, metadata = train(device)
    study = dict(threshold=THRESHOLD, device=device, torch=torch.__version__, data={})
    if device == "cuda":
        study["gpu"] = torch.cuda.get_device_name()
    for split, seeds in [("replication", ORIGINAL), ("new", TEST)]:
        jobs_list, failures = jobs(seeds)
        data = torch.tensor(jobs_list, device=device)
        dropped = torch.tensor(failures, device=device)
        rec = dict(seeds=list(seeds), conditions={})
        study["data"][split] = rec
        for mode in ("clean", "drop", "outage"):
            metrics, summary, trace = {}, {}, {}
            for name in POLICIES:
                log = mode == "outage" and split == "replication"
                res, sample, pred = replay(data, dropped, mode, name, scores, log)
                if log:
                    trace[name] = sample
                metrics[name] = {k: v.tolist() for k, v in res.items()}
                if split=="replication" and name in ("zero","queue"):
                    for k, old in zip(("completed","conflicts","wait_ticks"),
                                      ("completed","conflict_ticks","waiting_ticks")):
                        assert metrics[name][k] == base["results"][mode][name][old]
                    if log:
                        assert sample["start"] == base["replay"]["arms"][name]["start"]
                if name == "queue" and mode != "clean":
                    brier = evaluate(pred, scores, mask)
                if name != "zero" and not name.startswith("release"):
                    assert not res["conflicts"].any()
                if mode == "clean":
                    assert metrics[name] == metrics["queue" if name != "zero" else "zero"] == metrics["zero"]
                summary[name] = {k: float(np.mean(v)) for k,v in metrics[name].items()}
                summary[name]["episodes_with_overlap"] = sum(x>0 for x in metrics[name]["conflicts"])
            rec["conditions"][mode] = dict(means=summary, metrics=metrics,
                                            paired=paired(metrics,len(seeds)),
                                            forecast=None if mode=="clean" else brier)
            if trace:
                rec["example"] = dict(jobs=jobs_list[0], replay=trace)
            print(split,mode,flush=True)
            if mode=="outage":
                for k,v in summary.items():
                    print(k, *[round(x,4) for x in v.values()])
                print(brier)
    if check:
        ref = json.loads((HERE/"results.json").read_text())
        for s, block in study["data"].items():
            for m, condition in block["conditions"].items():
                for name, row in condition["metrics"].items():
                    old = ref["data"][s]["conditions"][m]["metrics"][name]
                    assert row == old, (s, m, name)
        print("All per-seed decisions metrics match.")
        return
    if device == "cuda":
        study["seconds_including_fit_and_analysis"] = time.perf_counter() - start
        study["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
        bench = Bench()
        for _ in range(16):
            replay(data[:1], dropped[:1], "outage", "check_transfer", scores, timer=bench)
        # Discard first fleet; exclude sensor transport, simulator truth and scoring.
        wall = np.array(bench.ms).reshape(-1,48,2)[1:].sum(-1).ravel()
        study["single_fleet_ms"] = dict(n=len(wall), median=float(np.median(wall)),
                                        p99=float(np.percentile(wall,99)), max=float(wall.max()))
        print(study["single_fleet_ms"])
    (HERE/"results.json").write_text(json.dumps(study, separators=(",",":"), allow_nan=False)+"\n")
    (HERE/"factors.json").write_text(json.dumps(metadata, separators=(",",":"))+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    run(args.device, args.check)
