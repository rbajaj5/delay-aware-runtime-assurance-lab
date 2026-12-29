"""Post-hoc sensitivity: 10% get four extra service ticks. No refitting."""
import argparse
import json
import torch
from model import HERE, TEST, jobs, train
from dispatch import POLICIES, replay


def stress(device):
    scores, _, _ = train(device)
    rows, failures = jobs(TEST)
    data = torch.tensor(rows, device=device)
    dropped = torch.tensor(failures, device=device)
    late = torch.rand(len(rows),48,generator=torch.Generator().manual_seed(417)) < .10
    data[:,:,2] += 4 * late.to(device)
    out = dict(seeds=list(TEST), late=int(late.sum()), above_six=int((data[:,:,2]>6).sum()),
               extra_ticks=4, probability=.10, rng=417, device=device, results={})
    for name in POLICIES:
        res, _, _ = replay(data, dropped, "outage", name, scores)
        finished = res["completed"].float().mean().item()
        overlaps = int((res["conflicts"]>0).sum())
        print(name, finished, overlaps)
        out["results"][name] = dict(finished=finished, episodes_with_overlap=overlaps,
                                    metrics={k:v.tolist() for k,v in res.items()})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    path = HERE/"stress.json"
    if check:
        assert stress("cuda")==json.loads(path.read_text())
    else:
        path.write_text(json.dumps(stress("cuda"),separators=(",",":"))+"\n")
