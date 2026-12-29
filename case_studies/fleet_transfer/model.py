"""Masked conditional occupancy tensor; all times are relative to the grant."""
import hashlib
import json
import random
import subprocess
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SOURCE = "experiments/20261027_gpu_fleet_scaleup/evidence_v2/summary.json"
TRAIN = range(31001, 31005)
TEST = range(41001, 41513)
RANK = 3
MAX = 24  # last blackout tick is 23; longer drop runs saturate the age index
FIT_SEED = 143


def source_data():
    path = HERE.parents[1] / SOURCE
    data = path.read_bytes() if path.exists() else subprocess.check_output(
        ["git", "show", "HEAD:" + SOURCE], cwd=HERE)
    doc = json.loads(data)
    missions = []
    for ep in doc["episodes"]:
        if (ep["policy"], ep["profile"]) != ("queue_aware", "timely"):
            continue
        assert not ep["disarmed"] and ep["completed"] == 16
        for i in range(16):
            times = {e["event"]: e["t"] for e in ep["events"] if e["drone"] == i}
            missions.append([ep["seed"], i, i % 4, i // 4,
                             round(times["FINISH"] - times["GRANT"], 3)])
    assert len(missions) == 128
    return missions, hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def jobs(seeds):
    roads, missing = [], []
    for seed in seeds:
        r = random.Random(seed)
        roads.append([(r.randrange(4), r.randrange(16), r.randint(2, 6)) for _ in range(48)])
        missing.append([[r.random() < .20 for _ in range(48)] for _ in range(48)])
    return roads, missing


def waves(data):
    z, a, _ = data.unbind(-1)
    priority = a * 48 + torch.arange(48, device=z.device)
    return ((z[:, :, None] == z[:, None, :]) &
            (priority[:, :, None] > priority[:, None, :])).sum(-1).clamp(max=3)


def table(duration, wave, device):
    # At grant the owner is positive. Condition on the last positive report
    # at lag l, D > l. Later reports are withheld. Include each eligible
    # mission once per cell, not as independent trials across cells.
    a = torch.arange(MAX + 1, device=device)
    live = duration[:, None] > a
    cells = torch.arange(4, device=device)
    valid = ((wave[:, None, None, None] == cells[None, :, None, None])
             & live[:, None, :, None] & (a[:, None] < a[None, :]))
    n = valid.sum(0)
    y = (valid & live[:, None, None, :]).sum(0)
    return n, y


def fit(n, y, steps, init=None):
    gen = torch.Generator(device="cpu").manual_seed(FIT_SEED)
    factors = [(.5 * torch.randn(size, RANK, generator=gen)).to(n.device)
               for size in n.shape]
    if init is not None:
        # Domain-specific wave factors, transferred confirmation and age factors.
        factors[1:] = [v.clone() for v in init[1:]]
    opt = torch.optim.Adam([v.requires_grad_() for v in factors], lr=.05)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logit = torch.einsum("wr,lr,ar->wla", *factors)
        loss = ((n * torch.nn.functional.softplus(logit) - y * logit).sum() / n.sum()
                + .0005 * sum(v.square().mean() for v in factors))
        loss.backward()
        opt.step()
    return [v.detach() for v in factors]


def train(device):
    rows, sha = source_data()
    d = torch.tensor([r[-1] for r in rows], device=device)
    wave = torch.tensor([r[3] for r in rows], device=device)
    n, y = table(d / d.mean() * 4., wave, device)
    source = fit(n, y, 180)
    # Shuffle the time coordinates of the learned prior, not the car examples.
    perm = torch.randperm(MAX + 1, generator=torch.Generator().manual_seed(71))
    scrambled = [source[0], source[1][perm], source[2][perm]]
    data = torch.tensor(jobs(TRAIN)[0], device=device)
    counts, alive = table(data[:, :, 2].flatten(), waves(data).flatten(), device)
    mask = torch.rand(counts.shape, generator=torch.Generator().manual_seed(93)) >= .25
    obs = mask.to(device) & (counts > 0)
    models = {"source": source}
    for name, start in [("target", None), ("transfer", source), ("scrambled", scrambled)]:
        models[name] = fit(counts * obs, alive * obs, 80, start)
    scores = {k: torch.sigmoid(torch.einsum("wr,lr,ar->wla", *v)) for k, v in models.items()}
    a = torch.arange(MAX + 1, device=device)
    scores["age"] = ((6 - a).clamp(min=0, max=5)[None, :] /
                     (6 - a).clamp(min=1, max=5)[:, None]).expand_as(scores["target"])
    evidence = dict(path=SOURCE, sha256_lf=sha, source_rows=rows, scale_s_per_tick=d.mean().item()/4,
                    train_seeds=list(TRAIN), cp_rank=RANK, init=FIT_SEED,
                    target_observed=int(obs.sum()), target_supported=int((counts > 0).sum()),
                    observed=obs.tolist(), factors={k: [v.tolist() for v in vs] for k, vs in models.items()})
    return scores, obs, evidence
