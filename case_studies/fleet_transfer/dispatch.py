"""Closed-loop FIFO allocation. Policy sees reports, never the hidden dwell."""
import torch
from model import MAX, waves

POLICIES = (
    "zero", "queue", "bound", "release_source", "release_target", "release_transfer",
    "check_rotate", "check_oldest", "check_age", "check_target", "check_scrambled",
    "check_transfer", "linear", "triples", "portfolio",
)
THRESHOLD = .10


def portfolio(u, eligible):
    # min .5 sum d_i w_i^2 - u.w, w>=0, sum w=1 if eligible.
    # On a fixed active set w_i=(u_i-lambda)/d_i. Remove nonpositives.
    d = u * (1-u) + .05
    active = eligible
    for _ in range(u.shape[-1]):
        inv = active / d
        lam = ((u * inv).sum(-1, keepdim=True) - 1) / inv.sum(-1, keepdim=True).clamp_min(.001)
        w = ((u - lam) * inv).clamp_min(0)
        active = active & (w > 0)
    return w, lam


def plan(name, t, held, visible, age, last, wave, zones, waiting, scores, coin):
    # No actual service-end time, post-hoc trace, or unobserved state here.
    lost = held & ~visible
    if name in ("queue", "zero", "bound"):
        release = {"queue": torch.zeros_like(lost), "zero": lost,
                   "bound": lost & (age >= 6)}[name]
        return release, torch.zeros_like(lost)
    kind = name.split("_")[-1]
    p = scores.get(kind, scores["transfer"])[wave, last.clamp(0, MAX), age.clamp(0, MAX)]
    if name.startswith("release"):
        return lost & (p <= THRESHOLD), torch.zeros_like(lost)
    # For check policies there is at most one held owner per zone.
    available = lost & (waiting > 0)
    if name == "portfolio":
        # Four bay weights, then one deterministic-seed categorical draw.
        z = torch.arange(4, device=held.device)
        inc = (zones[:, :, None] == z) & available[:, :, None]
        u = ((1 - p)[:, :, None] * inc).sum(1)
        weights, _ = portfolio(u, inc.any(1))
        cdf = weights.cumsum(1)
        checked = (inc & ((cdf > coin) & ((cdf - weights) <= coin))[:, None, :]).any(2)
        # Rounding at a boundary must never grant a second check.
        checked = checked & (checked.int().cumsum(1) == 1)
    else:
        priority = 1 - p
        if name == "check_oldest":
            priority = age.float()
        elif name == "check_rotate":
            priority = -((zones - t) % 4).float()
        elif name in ("linear", "triples"):
            priority = priority * waiting
            if name == "triples":
                # One owner plus each pair of waiting requests, in addition
                # to the owner-waiter pairs. No cubic tensor materialized.
                priority = priority + (1-p) * (waiting * (waiting-1) // 2)
        idx = torch.where(available, priority, -torch.inf).argmax(1, keepdim=True)
        checked = available & (torch.arange(48, device=held.device) == idx)
    return torch.zeros_like(lost), checked


def replay(data, dropped, mode, name, scores, log=False, timer=None):
    dev = data.device
    zone, arrival, dwell = data.unbind(-1)
    order = waves(data)
    ids = torch.arange(48, device=dev)
    inc = zone[:, :, None] == torch.arange(4, device=dev)
    start = torch.full_like(zone, -1)
    last = torch.zeros_like(zone)
    held = torch.zeros_like(zone, dtype=torch.bool)
    totals = torch.zeros((len(data), 6), device=dev, dtype=torch.long)
    events, predictions = [], []
    coin = torch.rand(48, len(data), 1, generator=torch.Generator().manual_seed(2771)).to(dev)
    visible = torch.ones_like(dropped)
    if mode == "drop":
        visible = ~dropped
    elif mode == "outage":
        visible[:, 9:24] = False
    else:
        assert mode == "clean"
    for t in range(48):
        live = (start >= 0) & (start + dwell > t)
        seen = visible[:, t]
        report = live & seen
        if timer is not None:
            timer.begin()
        held = torch.where(seen, report, held)
        age = t - start
        last = torch.where(report, age, last)
        ready = (arrival <= t) & (start < 0)
        count = (inc & ready[:, :, None]).sum(1)
        q = count.gather(1, zone)
        release, check = plan(name, t, held, seen, age, last, order, zone, q, scores, coin[t])
        if timer is not None:
            timer.end()
        if name == "queue":
            # Fixed distribution of missing reports for fair Brier comparisons.
            predictions.append(torch.stack([held & ~seen, order, last, age, live], -1))
        verified = check & ~live
        if timer is not None:
            timer.begin()
        last = torch.where(check & live, age, last)
        held = held & ~(release | verified)
        busy = (inc & held[:, :, None]).any(1)
        eligible = inc & ready[:, :, None] & ~busy[:, None, :]
        ranks = torch.where(eligible, (arrival*48 + ids)[:, :, None], 49*48)
        new = (eligible & (ranks == ranks.amin(1, keepdim=True))).any(2)
        start = torch.where(new, t, start)
        held = held | new
        if timer is not None:
            timer.end()
        truth = (inc & (live | new)[:, :, None]).sum(1)
        totals += torch.stack([(truth > 1).sum(1), check.sum(1), verified.sum(1),
                               (release & live).sum(1), release.sum(1), (check.sum(1)>1).long()], 1)
        if log:
            events.append(torch.stack([new[0], check[0], verified[0], release[0], held[0]]))
    result = dict(completed=((start >= 0) & (start+dwell <= 48)).sum(1),
                  wait_ticks=(torch.where(start >= 0, start, 48)-arrival).sum(1),
                  conflicts=totals[:, 0], checks=totals[:, 1], cleared=totals[:, 2],
                  early_release=totals[:, 3], releases=totals[:, 4])
    assert not totals[:, 5].any()
    record = {}
    if log:
        record["start"] = start[0].tolist()
        record["events"] = [{k: [i for i,b in enumerate(field) if b] for k,field in
                            zip(("grant","probe","clear","predict_release","held"), step)}
                            for step in torch.stack(events).tolist()]
    return result, record, predictions
