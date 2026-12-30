"""Independent batched binary MLPs. No outcome labels enter the diagnostics."""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from geometry import coordinates, distances, probability

STEP = 10
TASKS = ("moons", "circles", "mixture")
ARMS = ("normal", "frozen", "random_labels", "shuffled_side")
COUNTS = (256, 128, 128, 256)


def make(seed, task, d, arm):
    rng = np.random.default_rng(seed)
    n = sum(COUNTS)
    y = np.concatenate([rng.permutation(np.arange(m) % 2) * 2.0 - 1 for m in COUNTS])
    phi = rng.uniform(0, math.pi, n)
    if task == "moons":
        x = np.stack(
            [
                np.where(y > 0, np.cos(phi), 1 - np.cos(phi)) - 0.5,
                np.where(y > 0, np.sin(phi), 0.5 - np.sin(phi)) - 0.25,
            ],
            1,
        )
        x += rng.normal(0, 0.21, x.shape)
    elif task == "circles":
        x = (
            np.stack([np.cos(2 * phi), np.sin(2 * phi)], 1)
            * np.where(y > 0, 1.0, 0.45)[:, None]
        )
        x += rng.normal(0, 0.128, x.shape)
    elif task == "mixture":
        s = rng.choice([-1.0, 1.0], n)
        x = np.stack([s, y * s], 1) * 0.64 + rng.normal(0, 0.45, (n, 2))
    else:
        raise ValueError(task)
    side = y.copy()
    shuf = np.random.default_rng(1000000 + seed)
    if arm == "random_labels":
        shuf.shuffle(y[:256])
    if arm == "shuffled_side":
        shuf.shuffle(side[256:384])
        shuf.shuffle(side[384:512])
    params = []
    for a, b in [(2, 32), (32, d), (d, 12), (12, 1)]:
        params.extend([rng.normal(0, 1 / math.sqrt(a), (b, a)), rng.normal(0, 0.12, b)])
    return [x, y, side, rng.choice([0.002, 0.005, 0.01]), *params]


def forward(x, p):
    def layer(h, i):
        return h @ p[i].mT + p[i + 1][:, None]

    z = layer(F.relu(layer(x, 0)), 2)
    u = F.relu(layer(z, 4))
    return z, u, layer(u, 6).squeeze(-1)


def ridge(x, y, lam=0.01):
    gram = x.mT @ x
    eye = torch.eye(gram.shape[-1], device=x.device, dtype=x.dtype)
    return torch.linalg.solve_ex(
        gram + eye * (lam * x.shape[1]), x.mT @ y.unsqueeze(-1)
    )[0]


def probe(features, labels):
    # Fit only 256:384; return independent calibration and outcome predictions.
    x = features[:, 256:].double()
    train = x[:, :128]
    x = (x - train.mean(1, keepdim=True)) / train.std(
        1, keepdim=True, correction=0
    ).clamp_min(1e-8)
    y = labels[:, 256:384].double()
    center = y.mean(1, keepdim=True)
    w = ridge(x[:, :128], y - center)
    return (x[:, 128:] @ w).squeeze(-1) + center


def accuracy(pred, y):
    return ((pred > 0) == (y > 0)).double().mean(1)


def center(z):
    return z - z.mean(1, keepdim=True)


def cca(z, y):
    # One-dimensional label side: the sole canonical correlation (ridge floor).
    z = center(z.double())
    y = center(y.double())
    fitted = (z @ ridge(z, y, 1e-7)).squeeze(-1)
    return ((fitted * y).sum(1) / y.square().sum(1)).clamp(0, 1).sqrt()


def cka(z, old):
    z, old = center(z.double()), center(old.double())
    norm = lambda x: x.square().sum((1, 2)).sqrt()
    return norm(z.mT @ old).square() / (norm(z.mT @ z) * norm(old.mT @ old)).clamp_min(
        1e-15
    )


def median(x):
    return x.flatten(1).nanmedian(1).values


def stamp(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def loss(logits, y):
    return F.softplus(-logits * y).mean(1)


def score(x, y, side, p, rate, step, old, history, g, clock):
    device = x.device
    t = stamp(device)
    z, h, f = forward(x, p)
    train = slice(0, 256)
    cal = slice(384, 512)
    # Stored gradient is evaluated now, never after the next optimizer step.
    trainloss = loss(f[:, train], y[:, train])
    grad = torch.autograd.grad(trainloss.sum(), p)
    with torch.no_grad():
        yy = side[:, cal]
        c = z[:, cal].double()
        history.append(c)
        cov = center(c).mT @ center(c) / 128
        var = cov.diagonal(dim1=1, dim2=2).sum(1)
        pred = probe(z, side)
        m = f[:, cal] * yy
        metrics = dict(
            lr=rate,
            train=trainloss,
            valid=loss(f[:, cal], yy),
            grad=sum(v.flatten(1).square().sum(1) for v in grad).sqrt(),
            margin=m.median(1).values,
            margin10=m.kthvalue(13, 1).values,
            cal=accuracy(pred[:, :128], yy),
            cca=cca(c, yy),
            history_cca=cca(torch.cat(history[-3:], 2), yy),
            cka=cka(c, old[0] if old else c),
            trace=var,
            participation=var.square() / cov.square().sum((1, 2)).clamp_min(1e-12),
        )
        # Independent outcome trajectory. Never used as an input, including under shuffle.
        metrics["outcome"] = accuracy(probe(z, y)[:, 128:], y[:, 512:])

        def acc(feats):
            return accuracy(probe(feats, side)[:, :128], yy)

        metrics["relu"] = acc(h[:, :512])
        s = stamp(device)
        clock["core"] += s - t
        a, signed = coordinates(z[:, :512].double(), p[4].double(), p[5].double())
        b = signed.abs()
        metrics.update(
            signed=acc(signed),
            ab=acc(torch.cat((a, b), 2)),
            signed_med=median(signed[:, cal]),
            zeros=(b[:, cal] == 0).sum((1, 2)),
        )
        v = stamp(device)
        clock["geometry"] += v - s
        angle = torch.atan2(a, b)
        # At an immediate hit at the origin, H>0 is false.
        angle = torch.where((a == 0) & (b == 0), -math.pi / 2, angle)
        metrics["angle"] = acc(angle)
        u = stamp(device)
        clock["angle"] += u - v
        hit = probability(a, b)
        metrics["hit"] = acc(hit)
        metrics["angular_error"] = (hit - (0.5 + angle / math.pi)).abs().amax((1, 2))
        k = stamp(device)
        clock["hit"] += k - u
        at, bt = a[:, cal], b[:, cal]
        prev_a, prev_b = old[1:] if old else (at, bt)
        kl, fr = distances(prev_a, prev_b, at, bt)
        metrics.update(
            kl=median(kl),
            fr=median(fr),
            velocity=median(fr) / STEP,
            excluded=(~torch.isfinite(kl)).sum((1, 2)),
            angular_speed=median((hit[:, cal] - probability(prev_a, prev_b)).abs())
            / STEP,
        )
        w = stamp(device)
        clock["motion"] += w - k
        # Exact conditional Bernoulli counts for 32 independent hits, one row per case.
        freq = torch.binomial(torch.full_like(hit, 32), hit, generator=g) / 32
        metrics["mc"] = acc(freq)
        e = stamp(device)
        clock["mc"] += e - w
        # Functional gauge: z -> 3z, next weights -> w/3. Bias fixed.
        alt_z = 3 * z[:, :512]
        alt_w = p[4] / 3
        alt_a, alt_s = coordinates(alt_z.double(), alt_w.double(), p[5].double())
        alt_f = (
            F.relu(alt_z @ alt_w.mT + p[5][:, None]) @ p[6].mT + p[7][:, None]
        ).squeeze(-1)
        metrics.update(
            logit_error=(alt_f - f[:, :512]).abs().amax(1),
            gauge_p_error=(probability(alt_a, alt_s.abs()) - hit).abs().amax((1, 2)),
            gauge_kl=median(distances(a, b, alt_a, alt_s.abs())[0]),
        )
        matrix = (
            torch.stack([v.detach().double() for v in metrics.values()], 1)
            .cpu()
            .numpy()
        )
        if not np.isfinite(matrix).all():
            raise FloatingPointError("Degenerate or nonfinite metric")
        return [dict(zip(metrics, vals.tolist(), strict=True)) for vals in matrix], (
            c,
            at,
            bt,
        )


def train(task, d, arm, seeds, device, smoke=False):
    batch = [make(seed, task, d, arm) for seed in seeds]
    x, y, side, rate, *p = [
        torch.as_tensor(np.stack(v), device=device, dtype=torch.float32)
        for v in zip(*batch, strict=True)
    ]
    for u in p:
        u.requires_grad_()
    mom = [torch.zeros_like(u) for u in p]
    vel = [torch.zeros_like(u) for u in p]
    g = torch.Generator(device=device).manual_seed(4000000 + seeds[0])
    history, old, rows = [], None, []
    clock = dict.fromkeys(("core", "geometry", "angle", "hit", "motion", "mc"), 0.0)
    for step in range((30 if smoke else 120) + 1):
        if step % STEP == 0:
            values, old = score(x, y, side, p, rate, step, old, history, g, clock)
            rows.extend(
                dict(seed=seed, step=step, **r)
                for seed, r in zip(seeds, values, strict=True)
            )
        if arm == "frozen" or step == (30 if smoke else 120):
            continue
        f = forward(x[:, :256], p)[2]
        grads = torch.autograd.grad(loss(f, y[:, :256]).sum(), p)
        with torch.no_grad():
            for param, m, v, grad in zip(p, mom, vel, grads, strict=True):
                m.lerp_(grad, 0.1)
                v.mul_(0.999).addcmul_(grad, grad, value=0.001)
                ratio = (m / (1 - 0.9 ** (step + 1))) / (
                    (v / (1 - 0.999 ** (step + 1))).sqrt() + 1e-8
                )
                param.sub_(rate.view(-1, *([1] * (param.ndim - 1))) * ratio)
    return rows, clock
