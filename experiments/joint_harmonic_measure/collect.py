"""New data, same trainer and disjoint reference probe as the single-line case."""

import argparse
import gzip
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from exit_law import cell, directions, law, sync, walk, wedge_prob

BASE = Path(__file__).resolve().parents[2] / "case_studies" / "harmonic_measure"
sys.path.insert(0, str(BASE))
import learn
from run import sha
from forecast import dump

ROOT = Path("results")
IMAGE = ("mnist", "fashion", "cifar")
MAKE = learn.make
SCORE = learn.score
DRAWS = 64
POINTS = 16


def plan():
    for stage, base, tasks in [
        ("dev", 100000, ["moons", "circles"]),
        ("test", 110000, ["moons", "circles", "mixture"]),
    ]:
        for i, t in enumerate(tasks):
            yield stage, t, 2, 4, "normal", base + 1000 * i, 64
    for i, t in enumerate(("xor", "low", "high", "spiral", *IMAGE)):
        yield "extra", t, 2, 4, "normal", 120000 + 1000 * i, 24
    for i, (d, m) in enumerate(
        [
            (2, 2),
            (2, 3),
            (4, 4),
            (8, 4),
            (16, 4),
            (32, 4),
            (64, 4),
            (128, 4),
            (2, 8),
            (2, 16),
            (2, 32),
            (2, 64),
        ]
    ):
        yield "extra", "circles", d, m, "normal", 130000 + 1000 * i, 20
    for arm in ("frozen", "shuffled_side", "random_labels", "overfit", "four", "sign"):
        for i, t in enumerate(
            ["moons", "circles"] if arm in ("four", "sign") else ["circles"]
        ):
            yield (
                "extra",
                t,
                2,
                4,
                arm,
                110000 + 1000 * int(t == "circles"),
                64 if arm in ("four", "sign") else 20,
            )


def images(task):
    file = Path("cache") / (task + ".npz")
    if file.exists():
        return np.load(file)
    root = Path(os.environ.get("IMAGE_ROOT", "cache"))
    out = {}
    for split, idx in [("train", "train"), ("test", "t10k")]:
        if task == "cifar":
            for k, label in enumerate(["airplane", "automobile"]):
                paths = sorted((root / "cifar10" / split / label).glob("*.png"))
                if len(paths) < 1000:
                    raise ValueError("need CIFAR-10 class folders")
                out[split + str(k)] = np.stack(
                    [np.array(Image.open(p).convert("RGB")) for p in paths]
                ).reshape(len(paths), -1)
        else:
            src = (
                Path("cache")
                if task == "mnist"
                else root / "fashion_mnist/FashionMNIST/raw"
            )

            def read(kind, skip):
                with gzip.open(src / f"{idx}-{kind}-ubyte.gz") as f:
                    return np.frombuffer(f.read(), np.uint8, offset=skip)

            labels = read("labels-idx1", 8)
            x = read("images-idx3", 16).reshape(-1, 784)
            for k, label in enumerate([3, 8] if task == "mnist" else [0, 6]):
                out[split + str(k)] = x[labels == label]
    np.savez(file, **out)
    return out


def sample(seed, task, d, arm, m, data):
    xy = task if task in learn.TASKS else "mixture"
    x, y, side, rate, *params = MAKE(seed, xy, d, arm)
    g = np.random.default_rng(500000 + seed)
    if task in IMAGE:
        x = np.empty((len(y), data["test0"].shape[1]))
        for split, ids in [("train", np.arange(512)), ("test", np.arange(512, 768))]:
            for k in range(2):
                take = ids[y[ids] == 2 * k - 1]
                a = data[split + str(k)]
                x[take] = a[g.choice(len(a), len(take), replace=False)] / 255.0 - 0.5
        params[0] = g.normal(0, 1 / math.sqrt(x.shape[1]), (32, x.shape[1]))
    elif task in ("low", "high"):
        s = g.choice([-1.0, 1.0], len(y))
        x = 0.64 * np.stack([s, y * s], 1) + g.normal(
            0, 0.24 if task == "low" else 0.7, x.shape
        )
    elif task == "xor":
        x = g.uniform(-1, 1, x.shape)
        x[:, 1] = np.sign(x[:, 0]) * abs(x[:, 1]) * y
    elif task == "spiral":
        r = g.uniform(0.1, 1, len(y))
        phi = 4.5 * r + math.pi * (y > 0)
        x = r[:, None] * np.stack([np.cos(phi), np.sin(phi)], 1) + g.normal(
            0, 0.06, x.shape
        )
    params[4] = params[4][:m] if m <= 12 else g.normal(0, 1 / math.sqrt(d), (m, d))
    params[5] = params[5][:m] if m <= 12 else g.normal(0, 0.12, m)
    params[6] = g.normal(0, 1 / math.sqrt(m), (1, m))
    if arm == "overfit":
        x[:256] = np.tile(x[:16], (16, 1))
        y[:256] = np.tile(y[:16], 16)
    if arm in ("four", "sign"):
        # Monotone quantile coupling to original initial entries. Continuous
        # output weights/biases and gate normals avoid zero discrete gates.
        from scipy.special import ndtr

        for j in [0, 2]:
            w = params[j]
            k = math.sqrt(w.shape[1])
            params[j] = np.sign(w) / k
            if arm == "four":
                params[j] *= math.sqrt(3) * (np.abs(ndtr(w * k) - 0.5) > 1 / 3)
    return [x, y, side, rate, *params]


def entropy(p):
    return -(p * p.clamp_min(1e-24).log()).sum(-1)


def speed(p, q):
    return 2 * ((p.sqrt() * q.sqrt()).sum(-1).clamp(0, 1)).acos() / 10


def wasserstein(p, q, d, e):
    # 1-Wasserstein of the distributions pushed onto radial facet distances.
    values, order = torch.cat([d, e], -1).sort(-1)
    cdf = torch.cat([p, -q], -1).gather(-1, order).cumsum(-1)
    return (cdf[..., :-1].abs() * values.diff(dim=-1)).sum(-1)


def info(p, label, group):
    # Weighted contingency for a random example, then a random first facet.
    # Miller-type iid corrections are inappropriate for repeated rays.
    def h(ix, k):
        w = torch.nn.functional.one_hot(ix, k).double()
        mass = w.mT @ p / p.shape[1]
        prob = mass.sum(-1)
        return (prob * entropy(mass / prob.clamp_min(1e-24)[..., None])).sum(1)

    return h(group, 2) - h(2 * group + label, 4)


def block(job, device, out, micro):
    phase, task, d, m, arm, first, n = job
    data = dict(images(task)) if task in IMAGE else {}
    seeds = list(range(first, first + n))
    state = {}
    frames = []
    costs = [0.0, 0.0, 0.0]
    sub = min(d, m)
    steps = 108 if sub == 2 else 256

    def maker(seed, t, width, a):
        return sample(seed, t, width, a, m, data)

    def hooked(x, y, side, p, rate, step, old, history, g, clock):
        start = sync()
        rows, old_state = SCORE(x, y, side, p, rate, step, old, history, g, clock)
        costs[0] += sync() - start
        with torch.no_grad():
            start = sync()
            z = learn.forward(x[:, 384:512], p)[0]
            c = z.double()
            eigen = torch.linalg.eigvalsh(
                learn.center(c).mT @ learn.center(c) / 128
            ).clamp_min(0)
            normal, b = cell(c[:, :POINTS], p[4].double(), p[5].double())
            gram = normal @ normal.mT
            ii, jj = torch.triu_indices(m, m, offset=1, device=device)
            cos = gram[..., ii, jj].clamp(-1, 1)
            wedge = wedge_prob(b[..., ii], b[..., jj], cos)
            signed = c[:, :POINTS] @ p[4].double().mT + p[5].double()[:, None]
            angle = torch.atan2(
                (
                    c[:, :POINTS]
                    @ torch.stack((-p[4][:, :, 1::2], p[4][:, :, ::2]), -1)
                    .flatten(2)
                    .double()
                    .mT
                ),
                signed.abs(),
            )
            ordered = b.sort(-1).values
            radius = ordered[..., 0]
            scale = b.mean(-1, keepdim=True)
            soft = (-b / scale).softmax(-1)
            prev = state.get("soft", soft)
            lane = side[:, 384 : 384 + POINTS].gt(0).long()
            ev = eigen / eigen.sum(-1, keepdim=True).clamp_min(1e-14)
            det = dict(
                nearest=radius.mean(1),
                ratio=(radius / ordered[..., 1]).mean(1),
                spread=ordered.std(-1).mean(1),
                far=ordered[..., -1].mean(1),
                softH=entropy(soft).mean(1),
                softV=speed(soft, prev).mean(1),
                wedges=(wedge - 0.5).abs().mean((1, 2)),
                wedgeV=(wedge - state.get("wedge", wedge)).abs().mean((1, 2)),
                activation=(signed > 0).double().mean((1, 2)),
                pairangle=cos.acos().mean((1, 2)),
                coherence=cos.square().mean((1, 2)),
                effective=entropy(ev).exp(),
                leading=ev[:, -1],
                validation=learn.accuracy(
                    learn.forward(x[:, 384:512], p)[2], side[:, 384:512]
                ),
                pattern=((signed > 0) != state.get("pattern", signed > 0))
                .double()
                .mean((1, 2)),
            )
            state.update(soft=soft, wedge=wedge, pattern=signed > 0)
            geom = torch.cat(
                [b, cos, signed.sign(), ordered, wedge, angle / math.pi], -1
            )
            if m == 4:
                frames.append({"geom": geom.cpu().numpy().astype("float32")})
            costs[1] += sync() - start
            start = sync()
            if d > m:
                basis = torch.linalg.qr(p[4].double().mT, mode="reduced").Q
                normal = normal @ basis[:, None]

            # Shared across time, independent seed banks across runs, and
            # common directions across examples within a run. Use nearest-scale units.
            def estimate(offset):
                banks = []
                for lo in range(0, n, micro):
                    hi = min(n, lo + micro)
                    u = torch.stack(
                        [
                            directions(
                                DRAWS,
                                sub,
                                steps,
                                8000000 + offset + s,
                                device,
                                torch.float32,
                            )
                            for s in seeds[lo:hi]
                        ],
                        1,
                    )
                    u = u[:, :, None].expand(-1, -1, POINTS, -1, -1).flatten(1, 2)
                    idx = walk(
                        normal[lo:hi].flatten(0, 1).float(),
                        b[lo:hi].flatten(0, 1).float(),
                        u,
                        5e-4,
                    )[0]
                    banks.append(law(idx, m).reshape(-1, POINTS, m + 1))
                return torch.cat(banks)

            freq = estimate(0)
            if (freq[..., -1] == 1).any():
                raise ValueError("no exits")
            valid = freq[..., :-1] / (1 - freq[..., -1:])
            if m == 4:
                frames[-1]["prob"] = valid.cpu().numpy().astype("float32")
                frames[-1]["label"] = lane.cpu().numpy().astype("uint8")
            if step in (0, 60, 120):
                copy = estimate(2000000)
                state["noise"] = speed(
                    valid, copy[..., :m] / (1 - copy[..., -1:])
                ).mean(1)
            prior = state.get("v", valid)
            v = speed(valid, prior).mean(1)
            mid = 0.5 * (valid + prior)
            radial = b / scale
            h = entropy(valid)
            tag = (angle.mean(-1) > 0).long()

            def mi(group):
                # Cyclic null on calibration labels; all 15 non-identity rotations.
                return info(valid, lane, group) - torch.stack(
                    [info(valid, lane.roll(k, 1), group) for k in range(1, POINTS)]
                ).mean(0)

            joint = dict(
                H=h.mean(1),
                effective_faces=h.exp().mean(1),
                renyi=-valid.square().sum(-1).log().mean(1),
                peak=valid.amax(-1).mean(1),
                velocityJ=v,
                accel=(v - state.get("speed", v)) / 10,
                js=(entropy(mid) - 0.5 * (h + entropy(prior))).mean(1),
                hellinger=(
                    ((valid.sqrt() - prior.sqrt()).square().sum(-1) / 2).sqrt()
                ).mean(1),
                tv=(0.5 * (valid - prior).abs().sum(-1)).mean(1),
                water=wasserstein(
                    valid, prior, radial, state.get("radial", radial)
                ).mean(1),
                mi=mi(torch.zeros_like(tag)),
                cmi=mi(tag),
                nullspeed=state["noise"],
                censor=freq[..., -1].mean(1),
                relabel=speed(valid.roll(1, 2), prior).mean(1),
            )
            state.update(v=valid, speed=v, radial=radial)
            for field, value in {**det, **joint}.items():
                for row, val in zip(rows, value.tolist(), strict=True):
                    row[field] = val
            costs[2] += sync() - start
        return rows, old_state

    torch.cuda.reset_peak_memory_stats()
    with patch.object(learn, "make", maker), patch.object(learn, "score", hooked):
        rows, _ = learn.train(task, d, arm, seeds, device)
    values = {k: np.array([r[k] for r in rows]).reshape(13, n).T for k in rows[0]}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("nonfinite")
    for k in frames[0] if frames else ():
        values[k] = np.stack([r[k] for r in frames], 1)
    with out.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **values)
    out.with_suffix(".tmp").replace(out)
    return dict(
        job=job,
        seconds=costs,
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        steps=steps,
        chunk=micro,
        censor=float(values["censor"].mean()),
        sha=sha(out),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "dev", "test", "extra", "all"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    if torch.cuda.mem_get_info()[0] < 4 * 2**30:
        raise RuntimeError("insufficient free memory")
    out = ROOT / "records"
    out.mkdir(parents=True, exist_ok=True)
    specs = dict(
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
        devices=[
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ],
        capability=list(torch.cuda.get_device_capability()),
        cuda=torch.version.cuda,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        sha={str(k): sha(k) for k in ("collect.py", "exit_law.py", "PROTOCOL.md")},
    )
    path = ROOT / "registry.json"
    reg = json.loads(path.read_text()) if path.exists() else dict(spec=specs, runs={})
    if json.loads(json.dumps(specs)) != reg["spec"]:
        raise ValueError("changed protocol or environment")
    for job in plan():
        key = "_".join(map(str, job[:5]))
        if args.stage == "pilot":
            job = (*job[:5], 99900, 4)
            key = "pilot"
        elif job[0] != args.stage and args.stage != "all":
            continue
        dest = out / (key + ".npz")
        if key in reg["runs"]:
            if sha(dest) != reg["runs"][key]["sha"]:
                raise ValueError("changed data")
        else:
            micro = 16
            while True:
                try:
                    result = block(job, device, dest, micro)
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro == 1:
                        raise
                    micro //= 2
                    torch.cuda.empty_cache()
            reg["runs"][key] = result
            dump(path, reg)
            print(
                key,
                round(sum(result["seconds"]), 2),
                round(result["censor"], 6),
                flush=True,
            )
        if args.stage == "pilot":
            break


if __name__ == "__main__":
    main()
