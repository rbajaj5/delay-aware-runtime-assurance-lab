"""Export two verified local close-ups; no graphics interpolation is used for metrics."""

import numpy as np
import torch

import groups
import scale as s


def replay(kind):
    crowd = kind == "groups"
    force = 2 if crowd else 1
    n = s.SIZES[-1]
    with np.load(s.HERE / (kind + ".npz")) as saved:
        ref = {k: v[-1, force - 1, 2] for k, v in saved.items() if k != "error"}
        pick = (
            ref["group_only"][2]
            if crowd
            else (ref["violation"][0] > ref["violation"][2])
        )
        i = np.flatnonzero(pick)[0]
        seed = s.SEEDS[i]
    values, _, (trace, log) = s.simulate(
        n, [seed], 4, force, "cuda", record=True, groups=groups if crowd else None
    )
    for key, value in values.items():
        np.testing.assert_allclose(
            value.cpu().numpy()[:, 0], ref[key][:, i], atol=1e-7, rtol=1e-7
        )
    x = trace[:, [0, 2], :, 0].cpu().numpy()
    log = log[:, [0, 2]].cpu().numpy()
    a = 1 if crowd else 0
    step = 2 if crowd else 1
    spans = step * s.STEP + np.roll(x, -step, -1) - x
    # Use only order-preserving arms when drawing contiguous physical tuples.
    assert (s.STEP + np.roll(x, -1, -1) - x).min() > 0
    t, j = np.unravel_index(spans[:, a].argmin(), spans[:, a].shape)
    if crowd:
        np.testing.assert_allclose(spans.min(-1), log[:, :, 5], atol=1e-8)
    else:
        radius = n * s.STEP / (2 * np.pi)
        np.testing.assert_allclose(
            2 * radius * np.sin(spans.min(-1) / (2 * radius)), log[:, :, 2], atol=1e-8
        )
    ids = (np.arange(-3, 6) + j) % n
    print(kind, seed, t, j, log[t], "min", log[:, :, 2].min(0), flush=True)
    print("first triggers", [np.flatnonzero(v)[0] for v in log[:, :, 0].T])
    local = x[:, :, ids] + np.arange(-3, 6) * s.STEP
    print(local[t])
    return {
        kind + "_" + key: value
        for key, value in {
            "seed": seed,
            "t": t,
            "ids": ids,
            "local": local,
            "log": log,
            "ring": spans.reshape(s.T, 2, -1, s.WIDTH).min(-1).astype("f"),
        }.items()
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    np.savez_compressed(s.HERE / "clips.npz", **replay("episodes"), **replay("groups"))
