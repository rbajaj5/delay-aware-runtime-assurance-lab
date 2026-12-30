"""Post-hoc path-budget and ID stability check on 20 stored test seeds per task."""

import numpy as np
import torch

from compare import load, table
from exit_law import directions, law, walk


def reconstruct(x):
    # Restore normals up to orthogonal transformation using their Gram matrix.
    ii, jj = torch.triu_indices(4, 4, 1)
    g = torch.eye(4, dtype=x.dtype, device=x.device).expand(*x.shape[:-1], 4, 4).clone()
    g[..., ii, jj] = g[..., jj, ii] = x[..., 4:10]
    val, vec = torch.linalg.eigh(g)
    w = vec[..., -2:] * val[..., None, -2:].clamp_min(0).sqrt()
    return w / w.norm(dim=-1, keepdim=True)


def main():
    rows = []
    rng = np.random.default_rng(141)
    for task in ("circles", "moons", "mixture"):
        a = load("test_" + task + "_2_4_normal")
        x = torch.tensor(
            a["geom"][:20, 6, :2], device="cuda", dtype=torch.float64
        ).reshape(-1, 28)
        n = reconstruct(x)
        original = torch.tensor(a["prob"][:20, 6, :2], device="cuda").reshape(-1, 4)

        def draw(offset):
            group = []
            for chunk in range(8):
                u = directions(2048, 2, 128, offset + chunk, "cuda", x.dtype)
                group.append(walk(n, x[:, :4], u, 1e-5)[0])
            return torch.cat(group, 1)

        ref = law(draw(7340), 4)[:, :4]
        samples = draw(9340)
        # Compare the four-face law to dropping gate 4 and conditioning on not hitting it.
        ablated = law(
            walk(
                n[:, :3], x[:, :3], directions(4096, 2, 128, 742, "cuda", x.dtype), 1e-5
            )[0],
            3,
        )[:, :3]
        tv = lambda p, q: float((0.5 * (p - q).abs().sum(-1)).mean())
        normalize = lambda p: p / p.sum(-1, keepdim=True)
        ref = normalize(ref)
        keep = ref[:, 3] < 0.99
        shift = tv(normalize(ref[keep, :3]), normalize(ablated[keep]))
        perm = torch.tensor(
            np.array([rng.permutation(4) for _ in range(len(x))]), device=x.device
        )
        for count in (64, 256, 1024, 4096, 16384):
            obs = law(samples[:, :count], 4)
            p = normalize(obs[:, :4])
            rows.append(
                dict(
                    task=task,
                    n=count,
                    cells=len(x),
                    unresolved=float(obs[:, 4].mean()),
                    tv_to_reference=tv(p, ref),
                    map_disagreement=float(
                        (p.argmax(1) != ref.argmax(1)).double().mean()
                    ),
                    tv_random_ID=tv(p.gather(1, perm), ref),
                    tv_retained64=tv(original, ref),
                    fourth_removal_tv=shift,
                    eligible_cells=int(keep.sum()),
                )
            )
    table("budget", rows)


if __name__ == "__main__":
    main()
