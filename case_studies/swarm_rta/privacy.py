"""Simulated private policy selection. Public synthetic experiments, no private release."""
import csv
import numpy as np
import torch
from run import HERE, FIRST, B
import swarm as sim

EPSILONS = (0.,.1,1.,4.,float("inf"))
TARGET = range(81001,81257)
MODES = ("uniform","long_lag")


def masses(device):
    return torch.tensor([[.2]*5,[.05,.05,.10,.20,.60]],device=device,dtype=torch.float64)


def pool(x, mix):
    # One outcome per training history and monitor. Exact finite mixture:
    # sum_lag P(lag) [Q(lag)/P(lag)] E(outcome | lag).
    return torch.einsum("ml,lsb->msb",mix,x.double().mean((1,2)))


def probabilities(cost,eps):
    if eps==float("inf"):
        return torch.nn.functional.one_hot(cost.argmin(-1),cost.size(-1)).double()
    return (-eps*cost/2).softmax(-1)


def experiment(device="cuda"):
    torch.set_num_threads(3)
    train = np.load(HERE/"episodes.npz")
    mix=masses(device)
    # Limit choices to the 16 subsets; no comparison arms used for fitting.
    raw=torch.tensor(train["violated"][:,:,:,:16],device=device,dtype=torch.float64)
    share=torch.tensor(train["override_ticks"][:,:,:,:16],device=device,dtype=torch.float64)/sim.T
    loss=pool(.9*raw+.1*share,mix)
    assert loss.shape==(2,16,B) and loss.max()<=1. and loss.min()>=0.
    assert FIRST+B<=min(TARGET)
    bank=sim.matrices(device)
    out={}
    rows=[]
    for wind in (1.,2.):
        batches=[sim.simulate(TARGET,lag,device,bank,forcing=wind)[0] for lag in sim.LAGS]
        fields={}
        for k in ("violated","override_ticks"):
            v=torch.stack([r[k][:,:,:16] for r in batches])
            out[f"wind{int(wind)}_{k}"]=v.cpu().numpy()
            fields[k]=pool(v,mix)[1].mean(-1)
        for eps in EPSILONS:
            p=probabilities(loss.sum(-1),eps)
            for j,m in enumerate(MODES):
                rows.append(dict(wind=int(wind),training=m,epsilon=eps,
                                 failure_pct=round(100*float(p[j]@fields["violated"]),5),
                                 override_pct=round(100*float(p[j]@fields["override_ticks"])/sim.T,5),
                                 **{f"p_{key}":float(v) for key,v in zip(sim.ARMS[:16],p[j])}))
                print(wind,m,eps,rows[-1]["failure_pct"],rows[-1]["override_pct"])
    return rows,out


if __name__=="__main__":
    rows,out=experiment()
    with (HERE/"selection.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(HERE/"selection_test.npz",**out)
