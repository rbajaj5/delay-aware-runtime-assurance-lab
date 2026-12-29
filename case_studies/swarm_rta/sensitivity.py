"""Exact finite smooth sensitivity on two different graphs. No data release."""
import csv
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BETAS=(.1,.25,.5,1.)
N=256
LABELS=("base","double")


def envelope(values,distance,beta):
    # For each x, max over all y (not just covers oriented upward).
    jumps=(values[...,None,:]-values[...,:,None]).abs()
    local=jumps.masked_fill(distance!=1,0).amax(-1)
    smooth,witness=(local[...,None,:]*torch.exp(-beta*distance)).max(-1)
    return local,smooth,witness


def count_table(n,beta,device):
    k=torch.arange(n+1,dtype=torch.float64,device=device)
    log_risk=-torch.log((k+1)/(n+2))
    d=(k[:,None]-k).abs()
    local,smooth,witness=envelope(log_risk,d,beta)
    return torch.stack([k,log_risk,local,smooth,witness],-1)


def lattice(device):
    ids=torch.arange(16,device=device)
    bits=(ids[:,None]>>torch.arange(4,device=device))%2
    d=(bits[:,None]-bits).abs().sum(-1)
    return d.double()


def write(name,header,rows):
    with (HERE/name).open("w",newline="") as fp:
        w=csv.writer(fp,lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def compute(device="cuda"):
    from swarm import FAULTS,LAYOUTS,LAGS
    fail=torch.tensor(np.stack([np.load(HERE/"episodes.npz")["violated"],
                                np.load(HERE/"challenge.npz")["double"]]),device=device)
    assert fail.shape[-1]==N
    fail=fail[...,:16,:]
    k=fail.sum(-1)
    rate=k.double()/N
    d=lattice(device)
    rows=[]
    nodes=[]
    edges=[]
    settings=list(np.ndindex(*k.shape[:-1]))
    keys=[[LABELS[m],LAGS[l],FAULTS[f],LAYOUTS[g]] for m,l,f,g in settings]
    for beta in BETAS:
        table=count_table(N,beta,device)
        rows.extend([[beta,*r] for r in table.tolist()])
        local,smooth,witness=envelope(rate,d,beta)
        stats=torch.cat([torch.stack([k,local,smooth,witness],-1),table[k][...,1:]],-1)
        for key,batch in zip(keys,stats.reshape(-1,16,8).tolist()):
            for i,(count,ls,ss,w,val,dl,ds,dw) in enumerate(batch):
                nodes.append([*key,f"{i:04b}",beta,int(count),ls,ss,f"{int(w):04b}",val,dl,ds,int(dw)])
    for i in range(16):
        for j in (1,2,4,8):
            if i&j:
                continue
            a,b=fail[...,i,:],fail[...,i+j,:]
            p=torch.stack([a.sum(-1),b.sum(-1),(a>b).sum(-1),(a<b).sum(-1)],-1)
            for key,(n,m,r,h) in zip(keys,p.reshape(-1,4).tolist()):
                edges.append([*key,f"{i:04b}",f"{i+j:04b}",n,m,r,h,m-n])
    common=["disturbance","lag","fault","layout"]
    write("count_curve.csv",["beta","failures","neg_log_rate","local","smooth","witness_count"],rows)
    write("nodes.csv",[*common,"arm","beta","failures","policy_local","policy_smooth",
                       "witness_arm","neg_log_rate","data_local","data_smooth","witness_count"],nodes)
    write("edges.csv",[*common,"lower","upper","before","after","rescued","harmed","net"],edges)
    print("policy edges, node rows, curve rows:",len(edges),len(nodes),len(rows))
    for label in LABELS:
        sub=[r for r in edges if r[0]==label]
        print(label,"increase/tie/decrease",*[sum(np.sign(r[-1])==v for r in sub) for v in (1,0,-1)])
    print("beta 0.1, selected node rows")
    for r in nodes:
        if r[2:4]==["shift","interleave"] and r[4] in ("0110","0111") and r[5]==.1 and r[1] in (4,8):
            print(r)


if __name__=="__main__":
    compute()
