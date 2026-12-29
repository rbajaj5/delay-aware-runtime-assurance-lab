"""Matched synthetic fleet. CUDA batched FIFO dispatch and masked tensor audit."""
import argparse
import json
from pathlib import Path
import random

import torch

ROOT=Path(__file__).resolve().parent
N,Z,H,B=48,4,48,128
SEED=23001
ARMS=("zero","queue")
MODES=("clean","drop","outage")
NAMES=["Market","Mission","Howard","Folsom"]


def inputs():
    jobs=[]
    failures=[]
    for seed in range(SEED,SEED+B):
        rng=random.Random(seed)
        jobs.append([(rng.randrange(Z),rng.randrange(16),rng.randint(2,6)) for _ in range(N)])
        failures.append([[rng.random()<.20 for _ in range(N)] for _ in range(H)])
    return jobs,failures


def experiment(device):
    jobs,failures=inputs()
    data=torch.tensor(jobs,device=device)
    zone,arrival,dwell=data.unbind(-1)
    oid=torch.arange(N,device=device)
    inc=zone[:,:,None]==torch.arange(Z,device=device)
    observed=~torch.tensor(failures,device=device)
    clock=torch.arange(H,device=device)
    outage=(clock>=9)&(clock<24)
    masks=(torch.ones_like(observed),observed,~outage[None,:,None].expand_as(observed))
    results={}
    sample={}
    for mode,mask in zip(MODES,masks):
        results[mode]={}
        for arm in ARMS:
            start=torch.full_like(zone,-1)
            held=torch.zeros_like(zone,dtype=torch.bool)
            busy_ticks=[]
            groups=[]
            blind=[]
            for t in range(H):
                active=(start>=0)&(start+dwell>t)
                # Per-vehicle observations before dispatch. Never use hidden truth
                # to clear an unobserved reservation in the queue-aware arm.
                seen=mask[:,t,:]
                observed_active=active&seen
                held=observed_active if arm=="zero" else torch.where(seen,observed_active,held)
                occupied=(inc&held[:,:,None]).any(1)
                ready=(arrival<=t)&(start<0)
                eligible=inc&ready[:,:,None]&~occupied[:,None,:]
                ranks=torch.where(eligible,(arrival*N+oid)[:,:,None],(H+1)*N)
                chosen=eligible&(ranks==ranks.amin(1,keepdim=True))
                new=chosen.any(2)
                held=held|new
                start=torch.where(new,t,start)
                busy_ticks.append(inc&(active|new)[:,:,None])
                groups.append(inc&(active|ready)[:,:,None])
                blind.append((inc&active[:,:,None]&~seen[:,:,None]).any(1)&chosen.any(1))
            # X[b,i,z,t]: demand group. Y is ground-truth occupancy after
            # admission, never fed into the controller at the same tick.
            X=torch.stack(groups,-1).float()
            Y=torch.stack(busy_ticks,-1).float()
            n=Y.sum(1)
            group=X.sum(1)
            pairs=torch.einsum("bizt,bjzt->bij",X,X)
            # All unordered triples per zone-time, without materializing N^3.
            triples=(group*(group-1)*(group-2)/6).sum((1,2))
            # Full third-order contraction for the first episode only.
            tensor=torch.einsum("izt,jzt,kzt->ijk",X[0],X[0],X[0])
            ids=torch.combinations(oid,r=3)
            assert tensor[ids[:,0],ids[:,1],ids[:,2]].sum()==triples[0]
            assert torch.equal((pairs.sum((1,2))-group.sum((1,2)))/2,
                               (group*(group-1)/2).sum((1,2)))
            finished=((start>=0)&(start+dwell<=H)).sum(1)
            wait=torch.where(start>=0,start-arrival,H-arrival).sum(1)
            cols=dict(conflict_ticks=(n>1).sum((1,2)),completed=finished,
                      waiting_ticks=wait,peak_group=group.amax((1,2)),triple_ticks=triples,
                      blind_grants=torch.stack(blind,-1).sum((1,2)))
            results[mode][arm]={k:v.int().cpu().tolist() for k,v in cols.items()}
            if mode=="outage":
                sample[arm]=dict(start=start[0].tolist(),observed=mask[0].int().tolist(),
                                 group=X[0].int().tolist(),occupancy=Y[0].int().tolist(),
                                 pair=pairs[0].int().tolist(),triple_ticks=int(triples[0]))
    assert results["clean"]["zero"]==results["clean"]["queue"]
    return dict(settings=dict(vehicles=N,zones=NAMES,ticks=H,runs=B,first_seed=SEED,
                blackout=[9,24],drop_probability=.20),results=results,
                replay=dict(seed=SEED,jobs=[list(j) for j in jobs[0]],arms=sample))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    result=experiment(args.device)
    file=ROOT/"batch.json"
    if args.check:
        prev=json.loads(file.read_text())
        assert result=={k:prev[k] for k in result}
        print("Exact replication of batch counts, sample tensors and starts:",args.device)
    else:
        result["backend"]=dict(device=args.device,torch=torch.__version__,
            gpu=torch.cuda.get_device_name() if args.device=="cuda" else None)
        print(result["backend"])
        file.write_text(json.dumps(result,separators=(",",":"))+"\n")
    for m,arms in result["results"].items():
        for a,cols in arms.items():
            print(m,a,{k:round(sum(v)/len(v),3) for k,v in cols.items()})


if __name__=="__main__":
    main()
