"""Reproducible matched sweep; run from this folder with CUDA PyTorch."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
import swarm as sim

HERE = Path(__file__).resolve().parent
FIRST, B = 71001, 256
SEEDS = range(FIRST, FIRST+B)
FILM = [(2, "intact", name, "0000") for name in sim.LAYOUTS] + [
    (2,"local","split",key) for key in ("0000","1000","frobenius","0010","1010")
] + [(2,"shift","forward",key) for key in ("1000","0001","0010","1010")
] + [(4,"intact","split",key) for key in ("0100","0010","1111","backup")
] + [(8,"intact","split",key) for key in ("0010","1111","backup")]


def identifiers():
    return itertools.product(sim.LAGS,sim.FAULTS,sim.LAYOUTS,sim.ARMS)


def index(fault,layout,arm):
    return sim.FAULTS.index(fault),sim.LAYOUTS.index(layout),sim.ARMS.index(arm)


def summaries(arrays):
    summary, edges = [], []
    for l,f,g,a in identifiers():
        key = [sim.LAGS.index(l),*index(f,g,a)]
        sample = {k:v[tuple(key)] for k,v in arrays.items()}
        vals = dict(lag=l, fault=f, layout=g, arm=a,
                    failures=int(sample["violated"].sum()), n=B)
        for k,v in sample.items():
            if k!="violated":
                vals[k]=round(float(v.mean()),6)
        summary.append(vals)
        if a in ("backup","frobenius"):
            continue
        for j,method in enumerate("SCQI"):
            if a[j]=="1":
                continue
            other = a[:j]+"1"+a[j+1:]
            m = (*key[:3],sim.ARMS.index(other))
            delta = arrays["violated"][m]-sample["violated"]
            work = arrays["override_ticks"][m]-sample["override_ticks"]
            edges.append(dict(lag=l,fault=f,layout=g,lower=a,upper=other,added=method,
                              rescued=int((delta<0).sum()),harmed=int((delta>0).sum()),
                              net_failures=int(delta.sum()),mean_extra_backup_ticks=float(work.mean())))
    return summary, edges


def save_csv(name,rows):
    with (HERE/name).open("w",newline="") as fp:
        out=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def execute(device,check):
    torch.set_num_threads(4)
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()
    bank=sim.matrices(device)
    metrics, demo = {}, {}
    for lag in sim.LAGS:
        batch, replay=sim.simulate(SEEDS,lag,device,bank,record=True)
        for k,v in batch.items():
            metrics.setdefault(k,[]).append(v.cpu().numpy())
        for l,f,g,a in FILM:
            if lag==l:
                key=f"{l}/{f}/{g}/{a}"
                demo[key]=replay[(slice(None),*index(f,g,a))].cpu().numpy()
        print(lag,"ticks",len(SEEDS),"schedules",flush=True)
    elapsed=time.perf_counter()-t0
    values={k:np.stack(v) for k,v in metrics.items()}
    assert all(np.isfinite(v).all() for v in values.values())
    if check:
        for filename, data in (("episodes",values),("replay",demo)):
            with np.load(HERE/(filename+".npz")) as original:
                assert set(data)==set(original.files)
                for k,v in data.items():
                    if v.dtype.kind in "iu":
                        np.testing.assert_array_equal(v,original[k])
                    else:
                        np.testing.assert_allclose(v,original[k],rtol=1e-6,atol=1e-6)
        print("All retained episode arrays and replay frames match:",device)
        return
    rows,edges=summaries(values)
    config=dict(seeds=[FIRST,FIRST+B-1],N=sim.N,T=sim.T,dt=sim.DT,
                lags=sim.LAGS,layouts=sim.LAYOUTS,arms=sim.ARMS,faults=sim.FAULTS,
                fault_window=[sim.ON,sim.OFF],chord_m=sim.LIMIT,forecast_m=sim.HEADROOM,
                coast_s=sim.COAST,latch=sim.LATCH,spectral_ratio=sim.SPECTRAL_LIMIT,
                effort_cap=sim.UMAX,drag=sim.DRAG,step_m=sim.STEP,
                runs=int(values["violated"].size),torch=torch.__version__,device=device,
                gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None,
                seconds=elapsed,replay_seed=FIRST,frames=list(demo))
    print({k:v for k,v in config.items() if k!="frames"})
    np.savez_compressed(HERE/"episodes.npz",**values)
    np.savez_compressed(HERE/"replay.npz",**demo)
    np.savez_compressed(HERE/"operators.npz",**{k:v.cpu().numpy() for k,v in zip(
        ("spectrum","ratio","strong","frobenius","misrouted"),bank[1:])})
    save_csv("summary.csv",rows)
    save_csv("covers.csv",edges)
    (HERE/"settings.json").write_text(json.dumps(config,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=p.parse_args()
    execute(args.device,args.check)
