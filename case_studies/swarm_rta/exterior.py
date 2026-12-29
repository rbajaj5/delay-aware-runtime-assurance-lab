"""Follow-up on orientation and volume; not a random-matrix asymptotic claim."""
import csv
import torch
from run import HERE, SEEDS
from swarm import N, LAYOUTS, LAGS, FAULTS, matrices, simulate


def diagnostics(W):
    s=torch.linalg.svdvals(W)
    sign,logdet=torch.linalg.slogdet(W)
    assert torch.allclose(s.log().sum(-1),logdet,atol=1e-9,rtol=1e-9)
    area=s[...,0]*s[...,1]
    return sign,logdet,area


def run():
    device="cuda"
    bank=matrices(device)
    W=bank[0]
    extended=torch.cat([W,W[:1].roll(2,-1)])
    sign,vol,area=diagnostics(extended)
    assert (sign[2]==-1).all() and (sign[4]==1).all()
    assert all(torch.allclose(stat[0],stat[j]) for stat in (vol,area) for j in [2,4])
    rows=[]
    # For each follow-up use the S-only arm, replacing S by this alarm.
    for shift in [1,2]:
        w=W.clone()
        w[2]=W[0].roll(shift,-1)
        routing=(w.abs().argmax(-1)!=torch.arange(N,device=device)).any(-1)
        custom=(w,*bank[1:5],routing)
        s,l,a=diagnostics(w)
        alarms={"orientation":s!=s[:1],
                "volume":((l-l[:1])/N).abs()>torch.log(torch.tensor(1.25,device=device)),
                "area":a/a[:1]>1.25**2}
        # Same schedule, all arms, lag two. Other faults repeat between shifts.
        for name,mask in alarms.items():
            m,_=simulate(SEEDS,2,device,custom,substitute=mask)
            for f,fault in enumerate(FAULTS):
                if shift==2 and f!=2:
                    continue
                for g,layout in enumerate(LAYOUTS):
                    rows.append(dict(fault="shift"+str(shift) if f==2 else fault,
                        layout=layout,alarm=name,phases_flagged=int(mask[f,g].sum()),
                        sign=int(s[f,g,0]),log_abs_det=float(l[f,g,0]),
                        max_area=float(a[f,g,0]),unprotected=int(m["violated"][f,g,0].sum()),
                        with_alarm=int(m["violated"][f,g,8].sum()),
                        slot_check=int(m["violated"][f,g,1].sum())))
    with (HERE/"exterior.csv").open("w",newline="") as fp:
        out=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    for row in rows:
        if row["layout"]=="forward" and "shift" in row["fault"]:
            print(row)

if __name__=="__main__":
    run()
