"""Two envelopes of matched-risk, whole-flight lotteries, not blended control."""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def table(fee):
    with np.load(HERE/"episodes.npz") as v:
        risk=v["violated"].mean((0,1,2,4))[:16]
        reward=1-v["override_ticks"].mean((0,1,2,4))[:16]/112
        penalty=v["off_target_drone_ticks"].mean((0,1,2,4))[:16]/(24*112)
    return np.array([risk,reward,penalty,reward-fee*penalty]).T


def choices(points,risk):
    for i,(r,a,b,u) in enumerate(points):
        if r==risk:
            yield (u,i,i,1.,a,b)
    for i,j in combinations(range(len(points)),2):
        x,y=points[i],points[j]
        if min(x[0],y[0])<risk<max(x[0],y[0]):
            w=(risk-y[0])/(x[0]-y[0])
            _,a,b,u=w*x+(1-w)*y
            yield (u,i,j,w,a,b)


def grid(points):
    # Every empirical vertex and a dense drawing grid. Exact envelope at each x.
    best=-np.inf
    for risk in np.unique(np.r_[points[:,0],.2,np.linspace(0,points[:,0].max(),401)]):
        offers=list(choices(points,risk))
        for side,select in (("upper",max),("lower",min)):
            u,i,j,w,a,b=select(offers)
            yield dict(risk=float(risk),side=side,score=float(u),arm_a=f"{i:04b}",
                       arm_b=f"{j:04b}",prob_a=float(w),reward=float(a),penalty=float(b),
                       efficient=int(side=="upper" and u>best+1e-12))
            best=max(best,u)


def curve(fee):
    p=table(fee)
    rows=list(grid(p))
    return p,rows


if __name__=="__main__":
    rows=[]
    for fee in (.5,1.,2.):
        p,data=curve(fee)
        rows.extend(dict(fee=fee,**r) for r in data)
        print(fee,"peak",max(data,key=lambda r:r["score"]))
        if fee==1.:
            print("policies",p)
            print("at .2",min(choices(p,.2)),max(choices(p,.2)))
    with (HERE/"frontier.csv").open("w",newline="") as fp:
        out=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
