"""Post-hoc delayed backup stream: bay-only clear vs matching the owner."""
import json
import torch
from dispatch import plan
from model import HERE, TEST, jobs, train, waves


def run(data, scores, lag, match):
    z, arrival, duration = data.unbind(-1)
    ids = torch.arange(48,device=data.device)
    inc = z[:,:,None] == torch.arange(4,device=data.device)
    wave = waves(data)
    starts = torch.full_like(z,-1)
    held = torch.zeros_like(z, dtype=torch.bool)
    last = torch.zeros_like(z)
    conflicts, stale, polls = [torch.zeros_like(z[:,0]) for _ in range(3)]
    pending = []
    for t in range(48):
        busy = (starts >= 0) & (starts+duration>t)
        seen = torch.full_like(held, not 9<=t<24)
        age = t-starts
        held = torch.where(seen,busy,held)
        last = torch.where(seen & busy,age,last)
        if t>=lag:
            asked, clear = pending[t-lag]
            # One job per car, so the ID uniquely identifies a grant.
            wrong = (inc & clear[:,:,None]).any(1).gather(1,z) & held & ~asked & ~seen
            stale += wrong.sum(1)
            held = held & ~clear
            if not match:
                held = held & ~wrong
            last = torch.where(asked & held,torch.maximum(last,age-lag),last)
        ready = (starts < 0) & (arrival<=t)
        q = (inc & ready[:,:,None]).sum(1).gather(1,z)
        _, check = plan("check_transfer",t,held,seen,age,last,wave,z,q,scores,None)
        polls += check.sum(1)
        # Accurate at sampling, before any new grant. Both variants permit
        # repeated outstanding polls. Normal reports outrank delayed replies.
        pending.append((check, check & ~busy))
        open_zone = ~(inc & held[:,:,None]).any(1)
        ranks = torch.where(ready & open_zone.gather(1,z),arrival*48+ids,49*48)
        zone_best = torch.where(inc,ranks[:,:,None],49*48).amin(1)
        new = (ranks < 49*48) & (ranks == zone_best.gather(1,z))
        starts = torch.where(new,t,starts)
        held = held | new
        conflicts += ((inc & (busy|new)[:,:,None]).sum(1)>1).sum(1)
    return dict(completed=((starts>=0)&(starts+duration<=48)).sum(1).tolist(),
                conflicts=conflicts.tolist(), stale_clear=stale.tolist(), checks=polls.tolist())


if __name__=="__main__":
    scores, _, _ = train("cuda")
    data = torch.tensor(jobs(TEST)[0],device="cuda")
    doc = dict(seeds=list(TEST),device="cuda",lag=2,results={})
    for match in (False,True):
        row = run(data,scores,2,match)
        doc["results"]["identity" if match else "bay_only"]=row
        print(match,{k:sum(v)/len(v) for k,v in row.items()},sum(v>0 for v in row["conflicts"]))
        assert max(row["checks"])<=15
        if match:
            assert not any(row["conflicts"])
    (HERE/"latency.json").write_text(json.dumps(doc,separators=(",",":"))+"\n")
