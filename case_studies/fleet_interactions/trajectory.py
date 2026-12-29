"""Two matched ATIF v2 sessions. No messages between the 48 clients."""
import json
from pathlib import Path
import sys
from datetime import datetime

ROOT=Path(__file__).resolve().parent
NS="io.github.rbajaj5.curb"


def export(data,arm):
    sys.path.insert(0,str(ROOT.parent/"coding_agent_claims/observability"))
    from export_replay import pair, stamp
    replay=data["replay"]
    sample=replay["arms"][arm]
    sid=f"curb-{arm}-{replay['seed']}"
    rows=[]
    def emit(i,t,**details):
        rec=dict(type="event",session_id=sid,event=dict(event_id=f"{sid}-{len(rows)+1}",
                 timestamp=stamp(t),**details))
        if i is not None:
            rec["trajectory_id"]=f"{sid}-v{i+1:02}"
        rows.append(rec)
    emit(None,0,session=dict(title=sid,extensions={NS:dict(data["settings"],policy=arm,
        seed=replay["seed"],synthetic=True)}))
    actions=[]
    for i,(z,a,d) in enumerate(replay["jobs"]):
        uid=f"{sid}-request-{i+1}"
        emit(i,0,trajectory=dict(agent=dict(name=f"Personal agent {i+1}")))
        actions.append((a,0,i,uid,z,d))
        s=sample["start"][i]
        if s>=0:
            actions.append((s,1,i,uid,z,d))
    for t,stage,i,uid,z,d in sorted(actions):
        if not stage:
            action=dict(action_id=uid,name="request_pickup",type="tool",
                 arguments=dict(zone=z,client=i),start_time=stamp(t))
            emit(i,t,step=dict(source="agent",actions=[action],
                        content=[dict(action_id=uid)],stop_reason="tools"))
        else:
            emit(i,t,action=dict(action_id=uid,errored=False,end_time=stamp(t),
                                 output=[dict(text="granted")]))
            emit(i,t,trajectory=dict(status="completed"))
    # Omniscient simulator labels are separate from controller-visible reports.
    for t,mask in enumerate(sample["observed"]):
        active=[i for i,frame in enumerate(sample["occupancy"]) if any(col[t] for col in frame)]
        pre=[i for i in active if sample["start"][i]<t]
        reports=[int(i in pre) if known else None for i,known in enumerate(mask)]
        finished=[i for i,s in enumerate(sample["start"]) if s>=0 and s+replay["jobs"][i][2]==t+1]
        rows.append(dict(type="extension",session_id=sid,extension=dict(namespace=NS,
            data=dict(tick=t,observed_before=reports,truth_after=active,completed_at_end=finished))))
    return pair(rows)


def read(path):
    rows=list(map(json.loads,path.read_bytes().splitlines()))
    sess,=[r for r in rows if r["type"]=="session"]
    cfg=sess["session"]["extensions"][NS]
    n,z,h=cfg["vehicles"],len(cfg["zones"]),cfg["ticks"]
    def sec(t):
        return datetime.fromisoformat(t.replace("Z","+00:00")).second
    jobs={}
    frames=[]
    for r in rows:
        if r["type"]=="step":
            a,=r["step"]["actions"]
            i=a["arguments"]["client"]
            assert i not in jobs and a["name"]=="request_pickup"
            jobs[i]=(a["arguments"]["zone"],sec(a["start_time"]),
                     sec(a["end_time"]) if a.get("output") else -1)
        if r["type"]=="extension" and r["extension"]["namespace"]==NS:
            frames.append(r["extension"]["data"])
    assert len(jobs)==n and sorted(f["tick"] for f in frames)==list(range(h))
    complete=set()
    conflict=triples=peak=0
    for t,f in enumerate(sorted(frames,key=lambda f:f["tick"])):
        active=set(f["truth_after"])
        present={i for i,(k,a,s) in jobs.items() if s>=0 and s<=t and i not in complete}
        assert active==present
        request={i for i,(k,a,s) in jobs.items() if a<=t and i not in complete}
        f["X"]=[[int(i in request and jobs[i][0]==k) for k in range(z)] for i in range(n)]
        f["groups"]=[[i for i in sorted(request) if jobs[i][0]==k] for k in range(z)]
        f["busy"]=[[i for i in sorted(active) if jobs[i][0]==k] for k in range(z)]
        conflict+=sum(len(ids)>1 for ids in f["busy"])
        for group in f["groups"]:
            size=len(group)
            peak=max(peak,size)
            triples+=size*(size-1)*(size-2)//6
        finished=set(f["completed_at_end"])
        assert finished<=active
        complete.update(finished)
    return frames,dict(completed=len(complete),peak_group=peak,triple_ticks=triples,
                       conflict_ticks=conflict),jobs


if __name__=="__main__":
    data=json.loads((ROOT/"batch.json").read_text())
    out=ROOT/"traces"
    out.mkdir(exist_ok=True)
    for arm in ("zero","queue"):
        for kind,body in zip(["atif-e","atif"],export(data,arm)):
            file=out/f"{arm}.{kind}.jsonl"
            file.write_bytes(body)
        frames,counts,jobs=read(file)
        print(arm,counts)
        assert all(data["results"]["outage"][arm][k][0]==v for k,v in counts.items())
        assert all(f["X"][i][z]==data["replay"]["arms"][arm]["group"][i][z][t]
                   for t,f in enumerate(frames) for i in jobs for z in range(4))
