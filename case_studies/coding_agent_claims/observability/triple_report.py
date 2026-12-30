"""Recompute counts without accessing Git or executing upstream code."""
import csv
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "triple-results"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def records():
    summary, suites = [], {}
    for cohort in load("triples")+load("expanded"):
        name=cohort["Source"]["Project"].split("/")[-1]
        groups=cohort["Groups"] or []
        trials=load(name) if groups else []
        assert len(groups)==len(trials)==cohort["Eligible"]
        pairs=set()
        clean=conflict=unequal=0
        for t, r in zip(groups,trials):
            assert t["Tips"]==r["Tips"] and len(set(t["Tips"]))==3
            for i,j in ((0,1),(0,2),(1,2)):
                pairs.add((t["Tips"][i],t["Tips"][j]))
            assert len(r["Pairs"])==3
            ok=all(p.get("Tree") for p in r["Pairs"])
            assert ok==bool(r.get("Joint"))
            if not ok:
                continue
            clean+=1
            assert len(r["Joint"])==3
            trees=[v.get("Tree") for v in r["Joint"]]
            if not all(trees):
                conflict+=1
            elif len(set(trees))>1:
                unequal+=1
        summary.append(dict(project=cohort["Source"]["Project"],tips=cohort["Pool"],
                            triples=len(groups),unique_pairs=len(pairs),pair_clean=clean,
                            third_conflict=conflict,order_disagreement=unequal))
        if name not in ("pflag","uuid","mux"):
            continue
        for mode in (["tests"] if name=="pflag" else ["tests","compat"]):
            runs=load(name+"-"+mode)
            chosen=[r for r in trials if r.get("Joint")][:4]
            assert len(runs)==len(chosen)==4
            for t, r in zip(chosen,runs):
                assert r["Tips"]==t["Tips"] and r["Pairs"]==[p["Tree"] for p in t["Pairs"]]
                assert r["Joint"]==t["Joint"][0]["Tree"] and len(r["Nodes"])==7
            suites[name, mode]=runs
    return summary,suites


def count(suites,legacy):
    counts=Counter()
    for (name,mode),runs in suites.items():
        if mode!=("tests" if name=="pflag" or not legacy else "compat"):
            continue
        for r in runs:
            states=[n["Status"] for n in r["Nodes"]]
            if "unavailable" in states:
                counts["incomplete"]+=1
            elif not all(s=="pass" for s in states[:6]):
                counts["earlier_failure"]+=1
            elif states[6]!="pass":
                counts["triple_only"]+=1
            else:
                counts["all_green"]+=1
    return counts


def control():
    data=load("control")
    tab=data["States"]
    assert set(tab)=={"base","A","B","C","AB","AC","BC","ABC"}
    for k,v in tab.items():
        assert v["Package"]["Status"]==("failed" if k=="ABC" else "pass")
    assert {x["Order"] for x in data["Queue"]}=={"".join(p) for p in permutations("ABC")}
    for x in data["Queue"]:
        assert x["Pending"]==x["Order"][-1]
        assert x["Guarded"]==tab["".join(sorted(x["Order"][:2]))]["Tree"]
        assert x["PairOnly"]==tab["ABC"]["Tree"]!=x["Guarded"]
    return data


if __name__=="__main__":
    summary, suites=records()
    with (ROOT/"summary.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(summary[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    print("default",count(suites,False),"compatibility",count(suites,True))
    print(control()["States"]["ABC"]["Package"])
