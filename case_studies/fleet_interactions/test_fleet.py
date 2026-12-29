"""Independent scalar reference, using the same exogenous tapes."""
from itertools import combinations
import json
from pathlib import Path
import unittest

from fleet import ARMS, B, H
from fleet import MODES, N, SEED, Z, inputs
from trajectory import read

ROOT=Path(__file__).resolve().parent


def reference(jobs,failures,mode,arm):
    start={}
    held=set()
    conflicts=peak=triples=blind=0
    for t in range(H):
        active={i for i,s in start.items() if s+jobs[i][2]>t}
        def visible(i):
            if mode=="clean":
                return True
            if mode=="drop":
                return not failures[t][i]
            return not 9<=t<24
        held={i for i in held if (not visible(i) and arm=="queue") or (visible(i) and i in active)}
        if arm=="zero":
            held={i for i in active if visible(i)}
        for z in range(Z):
            waiting=sorted((a,i) for i,(k,a,d) in enumerate(jobs) if k==z and a<=t and i not in start)
            busy=[i for i in active if jobs[i][0]==z]
            size=len(waiting)+len(busy)
            peak=max(peak,size)
            triples+=sum(1 for _ in combinations(range(size),3))
            if waiting and not any(jobs[i][0]==z for i in held):
                i=waiting[0][1]
                start[i]=t
                held.add(i)
                blind+=int(bool(busy))
                busy.append(i)
            conflicts+=len(busy)>1
    return dict(conflict_ticks=conflicts,completed=sum(s+jobs[i][2]<=H for i,s in start.items()),
                waiting_ticks=sum(start.get(i,H)-j[1] for i,j in enumerate(jobs)),
                peak_group=peak,triple_ticks=triples,blind_grants=blind)


class FleetChecks(unittest.TestCase):
    def test_all_episodes(self):
        result=json.loads((ROOT/"batch.json").read_text())
        jobs,failures=inputs()
        for mode in MODES:
            for arm in ARMS:
                for b in range(B):
                    expected=reference(jobs[b],failures[b],mode,arm)
                    actual={k:v[b] for k,v in result["results"][mode][arm].items()}
                    self.assertEqual(actual,expected,(mode,arm,SEED+b))

    def test_pairwise_counterexample(self):
        def counts(w):
            return [sum(all(i in s for i in group) for s in w)
                    for group in ("A","B","C","AB","AC","BC","ABC")]
        a=counts(["AB","AC","BC",""])
        b=counts(["ABC","A","B","C"])
        self.assertEqual(a[:-1],b[:-1])
        self.assertEqual((a[-1],b[-1]),(0,1))

    def test_replay(self):
        for arm in ARMS:
            frames,counts,jobs=read(ROOT/"traces"/f"{arm}.atif.jsonl")
            self.assertEqual(len(jobs),N)
            self.assertEqual(len(frames),H)
            self.assertTrue(all(f["observed_before"]==[None]*N for f in frames[9:24]))
            self.assertIn(0,frames[8]["observed_before"])
            self.assertIn(1,frames[8]["observed_before"])
            self.assertEqual(jobs[32][2],9 if arm=="zero" else 24)
