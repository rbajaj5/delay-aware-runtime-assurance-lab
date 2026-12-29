"""Checks on the published matched experiments, optimization and event trace."""
import itertools
import json
from statistics import mean
import unittest

import torch
from dispatch import portfolio, POLICIES
from model import HERE, TEST, TRAIN, jobs, source_data, waves

STUDY=json.loads((HERE/"results.json").read_text())
MAIN=STUDY["data"]["new"]["conditions"]["outage"]


class Checks(unittest.TestCase):
    def test_sources_and_split(self):
        meta=json.loads((HERE/"factors.json").read_text())
        rows, sha=source_data()
        self.assertEqual(meta["source_rows"], rows)
        self.assertEqual(meta["sha256_lf"],sha)
        self.assertFalse(set(TRAIN)&set(TEST))
        self.assertEqual(STUDY["data"]["new"]["seeds"],list(TEST))
        self.assertEqual(len({(r[0],r[1]) for r in rows}),128)
        self.assertEqual(meta["target_observed"],sum(b for w in meta["observed"] for l in w for b in l))
        self.assertNotEqual(meta["factors"]["target"],meta["factors"]["transfer"])

    def test_kkt(self):
        rng=torch.Generator().manual_seed(91)
        valid=torch.tensor(list(itertools.product([False,True],repeat=4))).repeat(64,1)
        u=torch.rand(valid.shape, generator=rng, dtype=torch.float64)
        u[:16]=0
        u[16:32]=1
        x,lam=portfolio(u,valid)
        self.assertTrue((x>=0).all() and (x[~valid]==0).all())
        torch.testing.assert_close(x.sum(1),valid.any(1).double(),atol=1e-12,rtol=0)
        grad=x*(.05+u*(1-u))-u+lam
        self.assertTrue((grad[valid]>=-1e-12).all())
        self.assertLess((x*grad).abs().max().item(),1e-12)

    def test_causal_order(self):
        rows=jobs([41001])[0][0]
        data=torch.tensor([rows])
        rank=waves(data)[0].tolist()
        for i,(z,a,_) in enumerate(rows):
            self.assertEqual(rank[i],min(3,sum(zz==z and (aa,j)<(a,i)
                                                  for j,(zz,aa,_) in enumerate(rows))))
        data[:,:,2]+=100
        self.assertEqual(rank,waves(data)[0].tolist())

    def test_blocks(self):
        for n in range(49):
            self.assertEqual(n*(n-1)//2,len(list(itertools.combinations(range(n),2))))

    def test_retained_trace(self):
        block=STUDY["data"]["replication"]
        ex=block["example"]
        for name, replay in ex["replay"].items():
            starts={}
            held=set()
            conflict=0
            for t, event in enumerate(replay["events"]):
                self.assertLessEqual(len(event["probe"]),1)
                active={i for i,s in starts.items() if s+ex["jobs"][i][2]>t}
                if not 9<=t<24:
                    held=active.copy()
                self.assertTrue(set(event["probe"])<=held)
                self.assertEqual(set(event["clear"]),set(event["probe"])-active)
                held-=set(event["clear"])|set(event["predict_release"])
                for i in event["grant"]:
                    z,a,_=ex["jobs"][i]
                    self.assertFalse(any(ex["jobs"][h][0]==z for h in held))
                    self.assertEqual((a,i),min((v,j) for j,(zone,v,_) in enumerate(ex["jobs"])
                                                 if zone==z and v<=t and j not in starts))
                    starts[i]=t
                    held.add(i)
                    active.add(i)
                conflict+=sum(sum(ex["jobs"][i][0]==z for i in active)>1 for z in range(4))
                self.assertEqual(held,set(event["held"]))
            self.assertEqual([starts.get(i,-1) for i in range(48)],replay["start"])
            metrics=block["conditions"]["outage"]["metrics"][name]
            self.assertEqual(metrics["conflicts"][0],conflict)
            self.assertEqual(metrics["completed"][0],sum(t+ex["jobs"][i][2]<=48 for i,t in starts.items()))

    def test_metrics(self):
        for record in STUDY["data"].values():
            for mode,condition in record["conditions"].items():
                for k in POLICIES:
                    obs=condition["metrics"][k]
                    for field, values in obs.items():
                        self.assertEqual(len(values),len(record["seeds"]))
                        self.assertAlmostEqual(condition["means"][k][field],mean(values))
                    if mode=="outage":
                        self.assertLessEqual(max(obs["checks"]),15)
                    if k not in ("zero","release_source","release_target","release_transfer"):
                        self.assertEqual(sum(obs["conflicts"]),0)
        for name in ("release_target","release_transfer"):
            self.assertEqual(MAIN["metrics"][name],MAIN["metrics"]["bound"])
        self.assertEqual(sum(MAIN["metrics"]["check_transfer"]["checks"]),15*512)

    def test_followups(self):
        stress=json.loads((HERE/"stress.json").read_text())["results"]
        delay=json.loads((HERE/"latency.json").read_text())["results"]
        for name,row in stress.items():
            self.assertEqual(row["episodes_with_overlap"],sum(v>0 for v in row["metrics"]["conflicts"]))
            self.assertEqual(row["finished"],mean(row["metrics"]["completed"]))
        self.assertTrue(all(delay["bay_only"]["conflicts"]))
        self.assertFalse(any(delay["identity"]["conflicts"]))
        for row in delay.values():
            self.assertEqual(set(row["checks"]),{15})


if __name__=="__main__":
    unittest.main()
