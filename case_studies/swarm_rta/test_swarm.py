"""Cross-check the main study, Hasse relation, and two distinct envelopes."""
import csv
import math
import unittest

import numpy as np
import torch

import swarm
from run import HERE, SEEDS
from sensitivity import BETAS
from privacy import probabilities


def records(filename):
    with (HERE/filename).open() as f:
        return list(csv.DictReader(f))


class TestSwarm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = np.load(HERE/"episodes.npz")["violated"]
        cls.hard = np.load(HERE/"challenge.npz")["double"]

    def test_layout(self):
        W,s,ratios,b,_,routing=swarm.matrices("cpu")
        self.assertTrue((b.sum(-1)==12).all())
        self.assertTrue(torch.equal(b[0,0],b[0,7]))
        self.assertTrue(torch.equal(b[2,0].roll(1),b[2,1]))
        self.assertTrue(torch.equal(b[3,0].roll(-1),b[3,1]))
        torch.testing.assert_close(s[0,2],s[0,3])
        torch.testing.assert_close(s[2],s[0])
        self.assertTrue(routing[2].all() and not routing[[0,1,3]].any())
        torch.testing.assert_close(torch.linalg.slogdet(W)[1],s.log().sum(-1))
        self.assertTrue((torch.linalg.slogdet(W[2])[0]==-1).all())

    def test_covers(self):
        edges=records("edges.csv")
        self.assertEqual(len(edges),5120)
        keys=set()
        for row in edges:
            i,j=[int(row[k],2) for k in ("lower","upper")]
            self.assertEqual(i&j,i)
            self.assertEqual((i^j).bit_count(),1)
            index=(swarm.LAGS.index(int(row["lag"])),swarm.FAULTS.index(row["fault"]),
                   swarm.LAYOUTS.index(row["layout"]))
            keys.add((row["disturbance"],index,i,j))
            pair=(self.base if row["disturbance"]=="base" else self.hard)[index]
            a,b=pair[i],pair[j]
            self.assertEqual(int(row["rescued"]),np.sum(a>b))
            self.assertEqual(int(row["harmed"]),np.sum(b>a))
            self.assertEqual(int(row["net"]),int(b.sum()-a.sum()))
        self.assertEqual(len(keys),len(edges))

    def test_smooth_counts(self):
        for beta in BETAS:
            rows=[r for r in records("count_curve.csv") if float(r["beta"])==beta]
            self.assertEqual(len(rows),257)
            ls=np.array([math.log((k+1)/k) if k else math.log(2) for k in range(257)])
            for k,row in enumerate(rows):
                self.assertAlmostEqual(float(row["local"]),ls[k])
                expected=max(x*math.exp(-beta*abs(i-k)) for i,x in enumerate(ls))
                self.assertAlmostEqual(float(row["smooth"]),expected)
                j=int(float(row["witness_count"]))
                self.assertAlmostEqual(ls[j]*math.exp(-beta*abs(j-k)),expected)

    def test_hasse_envelope(self):
        table=records("nodes.csv")
        self.assertEqual(len(table),10240)
        for i in range(0,len(table),16):
            block=table[i:i+16]
            beta=float(block[0]["beta"])
            p=[int(b["failures"])/256 for b in block]
            ls=[max(abs(p[m]-p[m^(1<<k)]) for k in range(4)) for m in range(16)]
            for m,row in enumerate(block):
                top=max(ls[n]*math.exp(-beta*(n^m).bit_count()) for n in range(16))
                self.assertAlmostEqual(float(row["policy_local"]),ls[m])
                self.assertAlmostEqual(float(row["policy_smooth"]),top)

    def test_replay(self):
        # Independent NumPy trajectory integration from FIFO commands.
        with np.load(HERE/"edge_clips.npz") as clips:
            self.assertEqual(len(clips.files),38)
            for name in clips.files:
                lag,seed,arm=name.split("/")
                lag,seed=int(lag),int(seed)
                c=clips[name]
                old,vel,d=[v.numpy()[0] for v in swarm.tape([seed],"cpu")]
                np.testing.assert_array_equal(c[lag:,77:101],c[:-lag,53:77])
                self.assertFalse(c[:lag,77:101].any())
                for t,row in enumerate(c):
                    vel=.96*vel+.1*(row[77:101]+2*d[t])
                    old=old+.1*vel
                    np.testing.assert_allclose(old,row[5:29],atol=1e-9)
                    theta=(np.arange(24)*2+old)/swarm.RADIUS
                    xy=swarm.RADIUS*np.exp(1j*theta)
                    dist=abs(xy[:,None]-xy[None,:])
                    np.fill_diagonal(dist,np.inf)
                    self.assertAlmostEqual(row[0],dist.min())
                expected=self.hard[swarm.LAGS.index(lag),2,1,int(arm,2),SEEDS.index(seed)]
                self.assertEqual(c[:,0].min()<1,expected)

    def test_selection(self):
        torch.testing.assert_close(probabilities(torch.arange(16.),0.),torch.ones(16)/16.)
        for r in records("selection.csv"):
            self.assertAlmostEqual(sum(float(r["p_"+b]) for b in swarm.ARMS[:16]),1.)

    def test_exterior(self):
        for row in records("exterior.csv"):
            if row["fault"].startswith("shift"):
                self.assertEqual(int(row["phases_flagged"]),
                       24 if row["alarm"]=="orientation" and row["fault"]=="shift1" else 0)

    def test_mixtures(self):
        from frontier import table
        points={f:table(f) for f in (.5,1.,2.)}
        for r in records("frontier.csv"):
            fee=float(r["fee"])
            p=points[fee]
            w=float(r["prob_a"])
            self.assertTrue(0<=w<=1)
            recomposed=w*p[int(r["arm_a"],2)]+(1-w)*p[int(r["arm_b"],2)]
            np.testing.assert_allclose(recomposed,[float(r[k]) for k in
                         ("risk","reward","penalty","score")],atol=1e-10)
            if float(r["risk"])==.2 and fee==1.:
                self.assertEqual(round(float(r["score"]),3),.633 if r["side"]=="upper" else .478)

if __name__=="__main__":
    unittest.main()
