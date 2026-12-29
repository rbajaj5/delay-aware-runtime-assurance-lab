"""Replay all discordant histories for the highlighted edge, including harms."""
import numpy as np
import torch
from run import HERE, FIRST, index
import swarm as sim

def extract():
    fail=np.load(HERE/"challenge.npz")["double"]
    bank=sim.matrices("cuda")
    clips={}
    for lag in (4,8):
        ix=sim.LAGS.index(lag)
        status=fail[ix,2,1]
        seeds=np.flatnonzero(status[6]!=status[7]).tolist()
        for b in seeds:
            _,f=sim.simulate([FIRST+b],lag,"cuda",bank,record=True,forcing=2.)
            for arm in ("0110","0111"):
                trajectory=f[(slice(None),*index("shift","interleave",arm))].cpu().numpy()
                assert (trajectory[:,0].min()<sim.LIMIT)==status[int(arm,2),b]
                clips[f"{lag}/{FIRST+b}/{arm}"]=trajectory
            print(lag,FIRST+b,[(round(v[:,0].min(),4),np.where(v[:,0]<sim.LIMIT)[0][:1])
                              for v in list(clips.values())[-2:]])
    np.savez_compressed(HERE/"edge_clips.npz",**clips)

if __name__=="__main__":
    extract()
