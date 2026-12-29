"""Follow-ups after inspection of the main results. Reuses the same seeds."""
import json
import numpy as np
import torch
from run import HERE, SEEDS, index, FIRST
import swarm as sim

def run(device="cuda"):
    bank=sim.matrices(device)
    peak=bank[0].abs().amax((-1,-2))
    tests={"double":dict(forcing=2.), "peak":dict(substitute=peak/peak[0]>sim.SPECTRAL_LIMIT),
           "fro110":dict(substitute=bank[4]>1.10)}
    main=np.load(HERE/"episodes.npz")
    rows={}
    for key,params in tests.items():
        vals=[]
        for lag in sim.LAGS:
            m,_=sim.simulate(SEEDS,lag,device,bank,**params)
            vals.append(m["violated"].cpu().numpy())
        rows[key]=np.stack(vals)
        print(key,"failure totals",rows[key].sum((0,1,2,4)))
        print(key,"lag 2 local split S",rows[key][2,3,0,8].sum())
        print(key,"lag 8 intact split Q,all,backup",rows[key][4,0,0,[2,15,16]].sum(-1))
    np.savez_compressed(HERE/"challenge.npz",**rows)
    out={}
    # Retrieve all failures of Q in the main suite, without selecting by outcome of I.
    for lagidx,f,g,b in np.argwhere(main["violated"][:,:,:,2]):
        lag=sim.LAGS[lagidx]
        seed=int(FIRST+b)
        m,replay=sim.simulate([seed],lag,device,bank,record=True)
        for arm in ("0010","0011","0110","0111","1111","backup"):
            ix=index(sim.FAULTS[f],sim.LAYOUTS[g],arm)
            k=f"{seed}/{lag}/{sim.FAULTS[f]}/{sim.LAYOUTS[g]}/{arm}"
            out[k]=replay[(slice(None),*ix)].cpu().numpy()
            assert abs(out[k][:,0].min()-main["min_m"][lagidx,*ix,b])<1e-7
            print(k,round(out[k][:,0].min(),4),out[k][:,0].argmin())
    np.savez_compressed(HERE/"exceptions.npz",**out)

if __name__=="__main__":
    run()
