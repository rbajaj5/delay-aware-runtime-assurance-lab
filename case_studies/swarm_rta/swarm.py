"""CUDA single-ring dynamics with a shared, delayed command path for all arms."""
import math

import torch

N, T, DT = 24, 112, .1
STEP = 2.
RADIUS = STEP*N/(2*math.pi)
LIMIT, HEADROOM, COAST, LATCH = 1., 1.25, .50, 10
DRAG, UMAX = .4, 6.
ON, OFF = 22, 70
LAYOUTS = ("split", "interleave", "forward", "reverse")
FAULTS = ("intact", "gain", "shift", "local")
ARMS = tuple(f"{i:04b}" for i in range(16)) + ("backup", "frobenius")
LAGS = (0, 1, 2, 4, 8)
SPECTRAL_LIMIT = 1.25


def matrices(device):
    """Cache exact operator diagnostics; no measurement or action labels as input."""
    i = torch.arange(N, device=device)
    eye = torch.eye(N, device=device, dtype=torch.float64)
    grad = eye.roll(-1, 0) - eye
    phase = torch.arange(N,device=device)[:,None]
    half = (i-phase)%N < N//2
    strong = torch.stack([half[:1].expand_as(half), ((i%2)==0).expand_as(half),
                          half, (i+phase)%N<N//2])
    k = torch.where(strong, 3.5, .3).double()
    normal = 1.8 * eye + grad.T @ (k[...,None] * grad)
    # The controller receives the wrong slot's displacement in the shift case.
    local = normal + 20*eye[:1].T @ eye[:1]
    weights = torch.stack((normal, 3.*normal, normal.roll(1,-1), local))
    s = torch.linalg.svdvals(weights)
    ratios = s[...,0]/s[0,...,0]
    assert torch.allclose(s[0],s[2],rtol=1e-8,atol=1e-8)
    fro = torch.linalg.matrix_norm(weights,ord="fro")
    routing = (weights.abs().argmax(-1)!=i).any(-1)
    return weights, s, ratios, strong, fro/fro[0], routing


def tape(seeds, device):
    # Independent CPU generator per schedule for exact replay and CPU parity.
    raw = torch.stack([torch.randn(T+2,N,generator=torch.Generator().manual_seed(s),
                                   dtype=torch.float64) for s in seeds]).to(device)
    x = .05*raw[:,0]
    v = .08*raw[:,1]
    t = torch.arange(T,device=device)
    i = torch.arange(N,device=device)
    center = (t-25)//2
    rel = (i[None,:]-center[:,None]+N//2)%N-N//2
    gust = torch.where(rel==0,1.,torch.where(rel==1,-1.,0.))
    gust = gust * ((t>=25)&(t<57))[:,None]
    amp = 2.5 + 1.0*torch.sigmoid(raw[:,0,0])
    return x, v, .30*raw[:,2:] + amp[:,None,None]*gust


def step(x, v, u):
    v = (1.-DT*DRAG)*v+DT*u
    return x+DT*v, v


def predict(x, v, pipeline):
    # The forecast has no access to future or current exogenous forcing.
    for command in pipeline:
        x,v = step(x,v,command)
    return x,v


def spacing(x):
    # Shortest chord on a circle is between adjacent points in sorted arc order.
    arc = torch.arange(N,device=x.device)*STEP+x
    ordered = (arc%(N*STEP)).sort(-1).values
    gaps = torch.diff(ordered,dim=-1,append=ordered[...,:1]+N*STEP)
    return 2*RADIUS*torch.sin(gaps.amin(-1)/(2*RADIUS))


def risk(x,v,proposal):
    x1,v1 = step(x,v,proposal)
    ahead = x1+COAST*v1
    # Signed gap in slot order; a predicted crossover is also a warning.
    return (STEP+ahead.roll(-1,-1)-ahead).amin(-1)


def simulate(seeds, lag, device, bank, record=False, headroom=HEADROOM,
             forcing=1., substitute=None):
    """Axes: fault, space-time layout, supervisor, schedule, drone."""
    weights, spectra, ratios, strong, fro, routing = bank
    b=len(seeds)
    x,v,disturbance = tape(seeds,device)
    disturbance = disturbance*forcing
    shape=(len(FAULTS),len(LAYOUTS),len(ARMS),b)
    x,v = [a.expand(*shape,N).contiguous() for a in (x,v)]
    pipeline = [torch.zeros_like(x) for _ in range(lag)]
    latch = torch.zeros(shape,device=device,dtype=torch.int32)
    totals = torch.zeros((*shape,6),device=device,dtype=x.dtype)
    worst = spacing(x)
    which = torch.arange(len(ARMS),device=device)[None,None,:,None]
    frames = []
    for t in range(T):
        phase=(t//2)%N
        slab = slice(None) if ON<=t<OFF else slice(0,1)
        W = weights[slab,:,phase].expand(len(FAULTS),-1,-1,-1)
        alarm = ratios[slab,:,phase,None,None] > SPECTRAL_LIMIT
        if substitute is not None:
            alarm = substitute[slab,:,phase,None,None]
        u0 = -torch.matmul(x.flatten(2,3),W.transpose(-1,-2)).reshape_as(x)-1.6*v
        u0 = u0.clamp(-UMAX,UMAX)
        xp,vp = predict(x,v,pipeline)
        now, future = risk(x,v,u0), risk(xp,vp,u0)
        # S C Q I: spectral, current forecast, queue forecast, slot integrity.
        trigger = (((which & 8)>0) & alarm) | (((which & 4)>0) & (now<headroom))
        trigger |= (((which & 2)>0) & (future<headroom)) | (
                    ((which & 1)>0) & routing[slab,:,phase,None,None])
        trigger = torch.where(which==17, fro[slab,:,phase,None,None]>SPECTRAL_LIMIT, trigger)
        trigger |= which==16
        latch = torch.where(trigger,LATCH,latch-1).clamp_min(0)
        override = latch>0
        # Same command limit, FIFO and sensing, but independent slot references.
        backup = (-6*xp-4*vp).clamp(-UMAX,UMAX)
        submitted = torch.where(override[...,None],backup,u0)
        pipeline.append(submitted)
        applied = pipeline.pop(0)
        x,v = step(x,v,applied+disturbance[:,t])
        gap = spacing(x)
        worst = torch.minimum(worst,gap)
        totals += torch.stack([gap<LIMIT, override, x.square().mean(-1),applied.square().mean(-1),
                               (x.abs()>.45).sum(-1), trigger],-1)
        if record:
            fields = torch.stack((gap,now,future,override,trigger),-1)
            frames.append(torch.cat((fields,x,v,submitted,applied),-1)[...,0,:])
    unsafe,backup_ticks,err,cost,outside,triggers = totals.unbind(-1)
    metrics = dict(violated=(worst<LIMIT).long(),unsafe_ticks=unsafe.long(),min_m=worst,
                   override_ticks=backup_ticks.long(),rms_m=(err/T).sqrt(),
                   effort=cost*DT,off_target_drone_ticks=outside.long(),trigger_ticks=triggers.long())
    return metrics, torch.stack(frames) if record else None
