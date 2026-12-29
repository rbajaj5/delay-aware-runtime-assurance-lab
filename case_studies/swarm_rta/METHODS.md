# Model and evidence

## Dynamics

[swarm.py](swarm.py) evolves 24 point masses on a fixed circle of
circumference 48 m. A slot is 2 m of arc from its neighbors. The
unwrapped tangential error x and speed v follow semi-implicit Euler:

```text
v_next = 0.96 v + 0.1 (applied_acceleration + disturbance)
x_next = x + 0.1 v_next
primary = clip(-W x - 1.6 v, -6, 6)
W = 1.8 I + D^T diag(k) D
```

D takes forward differences on the cycle. Twelve links have gain 3.5,
the rest 0.3. A contiguous half-block is stationary, advances one slot
every two ticks, or retreats at that speed; the fourth layout alternates
strong/weak. This is a discrete damped wave system with a slot-restoring
force. No contact, battery, altitude or rotor simulation. W is designed,
not learned. Nominal inputs use exact state. Faults at ticks 22 through
69: no fault, triple W, rotate its columns by one, or add 20 to the first
diagonal entry. These are synthetic stressors. No labels tell the monitor
which fault is active.

Each seed generates 114 × 24 standard normals via a seeded CPU generator.
Row 0 scaled by 0.05 gives x, row 1 scaled by 0.08 gives v. Remaining
rows scaled by 0.30 supply acceleration noise. On ticks 25–56 two adjacent
slots receive opposite accelerations with magnitude 2.5 plus the sigmoid
of the first row's first draw. The pair advances one slot per two ticks.
The stress variant doubles the entire external acceleration including noise.
All arms share identical tapes. Simulation, matrix operations, monitoring
and trajectory scoring run in CUDA float64 (constants as in the code).

All arms use the same FIFO, initially filled with zeros, and submit once
per 0.1 s tick. S triggers if the largest singular value divided by its
nominal value for that layout and phase exceeds 1.25. Matrix diagnostics
are precomputed for this finite family, not timed as online SVD. I checks
whether the largest absolute coefficient of each row remains in the
expected column. It assumes nominal diagonal dominance and is **not**
a general authentication scheme.

C takes one nominal step with the proposed command and extrapolates at
constant speed for another 0.5 s. Q first integrates the entire known
queue with no future disturbances. Both trigger below 1.25 m of forecast
signed arc gap in slot order. Any enabled alarm starts or refreshes a
10-tick fallback latch. Backup is clip(-6 xp - 4 vp, -6, 6), where xp and
vp are the forecast at service time, for **all** arms including C. Thus
C vs Q isolates the trigger, not the fallback law. The backup cannot
withdraw a pending command. Scoring checks actual minimum chord distance
using circular sort after each step. Continuous-time breaches between
samples are not counted. Effort integrates mean squared applied acceleration.
The slot penalty in the frontier counts unwrapped error, not energy.

## Data map

* The first 32 exploratory seeds (60101–60132) informed coupling and lag
  choices. They are excluded. A pilot layout bug made the fixed block move;
  this was fixed before the main sweep. Results are exploratory, not preregistered.
* [episodes.npz](episodes.npz): axes lag, fault, layout, arm, seed in the
  order of [settings.json](settings.json). Each cell has 256 matched seeds
  71001–71256. The 16 masks are followed by always-backup and a Frobenius
  control. [operators.npz](operators.npz) stores phase-indexed diagnostics.
* [challenge.npz](challenge.npz): same axes, failure flags for doubled
  forcing plus two separate normal-forcing replacements of S (max absolute
  entry at ratio 1.25, Frobenius at 1.10). [exterior.py](exterior.py)
  separately tests orientation, geometric mean stretch and top two-area
  stretch at lag two. Ratios use the intact matrix for that phase and layout.
* [replay.npz](replay.npz): selected seed 71001 histories. [exceptions.npz](exceptions.npz)
  contains follow-ups on the two base Q failures. [edge_clips.npz](edge_clips.npz)
  retains the film's discordant stress cases. Each row holds post-step gap,
  pre-step C forecast, Q forecast, backup submission, trigger, then four
  24-element blocks: post-step x, post-step v, submitted and applied command.
* [covers.csv](covers.csv) includes main-sweep fallback costs. [edges.csv](edges.csv)
  covers both forcing levels. [sensitivity.py](sensitivity.py) enumerates
  policy Hamming distances and count distances, including both endpoints.
  A witness is one maximizer, not necessarily unique. The 16 bit strings
  in the plots are labels, not binary encodings of independent outcomes.
* [Tests](test_swarm.py) independently integrate the discordant traces
  and calculate all pairwise distances. CPU replication of main metrics
  is exact for integer fields, within 1e-6 relative/absolute tolerances for
  real arrays. GPU follow-ups are distinct from this replication.

## Optional policy selection experiment

[privacy.py](privacy.py) · [Selection probabilities](selection.csv) ·
[Held-out trials](selection_test.npz). This separate analysis does not change
the film's fixed-policy comparisons or claim to protect flight paths.

One record is a whole seed's matched history over all conditions and choices,
not one drone. For each of 16 policies, average over faults and layouts,
then mix lags either uniformly or with masses (0.05, 0.05, 0.10, 0.20, 0.60).
Cost per record is 0.9 times the violation indicator plus 0.1 times the
backup fraction, averaged under that mixture. It is in [0,1], so replacement
changes the **sum** for a fixed policy by at most one. The ideal exponential
mechanism weights each policy by exp(-epsilon × summed cost / 2). The
fixed-candidate, single-draw bound is for this mathematical selector only.
See [Dwork and Roth, section 3.4](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf)
and [Kasiviswanathan et al.](https://arxiv.org/abs/0803.0924).

We publish synthetic input data and exact selection probabilities, not a
single private draw. **This repository provides no differential privacy
guarantee for its data.** No live controller receives noise. This is a
simulated offline selection problem, not transfer of a trained neural model.

Evaluate on fresh seeds 81001–81256 under the long-delay mixture. Test arrays
omit the two non-lattice baselines. The reported percentage is expected
violation frequency across the 16 policy probabilities and held-out histories.
At epsilon 0.1, training uniformly vs using long-delay weights gave 0.795%
vs 0.018% under base forcing, but 50.30% vs 50.04% when forcing doubled.
The expectation uses exact finite summation. The lag change can equivalently
be written as a Q/P reweighting under the uniform distribution P; it requires
support for every lag given positive weight under Q. It is not a price,
a martingale claim or a deployment estimate.
