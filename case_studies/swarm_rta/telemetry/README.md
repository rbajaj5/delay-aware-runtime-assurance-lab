# When can a fleet forget individual histories?

**Keep the queue for decisions. Pick the summary for the question.**
Two aggregate counts plus a short ordered queue reproduce the distribution
of admissions in a synthetic recommender. But even *all* pairwise outcome
tables can miss when two swarm checks are both needed. Neither observation
justifies deleting the live record of who owns a resource.

[Swarm replay](../README.md) | [Proof and privacy audit](MATH.md) |
[All 80 stress settings](grid.csv) | [Cross-project comparisons](domains.csv)

## A counterexample from the replay

Take the 256 schedules in the [film's](../README.md#one-hasse-edge)
0.4 s stress case: alternating links, shifted displacement inputs, double
disturbance. C predicts from the current state; Q propagates pending commands;
I checks the intended slot. A violation is a sampled chord below 1 m.

| Matched check set | C | C + I | C + Q | C + Q + I |
|---|---:|---:|---:|---:|
| Failure count | 116 | 113 | 22 | 6 |

These are **four outcomes per schedule**. Six schedules failed under each
of the first three policies but passed under the fourth. This is not the
same set as the six that failed under the fourth.

* A pairwise dashboard can tell us that adding I to C + Q rescued 17
  schedules and newly failed one.
* Can it count schedules where *both* additions to C were needed? No.
  Even if we know all six two-way tables perfectly, the sharp bounds are
  **0 to 8**. [Two concrete tables](witnesses.csv) agree on every pair.
  Only 3 of 80 stress settings had this ambiguity, all under a slot shift
  at lag four. This is a counterexample, not a prevalence estimate.
* A useful telemetry design: retain the intervention ID and matched
  schedule key until the joint outcome is computed. Only a simulator with
  matched replays supplies all four potential outcomes here. Live agent
  traces do not automatically reveal what another policy would have done.

## Unwatching is not cancelling

Two independent recommenders propose a movie or episode for the same
viewer. Marking a title as forgotten makes it eligible again. A pending
request still needs its own reservation. The historical log never changes.

| Synthetic year, means per viewer | Completed | Admitted while pending | Legitimate repeats |
|---|---:|---:|---:|
| Check remembered titles only | 2,905.0 | 45.5 | 2,479.6 |
| Also check pending titles | 2,841.6 | 0 | 2,461.7 |

Here 512 synthetic viewers each received 4,380 offers. Two offers per tick,
six ticks per day, a three-tick delay and a final drain. Each accepted
offer is one viewing event, not necessarily a feature film. No screen-time
or attention budget is enforced. Each remembered title expires independently
with probability 0.01 per **subsequent completion**. That rate is assumed,
not learned. First admissions, in-flight duplicates and repeats after
expiry partition completions. Blocking duplicates changes later expiry
times too, so the throughput difference need not equal the duplicate count.

**What came from the recommendation exercise?** The local ratings matrix had
380 titles. Its 38 most frequently rated titles account for 34.6% of known
ratings (rounded). We use that as a two-tier *offer distribution*, uniform
within each tier. Rating frequency is not watch frequency. Missing ratings
are neither zeros nor evidence of forgetting. There are no observed recall
labels or actual viewing histories here. No notebook, rating or user ID is
required to rerun this experiment.

The reduced simulator used 2,048 independent viewers and got **2,842.0**
completions, a difference of 0.41 with Monte Carlo SE 2.01. Using just the
total blocked count as though titles were uniform worsened next-admission
Brier loss from 0.22569 to 0.23384; under uniform offers the formulas agree.
[All 16 arms](recall.csv) | [Eight independent reductions](reduced.csv) |
[Why the reduction works](MATH.md#two-counts-and-a-queue)

## Does spectral allocation help here?

We borrowed the **held-out singular-direction probe** in
[Wu, Yu, Zhang and Woodland, sections 4 and 5](https://arxiv.org/pdf/2608.25990),
not a claim that transformer training predicts flight behavior. A small
linear model forecasts the violation rate of each of the 16 monitor masks
from the 80 lag, fault and layout combinations. The spectral choices are
updates to its **weight matrix**, not the flight controller.

| Model | Held-out RMSE, nominal | Double forcing |
|---|---:|---:|
| One constant per mask | 0.32345 | 0.40639 |
| Least squares, same features | **0.02849** | **0.26724** |
| Uniform polar update | 0.08289 | 0.28302 |
| Head fixed, remaining directions doubled | 0.12115 | 0.29712 |
| Log-rank ramp to double | 0.08944 | 0.27853 |

The ramp slightly beat the uniform update under doubled forcing but not
nominally. **No general advantage** over least squares. Changing the
predictor does not change a single simulated flight. No noise enters the
live feedback loop. [Probe math](MATH.md#spectral-test) | [All rates](tuning.csv) |
[Active directions](ranks.csv) | [Scores](profiles.csv)

## The same audit, different jobs

Compare resolved versus newly introduced events on the same inputs, and
report the service cost separately. These are **previously recorded**
simulations. The table is a new analysis, not new hardware trials.

| Example | Adverse events before / after | Cost or limitation |
|---|---:|---|
| [Neural Hanzi tray](https://github.com/rbajaj5/neural-hanzi/tree/main/examples/tray_handoff), delayed grasp | 4 / 0 drops, n=4 | Mean hold 1.80 to 4.03 s. With just a late receipt, no drops either way and 1.63 s extra wait. |
| [Garden](https://github.com/rbajaj5/humanoid-gardening-queues), shared snapshot | 2 / 0 excess doses, n=2 | Under observation outage, neither overwatered, but both guarded runs held 34.28 s and fell 120 ml short. |
| [Reaching](https://github.com/rbajaj5/humanoid-laundry-queues/blob/main/STANDING_REACHING.md), 600 ms skew | 8 / 0 above 2 degrees peak tilt, n=8 | Exploratory threshold, not falls. First reach 3.66 to 4.09 s. |
| [Basketball v1](../../../artifacts/20260812/basketball_affine_conditioning_gpu/basketball_simulation_report.md) | 2,992 / 0 hidden collapses, n=4,096 | Mean hold 24.11 to 39.25 frames. Geometry check, not a queue policy. |
| [Independent pickups](../../fleet_interactions/README.md), outage | 128 / 0 schedules with overlaps, n=128 | Mean total waiting 206 to 1,172 request-ticks. No inter-client messaging. |

The [washer-loading task](https://github.com/rbajaj5/humanoid-laundry-queues)
is **not** the reaching test. Two recorded runs with the same supervisor
both finished five skills in 23.56 s. Different receipt conditions are not
a policy comparison. No pooled score across tasks. See [17 rows](domains.csv)
and [input hashes](sources.csv).

## Reproduce

Run here with Python 3.12, NumPy 2.4.2, SciPy 1.17.1 and PyTorch
2.12.0.dev20260408+cu128 (tested). The spectral sweep ran on an RTX 5070 Ti
Laptop GPU. Table inference and viewing simulations used CPU. These are
public synthetic utility tests, **not private releases**.

~~~sh
python tables.py
python recall.py
python probe.py --device cuda --check
python probe.py --device cpu --check
python -m unittest -v test_telemetry
~~~

Remove --check to rewrite the probe tables. The first two commands rewrite
their own CSVs. Optional: pass --ratings PATH to recall.py to check the
rounded concentration locally (CSV columns mid and rtg). No file transfer.
Cross-project extraction is optional: run
`python domains.py PARENT PATH_TO_basketball_episode_results.csv` with
these sibling checkouts: [neural-hanzi](https://github.com/rbajaj5/neural-hanzi/tree/afa59772cd851772002bedffd99f5c9b4a0d2948),
[humanoid-gardening-queues](https://github.com/rbajaj5/humanoid-gardening-queues/tree/05d23ecd274b032fe6deb51989e5e6f05781d50a)
and [humanoid-laundry-queues](https://github.com/rbajaj5/humanoid-laundry-queues/tree/05d08a87ecf93d1759178b0ff6678a571130ee4c).
The v1 basketball CSV is a local product of [this CUDA script](../../../analysis/run_basketball_affine_conditioning_gpu.py),
not bundled. Match by episode and commanded parameters there; by profile,
seed and input hashes for robots; by saved schedule index for pickups.
