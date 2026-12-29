# Can a drone fleet teach a robotaxi when to take a bay?

[![From landing pads to pickup bays: watch the narrated replay](pads-to-pickups.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/fleet_transfer/pads-to-pickups.mp4)

**[Watch the narrated film · 2:34](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/fleet_transfer/pads-to-pickups.mp4)** · [Captions](pads-to-pickups.srt) · [Per-schedule results](results.json) · [Learned factors](factors.json)

At **0:34** follow vehicle 33, **1:08** compare throughput, **1:30** inspect
triples and allocation, and **1:59** break the assumed service-time bound.

**An extra check helped. Drone pretraining did not establish an advantage.**
Across 512 new matched outages the transferred model with a fresh check
completed 7.82 more pickups than waiting, but 0.002 fewer than the same
architecture trained only on cars. Removing the check and authorizing entry
on a prediction looked harmless until we lengthened some stops.

This is a synthetic, centralized dispatch experiment. It uses a
[simulated flight log](../../experiments/20261027_gpu_fleet_scaleup/README.md)
and the [previous pickup simulator's workload](../fleet_interactions/README.md).
No Waymo data, commercial fleet software, road dynamics, chip failure model
or physical control validation. A conflict is a bay over capacity for a tick,
not a crash. This is a new exploratory study, not part of the registered course tests.

## Who got served?

Each schedule contains 48 requests at four one-place bays. The normal service
time is uniformly distributed over 2, 3, 4, 5 or 6 ticks. Arrivals are uniform
over ticks 0 through 15. Each bay serves in arrival order, breaking ties by
vehicle ID. Normal reports are missing at ticks 9 through 23 inclusive.
“Finished” means completed by time 48. Wait is the **sum** of request-to-grant
times, counted to 48 for requests still waiting. All figures below are means
except the last column, which counts schedules with any overlap out of 512.

| Policy | Extra checks per outage | Finished | Wait ticks | Overlap ticks | Schedules with overlap |
|---|---:|---:|---:|---:|---:|
| Missing means empty | 0 | 47.99 | 199.9 | 45.79 | 512 |
| Hold for routine confirmation | 0 | 32.04 | 1165.7 | 0 | 0 |
| Release at the known six-tick bound | 0 | 38.78 | 912.9 | 0 | 0 |
| Drone model alone releases | 0 | 41.31 | 798.9 | 7.78 | 511 |
| Car-only model releases | 0 | 38.78 | 912.9 | 0 | 0 |
| Adapted drone model releases | 0 | 38.78 | 912.9 | 0 | 0 |
| Rotate checks across bays | 15 | 39.27 | 892.6 | 0 | 0 |
| Check oldest reservation | 15 | 39.81 | 870.8 | 0 | 0 |
| Check using exact dwell distribution | 15 | 39.94 | 864.7 | 0 | 0 |
| Car-only model chooses check | 15 | 39.86 | 868.5 | 0 | 0 |
| Scrambled timing initialization chooses check | 15 | 39.94 | 865.5 | 0 | 0 |
| Adapted drone model chooses check | 15 | 39.85 | 868.3 | 0 | 0 |
| Adapted score × queue length | 15 | 40.13 | 872.5 | 0 | 0 |
| Adapted score × pairs and triples | 15 | 40.08 | 888.6 | 0 | 0 |
| Portfolio draw from adapted scores | 15 | 39.85 | 867.3 | 0 | 0 |

No routine report is missing in the clean control: all 15 policies agree
(41.90 completions). With independent 20% missing reports, hold / transfer
check / car-only check finish 40.38 / 41.75 / 41.76. The first 128 historical
schedules are reported separately as replication, not pooled with the 512.
For example, on historical seed 23001, Market clears at tick 11. An extra
check grants vehicle 33 at 14 instead of 24; that is not the average saving.

### What explains the gain?

One independent, immediate, accurate check per tick is **additional information**.
The model ranks unresolved owners with waiting requests by predicted probability
of vacancy. A positive busy report retains the reservation. An observed
departure permits the next grant. The direct-release variants instead clear an
unseen owner at estimated busy probability at or below 0.10. The adapted and
car-only direct-release arms matched the simple bound on every recorded metric
in the main outage test. This is not a proof of equivalence outside that test.

Paired differences in completions per outage, 4,000 schedule bootstrap resamples:

| Adapted check minus comparator | Mean | Descriptive 95% interval |
|---|---:|---:|
| Hold without check | +7.818 | +7.648 to +7.992 |
| Rotate checks | +0.586 | +0.490 to +0.682 |
| Oldest reservation | +0.043 | -0.016 to +0.100 |
| Car-only training | -0.002 | -0.047 to +0.041 |
| Scrambled pretraining times | -0.088 | -0.146 to -0.027 |
| Known service-time distribution | -0.086 | -0.143 to -0.029 |

Compared with car-only training, transfer won on 43 schedules, lost on 45
and tied on 424. There is no consistent transfer gain here. Intervals condition
on one training set, fit seed and model; they do not reflect retraining variance
or adjust for multiple comparisons. Synthetic dwell is independent of bay and
queue position, so there is little extra structure for a learned rule to exploit.

## Two failure tests

**Longer stops, shown in the film.** [Code](stress.py) · [Results](stress.json).
After the main run, without retraining, we added four ticks to 2,544 of 24,576
scheduled service durations (independent 10% draw). Of these, 2,030 then
exceeded six ticks. In the same outage, the timer caused overlaps on 337/512
schedules and adapted prediction alone on 301/512. Adapted checking finished
36.83 vs 29.41 for waiting, with 0/512 overlaps in both. Checking wins protection
here by construction: an accurate current check cannot clear a busy reservation.

**Delayed replies, a separate follow-up after narration.** [Code](latency.py) ·
[Results](latency.json). Return to ordinary dwell, but let the extra check
take two ticks. Multiple probes can be in flight. A second “clear” sampled
before reassignment can arrive after a different vehicle has entered.
The bay-only variant wrongly clears the new owner. The identity variant accepts
only responses for the live grant (one grant per ID in this model). Current
routine reports outrank stale replies. Both send 15 probes per outage.

| Delayed reply handling | Finished | Overlap ticks | Schedules with overlap |
|---|---:|---:|---:|
| Bay name alone | 39.92 | 12.29 | 512/512 |
| Match the current grant | 37.03 | 0 | 0/512 |

This compares two specific implementations, not all possible bay-only protocols.
The monitor relies on non-reentry after departure and a single dispatcher.
Multiple visits would require distinct grant IDs. No finite run certifies safety.

## How transfer and completion work

[Training](model.py) · [Controller](dispatch.py) · [Experiment](run.py)

* **Source:** 8 timely, queue-aware schedules × 16 missions, seeds 45300–45307.
  Use GRANT to FINISH (reservation service, not physical time touching the pad)
  from the published MuJoCo Warp logs. Normalize the mean of 19.31 s to four
  ticks, the known target mean. No flight physics was rerun. This is an explicit
  cross-domain alignment assumption.
* **Target:** four training schedules (31001–31004, 192 requests); new test
  seeds 41001–41512; replication 23001–23128. The target does not inherit drone
  IDs or physical coordinates. Arrival order within a bay determines wave
  0, 1, 2, or 3 and later. No future arrivals are needed to compute it at grant.
* **Tensor:** estimate P(D > a | D > l, wave) for service duration D, elapsed age
  a and last confirmed busy age l (0 at grant). The 4 × 25 × 25 table has a
  rank-three logistic CP model: each logit sums three products of one wave,
  one confirmation-age and one elapsed-age factor. Each training duration
  contributes to all eligible cells with l < a. These cells are not independent
  trials. Omit 116 of 516 supported target cells before fitting; the rest share
  factors to impute probabilities, not individual vehicles' hidden trajectories.
* **Fit:** 180 full-batch Adam steps on source; transfer the two time-factor
  matrices, reset the wave matrix, then tune all factors for 80 target steps.
  Same target mask and update budget from scratch and with the source time
  coordinates permuted. Weighted logistic loss plus regularization. This is
  neither approximate message passing nor a Gaussian state-evolution result.
* **Score:** evaluate on a common hold-policy history, before any probe,
  using the hidden state only for scoring. On 30,687 missing owner reports,
  mean squared probability error (Brier, lower better) is 0.07671 source,
  0.04384 car-only, 0.04416 adapted and 0.04147 known dwell law. On the 6,652
  reports in masked cells, car-only scores 0.04929 versus 0.05032 adapted.
  The analytic baseline uses P(D > a) / P(D > l) for the known uniform law.

## Groups and optimization

A block consists of the unresolved owner and q waiting requests at a bay.
There are q owner-waiter pairs and q(q-1)/2 owner-plus-two-waiter triples.
No cubic array is needed. Multiplying vacancy probability by q plus the
triple count, instead of just q, added 16.08 total waiting ticks per schedule
and changed throughput by -0.049 (interval -0.117 to +0.018). This tests a
nonlinear queue size preference, not independent three-agent interactions.

The portfolio variant uses estimated vacancy u and diagonal penalty
d = u(1-u) + 0.05. It maximizes the sum of u_i w_i - d_i w_i²/2 over the
eligible simplex. Its KKT solution has w_i = max(0, (u_i - lambda)/d_i),
with lambda chosen to make the weights sum to one. Draw one eligible bay,
never a fractional clearance. No eligible bay means no check. This is a
regularized allocation heuristic, not a fitted covariance model or a financial
claim. Its throughput difference from the greedy check was -0.004
(interval -0.065 to +0.059).

## Which state needs monitoring?

The delayed-reply experiment keeps the same fitted factors. A diagnostic
computed only from those weights would be identical even when the reply
handling rule causes a conflict. The decision also needs the current grant
and the identity attached to the observation. Charles H. Martin discusses
[spectral health during neural network training](https://calculatedcontent.com/2025/12/13/ww-pgd-projected-gradient-descent-optimizer/);
this is distinct from monitoring communication or physical hardware.

Konstantin Lurie's [work on space-time G-closures](https://users.wpi.edu/~sweekes/KL/coefficts.pdf)
asks about effective properties obtainable by varying materials in space and
time. An analogous question for dispatch is which combinations of capacity,
waiting and conflicts can arise under different layouts of the same checking
budget. The finite policies above are examples, not a characterization of
that set. We did not solve a hyperbolic PDE or run WeightWatcher.

## Reproduce

Use a checkout with both the flight study and sibling case studies, Python
3.12, NumPy and a CUDA-compatible PyTorch. From this directory:

```sh
python run.py --device cuda --check
python run.py --device cpu --check
python stress.py --check
python -m unittest test_transfer -v
```

To regenerate artifacts, run `python run.py`, `python stress.py` and
`python latency.py` in that order. The main run covers 28,800 policy-schedule
combinations (640 × 3 reporting regimes × 15 rules). Source records, target
mask and learned factors are in [factors.json](factors.json). Endpoints are
per seed. Detailed event records are only for the 15 historical seed 23001
outage replays; vehicle IDs in files are zero-based, video labels one-based.
See the [tests](test_transfer.py) for trace, KKT and endpoint checks.

The RTX 5070 Ti Laptop GPU ran fitting and batched dispatch under PyTorch
2.12.0.dev20260408+cu128. CPU matched all main per-schedule integer metrics.
The timed main run including analysis took 10.41 s. A separate synchronized
single-fleet measurement (720 ticks, one repeated schedule, adapted check)
gave median 0.87 ms and p99 1.52 ms. This includes local ranking and dispatch
but excludes transport, sensor response, input construction and retraining.
It is not a hard real-time deadline guarantee.

[Film generator](movie.py): use the [shared rendering and Kokoro dependencies](../coding_agent_claims/README.md#rebuild-the-video).
Run `python movie.py --voice PATH_TO_KOKORO_ASSETS`, then
`python movie.py --preview` and `python movie.py --render`. CPU rendering and
mux took 43.48 s excluding speech generation. 3,688 frames at 24 fps, 1080p,
AAC audio and 22 caption cues.
