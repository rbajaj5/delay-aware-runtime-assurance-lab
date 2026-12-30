# When should a dispatcher stop trusting job type?

[![Watch four queues compete for a single check](switching-queues.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/personal_agent_rta/switching-queues.mp4)

**[Watch the narrated MP4 · 3:03](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/personal_agent_rta/switching-queues.mp4)**
| [Captions](switching-queues.srt) | [Coefficient cube](#coefficient-cube)

[Design](switch_plan.md) | [CUDA replay](queue_switch.py) |
[Per-seed results](queue_switch.json) | [Independent check](test_queue_switch.py) |
[Original trial](README.md) | [AMP pilot](AMP_PILOT.md).

**Result:** Switch the order of verification, not the rule for release.
An online gate recovered nearly the better learned model's throughput under
each stationary regime. An even better policy on the equal-weight mix used
the same alarm to fall back to checking the oldest reservation.

## Follow the film

- **0:00. One live check.** Four queues have waiting writers. On reversed
  seed 71093, tick 9, CP and AMP rank agent 39's three-tick build first
  (73.22% and 58.29% estimated free). It is busy. Age picks agent 9's
  four-tick export instead. It is free. These are alternative replays of
  one decision, not two checks in one tick.
- **0:28. Reverse the speeds.** Format, build, export and sync take a
  shared random base of 1 to 3 ticks plus offsets of 0, 1, 3 and 4.
  Reverse the offsets, not the arrival order. The age rule compares
  **current holds with waiters**, not wait times of pending requests.
- **1:12. Feedback.** On seed 71001, timing changes after the third job
  in each workspace. The pre-check error gap moves from -0.0329 at tick 14
  to +0.0268 at tick 15. AMP checks agent 16, the age fallback checks
  agent 42. Their later observations need not match. The controllers
  are simulated independently. [Both traces](cube_replay.json) include
  hidden ground truth for auditing only.
- **1:49. Recovery lag.** The alarm is not a perfect regime detector.
  Compare the share using AMP under a change and under its reversal.
- **2:04. Completed jobs.** The equal mix favors switching to age;
  fixed age still wins when speeds flip partway through.
- **2:26. Coefficient cube.** A separate exact test uses the decisions
  to permute storage. It has no influence on scheduling.

## Why the reversal matters

CP is the original logistic tensor fit. AMP is the exploratory adaptation
of [Cheng et al., equations 5-12](https://arxiv.org/abs/2612.32051v1).
Neither model was retrained. This is a small, masked completion table, not
a test of the paper's fully observed Gaussian state-evolution theorem.

The old training distribution makes format and build jobs shorter than
export and sync. Reversal assigns the offsets in the opposite order.
CP continues to favor the originally fast types. AMP relies less heavily
on those differences. It does not learn the new duration law.

**Example chosen to illustrate disagreement, not throughput:** on reversed
seed 71016 at tick 9, all four queues have waiters and the same missing
status. Scores are estimates of vacancy. The last column is audit-only.

| Owner (display ID) | Job | Age | CP | AMP | Actually free? |
|---|---|---:|---:|---:|---|
| 15 | sync | 1 | 0.06% | 47.14% | no |
| 16 | build | 2 | 41.59% | 43.87% | no |
| 18 | export | 4 | 24.78% | 53.95% | yes |
| 12 | build | 1 | 0.15% | 38.78% | no |

CP spends the check on agent 16, who is still busy. AMP picks 18, whose
job has just ended. Only a fresh check lets the next writer in. Both fixed
models finish 46 jobs on this seed. One successful check need not add a job.

**Same-state audit:** on the queues visited by oldest first, ask which
owner each model would check. Their answers cannot change this replay.
Of 15,360 reversed decisions the rankings chose different owners 2,999
times. Only AMP picked a free one 1,425 times; only CP did so 368 times.
Across 61,018 eligible candidates the mean squared error was 0.270 for
AMP vs 0.473 for CP. With ordinary durations CP won on both diagnostics
(628 unique hits vs 257; squared error 0.080 vs 0.163).

**Closed-loop consequence:** when the two policies controlled their own
queues under reversal, AMP found 9.27 free owners per 15 checks vs 7.91 for
CP. Checks wasted on still-busy format/build jobs fell from 7.04 to 5.62
per schedule. Idle-but-reserved workspace ticks with waiters fell from
26.35 to 21.90. Completed jobs rose by 0.827 (paired 95% bootstrap
interval +0.756 to +0.900). These are separate comparisons, not a
conversion of extra checks into completed jobs.

**Ablations:** reducing CP's job-type differences to a quarter of their
size around each age pair's type mean raised reversed completions to
40.235, but cut ordinary completions to 40.721. Removing type differences
entirely gave 40.563 and 40.340. A monotone compression of all scores
toward 0.5 kept every CP start identical. Thus relative ordering, not
merely less extreme probabilities, matters. Removing AMP's reaction term
gave 39.771 on reversal; the corrected-minus-uncorrected difference was
+0.009 [-0.043, +0.061]. No clear evidence that the correction itself
explains the gain. These comparisons support one mechanism, not a unique
causal decomposition of two different fits.

## Online gate

Start on CP. Both models predict whether a previously granted owner has
finished using job type, age and last confirmed busy age. Score only
returned routine reports or the single chosen probe. Let e be squared
error to the observed free/busy indicator. At the end of each tick update:

    D <- 0.8 D + sum(e_CP - e_AMP)
    M <- 0.8 M + count(returned owner labels)

Before the **next** tick, if M >= 2, use the alternate when D/M > 0.02,
or return to CP when D/M < -0.02. Otherwise keep the current choice.
This is a discounted weight, not a number of independent observations.
The alternate is AMP for the two-model switch or oldest first for the
fallback policy. Each policy receives feedback from its own checks.
Neither sees the scenario label, service times, unprobed outcomes, or
future requests in its ranking. The guard retains the claim until
confirmed clear. No gate can authorize a write. Ties go to lower ID.

## Matched results

Mean completed jobs of 48 by tick 48. All eligible policies spent exactly
15 live checks in each outage below; the two controls used none.

| Timing | CP | AMP | Oldest | CP / AMP | CP / oldest |
|---|---:|---:|---:|---:|---:|
| Ordinary outage | 41.146 | 40.944 | 40.455 | 41.141 | 41.148 |
| Reversed outage | 38.952 | 39.779 | 40.653 | 39.779 | 40.653 |
| Equal weight of preceding two | 40.049 | 40.362 | 40.554 | 40.460 | 40.901 |
| Type-independent duration | 38.877 | 39.413 | 39.764 | 39.341 | 39.641 |
| Reverse after three jobs per workspace | 40.047 | 40.259 | 40.525 | 40.225 | 40.482 |
| Restore after three jobs per workspace | 39.959 | 40.443 | 40.555 | 40.438 | 40.581 |
| All reports arrive | 42.695 | 42.695 | 42.695 | 42.695 | 42.695 |
| Outage without checks | 33.487 | 33.487 | 33.487 | 33.487 | 33.487 |

On the equal mix, CP / AMP beat fixed CP by 0.411 [0.375, 0.448] and
fixed AMP by 0.098 [0.070, 0.125], but lost to oldest first by 0.094.
CP / oldest beat the two-model gate by 0.441 [0.404, 0.478] and fixed
oldest by 0.347 [0.310, 0.382]. Equal weight is illustrative only.

**Where feedback helps.** During ordinary outages the gate picked AMP
0.086 of 15 times on average, versus 14.994 under reversal. The reports
before tick 9 nearly suffice when the regime stays constant. Two follow-up
controls on the same seeds restrict scoring to pre-outage reports or probes
only. When timing flips after the third request per workspace, the full
gate moved from 0.1% AMP at tick 9 to 88.5% by tick 23. It gained 0.174
[0.135, 0.215] jobs over pre-outage evidence alone but trailed oldest
first by 0.301. Recovery in the other direction was slow: 77.2% still
selected AMP on the final check. Feedback is selective; ignoring this
and assuming instant detection would overstate the result.

## Validation and limits

1,024 new seeds 71001-72024, 11 policies including two additional
feedback controls, seven conditions: 78,848 simulated schedules on the
RTX 5070 Ti Laptop GPU. No conflicting grants or overlapping workspace
ticks in these guarded runs. Checks are immediate and correct, grants
serialized, no external writers. This is an invariant of the guard under
these assumptions, not proof of production safety. No extra validation
information is provided to adaptive policies.

The two original timing regimes reproduced the published CP and oldest
and AMP / uncorrected pilot results on 512 prior seeds before the
fresh runs. The CPU replay matched per-seed metrics. The independent
integer dispatcher checked both adaptive policies, two evidence
controls and three fixed baselines (50,176 runs) and tested a hidden duration change. Intervals
resample 1,024 paired seeds 4,000 times with replacement, keeping both
regimes together for the equal mix. They are descriptive, conditional on
one calibration, mask and gate setting. No multiple-testing adjustment.

Run from this folder with PyTorch and the saved baseline and pilot files:

    python queue_switch.py --device cuda
    python queue_switch.py --device cpu
    python -m unittest test_queue_switch -v

The CUDA command writes only queue_switch.json. In that file, the
gate_per_tick_9_23 rows are means in order: any check, alternate selected,
successful switch-policy check, successful CP check, successful AMP check.
busy_short means busy probes on historically short types, not observed
short durations. switches counts state changes over all ticks, including
outside the outage. alternate_checks counts probes actually spent using
the alternate. Each seed is one workload, not 77 independent samples.

## Coefficient cube

[Exact checker](cube_replay.py) | [Turn log and digits](cube_replay.json)
| [Rational-cycle derivation](https://github.com/rbajaj5/supercongruences-in-rational-collatz-dynamics/blob/37af4a39bb56cbfa2c639b508a5c4a94b10baa78/cycle-counts/OneLaw.md)

This is a storage test for a supercongruence, not a new proof or a
claim about integer Collatz orbits. For each term `c X^a y^b` of `R^j`,
put the exact tuple `(j,a,b,c)` in bin `(a mod 5,b mod 5,j mod 5)`.
At the checker's depth 10, powers 1 through 11 give 1,221 nonzero terms.
The projection keeps the 244 terms whose exponents are both multiples of
five, then divides those exponents by five. The five gold bins are their
original addresses. Several terms can share one bin.

Each live check selects a slice by one-based agent ID modulo five.
CP rotates a Z slice, AMP an X slice and the age fallback a Y slice.
These are chosen encodings, not physical commands. At each positive
quarter turn the transverse indices move from `(u,v)` to `(4-v,u)`.
The animated squash and rebound have no effect on the discrete permutation.

For both adaptive policies on the mid-run reversal, 1,024 seeds each:

| Read rule | Final layouts missing required terms / 2,048 |
|---|---:|
| Follow the original bin tags | 0 |
| Read the original physical slots | 2,046 |

These are 2,048 schedules, not necessarily distinct permutations. The
second row is a deliberately broken reader, not a rate of arithmetic
failures. A bijection with a correct inverse preserves every label by
construction. The test checks the implementation. For example, following
the labels on seed 71001 with CP/AMP recovers 244 terms; a fixed reader
recovers just 47. The checker compared each restored projection to the
unpermuted one, then evaluated one restored set and the original separately.
For `E[r+2] - 6 E[r+1] + 5 E[r]`, the orders at five were 1, 3, 5, 7
for r = 1, 2, 3, 4, each with first nonzero base-five digit 3.
Here E counts primitive rational cycles with exactly one factor of five
cancelled, as defined in the linked derivation. No all-scale conclusion
follows from four levels.

## Rebuild the film

To regenerate the cube JSON, use a local checkout of the linked math
repository at `37af4a39bb56cbfa2c639b508a5c4a94b10baa78`. The script
checks both source file hashes. No checkout is needed with the saved JSON.
Use [the original film dependencies](../coding_agent_claims/README.md#rebuild-the-video),
Node with Playwright, Edge and the pinned Three.js browser build below.
The renderer checks framing and motion at 360 and 640 pixels and checks
the five gold addresses at each turn. Set `CUBE_BROWSER` to select a
different installed Playwright browser channel.

```sh
python cube_replay.py PATH_TO_MATH_REPO
python switch_movie.py --voice PATH_TO_KOKORO_ASSETS
curl -fsSL https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js -o .film/three.min.js
node cube_frames.cjs
python switch_movie.py --preview
python switch_movie.py --render
```

[Movie and narration](switch_movie.py) | [Three.js turn renderer](cube_frames.cjs).
CUDA handled the schedule simulation. The exact coefficient check ran on
CPU. Final CPU rendering and muxing took 59.95 s, excluding experiments,
voice synthesis and cube plate generation. H.264, 1080p, 24 fps, AAC
synthetic narration, 25 caption cues.
