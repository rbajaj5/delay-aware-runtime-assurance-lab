# Who can write? Personal agents sharing workspaces

**Follow-up:** [Watch the controller switch models when job durations reverse](QUEUE_SWITCH.md)
(3:03). A new 1,024-seed comparison tests when to ignore job type, with
a separate [coefficient cube replay](QUEUE_SWITCH.md#coefficient-cube).

[![Open the narrated replay of two successful grants and a conflicting write](who-can-write.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/personal_agent_rta/who-can-write.mp4)

**[Watch the narrated MP4 · 3:11](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/personal_agent_rta/who-can-write.mp4)** · [Captions](who-can-write.srt) · [ATIF v2.0 replays](traces/) · [GPU results by seed](results.json) · [Simulator](run.py)

**Can we finish more jobs without letting two agents write to one workspace?**
In a synthetic reporting outage, a tensor model that chose which reservations
to verify finished **41.38 of 48 jobs** on average, versus **40.65** for
checking the oldest reservation. Both made 15 checks and neither admitted a
second writer on any of the 512 matched schedules. A simple table with
complete historical counts did slightly better, at **41.47**.

This is an exploratory simulation of independent assistants. There are no
messages between agents, real users, production traces, actual file writes
or model API calls. The policy tested is **exclusive access**, not general
compliance. The results are not a benchmark of a cloud service.

## Follow one grant

- **0:15 · Agent builder.** Agent 12 starts a sync at tick 6 in workspace D.
  Agent 33 requests a build. Routine reports disappear at tick 9. In the
  [timer trace](traces/timeout.atif.jsonl) both requests get a successful
  response. A tool response ends the request, not the job.
- **0:29 · Platform admin.** The simulator's workspace audit shows that
  agent 12 works on [6, 13) and agent 33 on [10, 13). The second grant
  violates the single-writer policy. That is one violation, three
  workspace-ticks of overlap. Separate client success rates miss this.
- **0:47 · Calibration.** The model learns from 768 isolated jobs. Its
  estimates rank requests for an independent status check.
- **1:10 · Live checks.** In the [guarded trace](traces/tensor.atif.jsonl),
  workspace B gets the check at tick 10. D is confirmed free at tick 13.
  Agent 33 runs on [13, 16). At tick 15, D ranks first again, but the
  check says busy. Agent 02 waits until tick 16.
- **1:35 · Compare the timelines.** On this first seed, 61001, tensor and
  oldest-first scheduling both finish 43 jobs. The gain is a batch result.
  **2:19** compares equal budgets; **2:44** shows a reversal.

## Results during the outage

Each row replays the same 512 schedules (seeds 61001 through 61512).
Jobs, wait, checks and violations are means per 48-tick schedule. Wait
is the sum of request-to-grant ticks, capped at the horizon for requests
still waiting. A violation is a new grant while a prior writer is active.
The final column counts schedules with at least one such grant.

| Release or check rule | Finished / 48 | Wait ticks | Checks | Violations | Affected schedules |
|---|---:|---:|---:|---:|---:|
| Hold for routine confirmation | 33.62 | 1131.99 | 0 | 0 | 0/512 |
| Timeout after four ticks of service age | 42.94 | 736.56 | 0 | 6.379 | 512/512 |
| Release on estimated vacancy of at least 90% | 40.95 | 835.55 | 0 | 0.049 | 25/512 |
| Check oldest reservation | 40.65 | 851.26 | 15 | 0 | 0/512 |
| Check by masked lookup | 41.26 | 820.46 | 15 | 0 | 0/512 |
| **Check by masked tensor** | **41.38** | **812.70** | **15** | **0** | **0/512** |
| Check by full lookup | 41.47 | 809.87 | 15 | 0 | 0/512 |

A conflicting admission does not stop either job in this model. Unsafe
throughput therefore includes jobs whose outputs could be unusable in a real
system. All four verification rules have the same budget of at most one
check per tick. During this particular outage each used all 15.

### How much came from inference?

Mean paired change in completed jobs, tensor minus comparator. Intervals
are descriptive 95% percentile intervals from 4,000 resamples of matched
schedules, fixed fit and mask. Wins, ties and losses are from the tensor's
perspective. Rounding is after subtraction.

| Comparator | Mean change | Interval | Wins / ties / losses |
|---|---:|---:|---:|
| No extra checks | +7.766 | +7.572 to +7.957 | 512 / 0 / 0 |
| Oldest first | +0.730 | +0.625 to +0.836 | 266 / 184 / 62 |
| Masked lookup | +0.119 | +0.051 to +0.189 | 118 / 320 / 74 |
| Full lookup | -0.084 | -0.148 to -0.020 | 64 / 353 / 95 |

**Most of the improvement came from access to live evidence.** Against
the same masked training counts, the learned ranking had a small advantage
over a pooled lookup. The full lookup was added as a follow-up after the
first run. It uses all the same calibration calls without masking. No
claim of general tensor superiority follows. These intervals do not
incorporate training or mask variability or correct for multiple contrasts.

### When timing changes

No refitting. The same test seeds are reused across conditions; do not
pool the rows as independent data. Both guarded policies below had zero
observed conflicting grants in every row.

| Condition | Oldest first | Tensor + guard | Tensor minus oldest |
|---|---:|---:|---:|
| Reports always available | 43.07 | 43.07 | 0.00 |
| 20% independent report loss | 42.91 | 42.97 | +0.07 |
| Reporting outage, ticks 9 to 23 | 40.65 | 41.38 | +0.73 |
| Outage, reverse job speeds | 40.55 | 38.84 | -1.71 |
| Outage, duration independent of job type | 39.81 | 38.99 | -0.82 |
| Outage, live checks also unavailable | 33.62 | 33.62 | 0.00 |

With reversed speeds, the prediction-only rule violated the policy in
**510/512** schedules. The guarded tensor policy spent more checks on busy
owners. It lost throughput but did not convert a bad ranking into a grant.
If status evidence never returns, the protected policy can block indefinitely.

## What the controller knows

1. **ATIF v2.0.** [traces.py](traces.py) creates isolated synthetic
   `run_isolated` calls and validates event and consolidated documents
   using the ATIF SDK. It extracts duration and job type from the tool
   record, not from test outcomes. The [training rows](calibration.json)
   are [seed, agent index, job-type index, duration], 16 seeds 51001 to
   51016. [One training session](traces/calibration.atif.jsonl) is included.
2. **Tensor inference.** For job type k, last confirmed busy age l and
   current age a, estimate P(duration <= a | duration > l, k).
   Grant counts as busy at age zero. A 4 x 8 x 8 array stores eligible
   and finished counts. Among 95 supported cells, a seeded mask hides 19.
   Unsupported and withheld cells have zero training weight, not a label
   of zero. The [rank-3 logistic CP fit](../fleet_transfer/model.py) sums
   three products of type, last-busy and current-age factors, then applies
   a sigmoid. Adam runs 300 steps. Scores are rounded to 1/10,000; ages
   above 7 are clipped. They are not calibrated guarantees or necessarily
   monotone. Lookup uses (finished + 1)/(eligible + 2), pooling observed
   types at the same ages for missing cells, defaulting to 0.5 without
   support. Full lookup uses all supported cells, 0.5 elsewhere.
   Cell masking tests missing aggregates, **not** independent histories:
   one calibration job can contribute to several cells. The test jobs
   themselves are disjoint from calibration.
3. **Queue-aware runtime assurance.** Retain each grant until the owner
   is confirmed absent. Among unreported owners with a waiting queue, rank
   by estimated vacancy or age and check at most one, breaking ties by
   lower agent ID. A busy check updates the last busy age. Only an
   authoritative free result can clear an unreported owner in the
   protected arms. No estimated value can issue a grant. Service is
   FIFO within each workspace, ties by ID, at most one new writer per
   workspace per tick. The timer and prediction-only controls deliberately
   release unverified claims. All policies use available routine reports.

**Assumptions matter.** Initially empty workspaces, one serialized dispatcher,
immediate accurate checks, no out-of-band writers, no restarts and no stale
check responses. Under these assumptions every active owner remains
reserved in the protected arms. That invariant, not tensor accuracy, explains
the zero violations. A system with delayed reads, multiple dispatchers or
retries would need a new experiment and destination-side enforcement.
An ATIF trace alone cannot provide that enforcement.

### Inputs and evidence

[Workload](workload.py) extends the [previous independent-client simulation](../fleet_interactions/).
48 independent agents each request one of four workspaces uniformly at
ticks 0 through 15. Take a uniform integer d from 2 through 6, and separately
draw a uniform job type (format, build, export, sync). Duration is
1 + floor((d - 2)/2) plus the respective offset (0, 1, 3, 4). Reverse
the offsets for the shift test. Use d directly for the independent-duration
control. A grant at t occupies [t, t + duration); completion by 48 counts.

[results.json](results.json) includes all per-seed metrics, parameters,
factors, mask, scores, device and first outage replay. Only that first
test seed has [ATIF and ATIF-E exports](traces/) for all seven policies.
Each session contains 48 peer trajectories. Test calls are
`request_workspace`, open until grant. The custom
`io.github.rbajaj5.workspace` extension records reports before dispatch
(null = missing), owners after routine reports, candidates with scores
where applicable, checks, releases and grants. The separate `audit`
field records true occupancy and finishes for evaluation only. Indices
are zero-based; the film displays agents 01 to 48 and workspaces A to D.
Ticks use an artificial clock. No hidden test duration enters the planner.

## Reproduce

Run here in a checkout including the sibling studies. Python 3.12,
PyTorch 2.12.0.dev20260408+cu128 on an RTX 5070 Ti Laptop GPU for fitting
and batched scheduling. Input generation, paired bootstrap and ATIF
processing use CPU. Use the [pinned ATIF 2.0.0 dependencies](../coding_agent_claims/observability/requirements.txt)
in a separate environment if needed. The [scalar tests](test_personal.py)
use only the standard library.

```sh
python -m unittest test_personal -v
python traces.py validate
python run.py --device cpu --check
python run.py --device cuda --check
```

To regenerate, run `python traces.py calibrate`, then `python run.py --device cuda`,
then `python traces.py replay`. The check mode instead reuses the saved
quantized scores. All 21,504 policy schedules were independently reproduced
with a scalar dispatcher. Those are 7 policies x 6 conditions x 512 shared
seeds, **not** 21,504 independent workloads.

[Movie renderer](movie.py) · [Narration](narration.py). Use the
[existing film environment](../coding_agent_claims/README.md#rebuild-the-video)
with Kokoro assets. Run `python movie.py --voice PATH_TO_KOKORO_ASSETS`,
`python movie.py --preview`, then `python movie.py --render`. CPU render
and mux took 50.95 s on this run, excluding simulation, speech synthesis
and preview. H.264, 1920 x 1080, 24 fps, AAC narration, 27 caption cues.
