# Cyber-physical security: who still owns the landing pad?

**Ravi Bajaj**  |  Python, MuJoCo Warp, CUDA  |  Fault injection and event-log analysis

A controller can see an empty pad while the drone it already authorized is still
flying toward it. This case study follows that gap from a missing message to a
physical conflict. It uses the [archived flight experiment](../../experiments/20261027_gpu_fleet_scaleup/)
and adds an independent check of grant order and sampled occupancy. No new flight
trials are counted here.

[Watch the narrated flight replay](https://github.com/rbajaj5/delay-aware-runtime-assurance-lab/releases/download/gpu-fleet-trajectories-2026-10-27/sixteen_drone_gpu_trajectories.mp4) |
[Inspect the scheduler](../../experiments/20261027_gpu_fleet_scaleup/evidence_v2/source/simulate.py#L51-L119) |
[Run the audit](audit.py) | [Download the episode table](episodes.csv)

![Matched altitude and pad occupancy traces. Timeout authorizes the second drone at 1.36 seconds and peaks at four in the zone; the protected run waits until 19.90 seconds and peaks at one.](landing.png)

## From a missing message to a physical consequence

In the pictured pair (seed 45300), drone 0 receives a grant at 0.16 s and
starts at 0.30 s. Its acknowledgement of acceptance never arrives.

| Simulated time | Timeout rule | Queue-aware rule |
| --- | --- | --- |
| 1.36 s | Releases the reservation and grants pad 0 to drone 4. | Keeps drone 0's reservation. |
| 8.70 s | Drones 0 and 4 both occupy the pad zone. | Only drone 0 occupies the zone. |
| 19.90 s | Drone 4 has already been sent. | Fresh telemetry reports completion and a clear pad. Drone 4 gets its grant. |

**Trust boundary:** the scheduler can issue a command, but cannot infer from
silence that the receiver stopped. Both policies require fresh pad-clear evidence
before a grant. Only the timeout policy can drop ownership after 1.2 s without
an acknowledgement. The alternative waits for completion of the original
mission and a clear pad in a report at most 0.6 s old. The simulation assumes
truthful endpoints. Message loss is a fault model, not evidence of malicious
activity. Neither source authentication nor protection from forged telemetry
was evaluated.

## The tradeoff across all 48 simulated episodes

Each row compares eight matched pairs, 16 drones per episode, four pads and
100 simulated seconds. Columns read **timeout / queue-aware**.

| Communication profile | Early grants, total | Runs with pad overlap | Mean missions finished out of 16 |
| --- | ---: | ---: | ---: |
| Timely | 0 / 0 | 0 of 8 / 0 of 8 | 16 / 16 |
| Lost acceptance acknowledgements | 96 / 0 | 8 of 8 / 0 of 8 | 10 / 16 |
| Lost acknowledgements and telemetry outage | 32 / 0 | 8 of 8 / 0 of 8 | 0 / 4 |

An **early grant** is a new grant while an earlier mission on that pad has
not emitted FINISH. Count the grant once even if several missions are pending.
This conservative diagnostic is not a count of collisions. **Overlap** means
two or more centers within 0.85 m horizontally of a pad and below 0.70 m at
the same 20 ms sample. **Finished** counts final FINISHED states; subsequent
disarming removes a drone from that count.

Holding ownership prevented repeated grants in the recorded outage cases, but
**12 missions remained unfinished** in each queue-aware run. That is the
availability cost relative to normal service; the timeout policy did even worse
under the same outage. Eight constructed pairs per profile do not estimate
incident probabilities in deployment.

## Reproduce the analysis

From the repository root, with Python 3.10+ and no simulator or GPU:

```sh
cd case_studies/command_integrity
python audit.py
python -m unittest -v test_audit
```

The checker pairs saved input digests, reconstructs commitments and terminal
counts from [48 event logs](../../experiments/20261027_gpu_fleet_scaleup/evidence_v2/summary.json),
and compares the results with the [published aggregates](../../experiments/20261027_gpu_fleet_scaleup/evidence_v2/aggregates.json).
It separately recomputes occupancy from coordinates for the six retained
frame traces (seed 45300 only). For the other 42 runs, conflict flags come
from the summaries. Blank first-conflict times mean either no sampled conflict
or no frame trace; check `positions_checked` and `conflict` together.

Use `python audit.py --csv new.csv` for a fresh export. With Matplotlib installed,
`python figure.py` redraws the first 36 seconds of the matched example.
[Audit tests](test_audit.py) cover wrong release evidence, overlapping grants,
bad pairings, occupancy disagreement and exact CSV reproduction.

## What the assurance work establishes

- **Runtime assurance** decides whether to release a resource. The design goal
  is that an unresolved prior grant cannot authorize overlapping work.
- **Formal verification** could establish that invariant under explicit assumptions
  about message identity, completion, sensor error and cancellation. This audit
  checks finite traces; it is not such a proof.
- **Testing** looks for counterexamples and records delays and work left undone.
  A discovered failure is information, not a loss attributable to the tester.

For a follow-up cost study, first set the safety constraint. Among admissible
policies compare waiting time, work unfinished, recovery effort and engineering
costs under the same fault inputs. Record who pays separately from total resource
cost. These traces measure neither financial returns nor personnel outcomes.

## Related projects

| Question | Evidence |
| --- | --- |
| Can more lookahead make a monitor worse? | [Registered quadrotor study](../../course_study/): 175/1,000 exits at N=3 and 0/1,000 at N=4 in fresh confirmation. A different experiment, not a fleet replication. |
| Can two different IDs authorize the same physical job? | [Shared watering budgets](https://github.com/rbajaj5/humanoid-gardening-queues) |
| Can a retry repeat an actuator command? | [Washer task and receiver tests](https://github.com/rbajaj5/humanoid-laundry-queues) |
| What does waiting for proof cost? | [Two humanoids, one tray](https://github.com/rbajaj5/neural-hanzi/tree/main/examples/tray_handoff) |
| What evidence supports a claim? | [Offline RAG review](https://github.com/rbajaj5/assured-autonomy-rag), [synthetic claim routing](https://github.com/rbajaj5/evidence-gated-medical-llms-capstone) and [alert ablations](https://github.com/rbajaj5/evidence-gated-pgx-llm-alerts) |
| How does an independent gate handle correlated exposures? | [BetGuard simulation](https://github.com/rbajaj5/sports-betting-assurance) |

The latter software studies illustrate decision and evidence checks; they do
not validate the aircraft or the robot models.
