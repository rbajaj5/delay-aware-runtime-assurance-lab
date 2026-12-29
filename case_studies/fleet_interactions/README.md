# Independent agents, shared curbs

[![48 independent clients compete for four pickup bays. Open the 2:20 narrated replay.](fleet-tensors.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/fleet_interactions/fleet-tensors.mp4)

**[Watch the narrated MP4 · 2:20](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/fleet_interactions/fleet-tensors.mp4)** · [Captions](fleet-tensors.srt) · [Replay data](batch.json) · [Python](fleet.py)

At **0:15** follow the rectangular matrix, **0:30** compare groups that
look identical in pair totals, **0:57** watch occupancy reports disappear,
and **1:30** inspect the same agent's request under both policies.

**Synthetic discrete-event simulation, not Waymo telemetry, vehicle dynamics,
a road map or a fleet safety estimate.** Four street names provide a San
Francisco-inspired setting only. No clients exchange messages. Each independently
requests one vehicle at one bay. Only the dispatcher sees the queues.

## What changed

Means across 128 paired synthetic workloads per reporting condition, 48 requests
each, with a 48-tick observation horizon. One overlap means a single-capacity
zone with two or more admitted vehicles for one tick. It is not a crash.

| Occupancy reporting | Zero-fill overlaps | Queue overlaps | Zero-fill finished | Queue finished |
|---|---:|---:|---:|---:|
| Complete | 0 | 0 | 42.05 | 42.05 |
| Independent 20% missing | 37.00 | 0 | 46.43 | 40.52 |
| All missing at ticks 9 to 23 | 45.91 | 0 | 47.99 | 32.07 |

In the first outage replay (seed 23001), vehicle 33 requests Market at tick 5.
Zero fill grants it at tick 9 while 24 is still using the bay. The queue
retains 24's reservation and grants 33 at tick 24, even though the bay
was actually vacant from tick 11. Both tool calls returned grants.
The guard exchanges availability for exclusivity. Overlapping services
continue to completion in this toy model, so naive throughput includes
capacity violations. No operational recommendation follows.

Both policies use FIFO by arrival and ID with at most one new admission per
zone per tick. Only the release rule differs. A missing report is unknown.
Zero fill interprets it as absent. The queue remembers the grant until
the corresponding vehicle is observed absent. There are no false reports,
lost grants or unexpected entrants. Starting empty with these assumptions,
the latter rule cannot release an active holder; numerical results check
the implementation, not a new general guarantee. A permanent blackout
could block a bay indefinitely.

## Which tensor?

- At each tick, X has 48 rows (vehicles) and four columns (zones). X[i,z,t]
  means waiting or active, including new arrivals. It is fully known from
  the simulator for this retrospective analysis. A column's nonzero set is
  a variable-size group, not necessarily three agents.
- The pair matrix sums X(t) X(t) transposed over time. More explicitly,
  P[i,j] = sum over z,t of X[i,z,t] X[j,z,t]. The third-order tensor adds
  a third factor X[k,z,t]. For distinct i,j,k it counts simultaneous
  three-way demand. It does not imply a legal contract or peer communication.
  Sequences AB, AC, BC, empty and ABC, A, B, C have identical pair totals
  including diagonals, but their ABC counts are zero and one respectively.
- Occupancy Y is separate from demand. Before dispatch a mask says which
  vehicle reports arrived. The trace represents observed absence as 0,
  presence as 1, and missing as JSON null. Post-dispatch ground truth is
  for evaluation. No matrix completion algorithm or hidden labels feed the
  guard. Missing reports are injected, not operating-system memory faults.
- One float32 48 x 4 x 48 demand array uses 36 KiB; a materialized
  48 x 48 x 48 triple array uses 432 KiB. At 10,000 agents a dense
  float32 triple array alone would need 4 TB (decimal). For the aggregate
  count the code uses sum of choose(group size, 3) and checks it against
  a full contraction on the first seed. These are payload sizes, not peak
  allocator measurements. The dispatcher does not need to allocate a cube.

## ATIF evidence and reproducibility

[Zero fill](traces/zero.atif.jsonl) · [Queue-aware](traces/queue.atif.jsonl) ·
[Event streams](traces) · [Exporter](trajectory.py) · [Tests](test_fleet.py)

Two ATIF v2.0 sessions cover **only seed 23001, outage condition**. Each
contains 48 peer trajectories, one per simulated client. A request action
ends at grant, not service completion. Unanswered calls stay open. Each
custom io.github.rbajaj5.curb extension records the visible report vector,
simulated occupancy and completions. Indices start at zero; the film displays
IDs starting at one. The SDK validates both formats. The other runs retain
metrics; rerun to regenerate inputs. These are generated client actions,
not language model inferences.

Run from this directory in a checkout containing the sibling coding-agent
study. Install PyTorch appropriate to your hardware. Use a separate Python
3.12 environment with the [pinned ATIF dependencies](../coding_agent_claims/observability/requirements.txt)
for the export if desired.

```sh
python fleet.py --device cuda --check
python fleet.py --device cpu --check
python -m unittest test_fleet -v
python trajectory.py
```

Omit --check to regenerate batch.json. Seeds 23001 through 23128 each
generate 48 uniform zone assignments, arrivals at ticks 0 to 15, dwell
times 2 to 6 ticks, and a matched drop tape. All six policy/condition
combinations reuse the same inputs per seed. Waiting sums request-to-grant
ticks, capped at tick 48 if unserved. CUDA tensor dispatch and contractions
ran on an RTX 5070 Ti Laptop GPU; CPU results matched, and a scalar reference
checked all 768 runs. See batch.json for exact build and per-seed metrics.

The [movie renderer](movie.py) uses the [earlier film's dependencies](../coding_agent_claims/README.md#rebuild-the-video),
local synthetic narration and CPU encoding. Run python movie.py --voice
PATH_TO_KOKORO_ASSETS, then python movie.py --preview and python movie.py
--render. The charts show scheduled events, not spatial motion.

For context: [Higher-order interactions](https://arxiv.org/abs/2110.06023),
[ATIF specification](https://atif.harborframework.com/spec/v2.0) and
[Waymo Open Motion Dataset](https://waymo.com/open/data/motion/). No external
vehicle tracks or private dispatch records were used.
