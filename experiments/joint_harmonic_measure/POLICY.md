# Can a queue monitor prevent a missed deadline?

**Yes in this synthetic test, but waiting alone made things worse.** Across 1,024 fresh batches, reviewing the queue and sometimes swapping two blocks of jobs cut the number of late batches from **337 to 227**. All jobs ran. Throughput went from **254.38 to 254.89 jobs per 1,000 simulated time units**. Five times the modeled overhead reversed the benefit.

[![Play: the critical path and the new pre-release controller](results/critical_path_preview.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/results/critical_path.mp4)

[Download the narrated film (6:32)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/results/critical_path.mp4) · [Captions](results/critical_path.srt) · [Paired outcomes](results/policy_pairs.csv) · [All scenarios](results/policy_summary.csv) · [CUDA run](results/policy_run.json) · [Shared telemetry](CORRELATION.md)

**Skip to 2:02.5 for the controller.** The first part explains the [earlier observation](PASSAGE.md#when-would-the-old-path-give-the-wrong-answer): a small change in finish time can hide a large change in the chain of operations setting that finish. That replay alone could not establish whether intervening helped.

**At 3:37.5: [Blackness of the noise](PASSAGE.md#blackness-of-the-noise).** The mathematical section separates [Tsirelson and Vershik's non-Fock examples](https://doi.org/10.1142/S0129055X98000045), [Tsirelson's projection criterion](https://arxiv.org/abs/math/0402431), and [Himwich and Parekh's directed-landscape theorem](https://arxiv.org/abs/2404.16801) from the finite queue measurements. The [separate stochastic resonance test](RESONANCE.md) begins at 4:00.

## A decision before the first job starts

In a fixed-order tandem queue, delaying the entire batch by two units just makes it finish two units later. The new experiment gives a runtime assurance (RTA) monitor one additional action. It can release jobs **1–256 then 257–512**, or put the second block first. No job is deleted, expedited or interrupted. The ordering within each block and the sequence of 512 servers stay fixed. Each job carries its own service requirements to its new position. The critical path is an outcome, not a route the monitor chooses.

1. **Observe.** Each service time is initially a known unit-mean exponential draw. Independently replace it with probability 10%. Each cell independently reports its updated value with probability 50%; keep the old estimate otherwise. The monitor sees no indicator that an unreported cell changed.
2. **Review.** Pay one simulated time unit. Forecast the batch finish using the later of job arrival and server availability at every operation. If the forecast plus review is at most 2,020, release in the original order.
3. **Hold and replan.** Otherwise pay two additional units. Compare the original and swapped orders using the same partial information. Both incur the hold cost. Use the faster forecast, retaining the original order on ties. Release even if neither is predicted on time.
4. **Score.** Execute the selected order on the true updated service grid. Add all review and hold time to the finish. The clock never resets. A miss means the last job finished strictly after 2,020.

The simulator batches both potential outcomes on CUDA, but the [decision function](passage_policy.py) receives only forecasts. The policy is a single pre-release intervention, not continuous monitoring or a hard guarantee. It requires permission to resequence the jobs.

## What changed

Fresh cohort, 50% update visibility, 1 unit for review and 2 more per hold. Each row uses the **same 1,024 batches**, each containing 512 jobs. Saves and harms are relative to the unmonitored original order.

| Policy | Held | Swapped | Missed | Saved | Newly late | Jobs / 1,000 units |
|---|---:|---:|---:|---:|---:|---:|
| Original FIFO, no monitor | 0 | 0 | 337 | 0 | 0 | 254.38 |
| Trigger on repriced old path | 6 | 6 | 360 | 2 | 25 | 254.27 |
| Trigger on original finish | 346 | 247 | 265 | 110 | 38 | 254.78 |
| Updated forecast, hold only | 348 | 0 | 380 | 0 | 43 | 254.16 |
| **Updated forecast, hold and replan** | **348** | **271** | **227** | **144** | **34** | **254.89** |
| Always compare both orders | 1,024 | 491 | 211 | 187 | 61 | 255.04 |

The stale-path arm sums partially refreshed times along the original maximizing chain. That is only a lower bound on the refreshed forecast. The original-finish arm ignores new reports when deciding **whether** to hold. Once triggered, both use the same updated order comparison as the proposed monitor. The hold-only arm pays for the pause but cannot swap.

- **Against FIFO:** the miss rate fell from 32.91% to 22.17%, a 10.74 percentage point drop (95% paired bootstrap interval 8.30–13.18). Throughput rose **0.201%** (0.162–0.239%). Throughput is total completed jobs divided by the sum of batch finish times, including late batches, for serial independent batches. This is not a measurement of a continuous arrival stream.
- **Against the original-finish trigger:** refreshing the whole queue saved a net 38 more batches, a 3.71 point difference (2.34–5.18). This comparison holds the fallback action fixed.
- **Against always comparing:** selective review used 676 fewer holds but had 16 more misses. Its advantage in miss rate was −1.56 points (−3.22 to +0.10); these data do not establish a winner on misses. [Paired contrasts](results/policy_contrasts.csv)

**Two examples in the film.** Fresh pair 12 is the first rescued batch. The original-order forecast was 2,020.1 before review. Swapping gave a forecast of 1,978.1 before costs. The actual finish changed from 2,024.7 to 1,990.7 including costs. Fresh pair 60 is the first newly late batch with no hold: the review alone shifted 2,019.03 to 2,020.03. These are selected illustrations, not estimates of typical gains.

## When does it stop helping?

| Review + extra hold cost | FIFO misses | Selective misses | Always compare misses | Selective throughput vs. FIFO |
|---|---:|---:|---:|---:|
| 0 + 0 | 337 | 198 | 158 | +0.273% |
| 1 + 2 | 337 | 227 | 211 | +0.201% |
| 3 + 6 | 337 | 300 | 328 | +0.039% |
| 5 + 10 | 337 | 384 | 496 | −0.135% |

At the highest cost the selective policy rescued 99 batches but made 146 newly late. Costs are assumptions in simulation units, **not** measured GPU latencies. The four cost settings are a sensitivity analysis, not a fitted break-even threshold.

With no updates, half the updates or all updates, selective misses were **273, 227 and 139** respectively at the default costs. No updates still leaves the original service grid available. At deadlines 2,000 and 2,040, the 50% policy had 696 and 30 misses versus 796 and 55 for FIFO. These sweeps reuse the same underlying batches; do not pool them as independent evidence.

## Evidence and reproduction

The deadline was chosen after the earlier replay and retained for this exploratory comparison. The replay cohort exactly recovers the previous 1,024 baseline outcomes to numerical tolerance (329 FIFO misses, 216 with the new policy at half visibility). The fresh cohort uses a different seed. There was no formal preregistration. Intervals are pointwise percentile intervals from 4,000 resamples of whole matched batches, with no multiplicity adjustment. They do not cover different service laws, dependent telemetry failures, individual job deadlines, fairness or prediction error outside this model.

From this directory, in a scratch checkout with the [study dependencies](METHODS.md), run:

```sh
python passage_policy.py
python -m unittest test_policy test_passage test_joint
python critical_path_film.py
python critical_path_film.py --render
```

The simulation requires CUDA, reads `results/passage_pairs.csv` and regenerates the policy CSVs and run record. The [independent checks](test_policy.py) cover the two orders against a scalar FIFO oracle, partial observation, tie handling and outcomes across all 216 policy settings. The paired CSV has one row per cohort, visibility and batch; the four finishes before costs (two forecast, two actual) let you reconstruct the sweeps. Per-arm finish, hold and swap columns use the default deadline and costs.

The film script checks the reported values, makes the preview and captions, and reuses the released MP4's synthetic soundtrack on a clean checkout. Rendering also needs Pillow, OpenCV, Matplotlib and FFmpeg. Output is `cache/critical_path.mp4`; add `--nvenc` for NVIDIA encoding. The original learning experiment is unchanged.
