# What if 32 alarms share stale telemetry?

**Moderate correlation preserved a deadline benefit but not a clear gain in ranking close calls.** When all alarms saw one partly stale forecast and received identical noise, they acted like one noisy switch. More batches finished late than with a single noiseless switch.

[![Watch the narrated experiment, including the 32 recorded votes](results/critical_path_preview.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/results/critical_path.mp4#t=310)

[Watch from 5:10](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/results/critical_path.mp4#t=310) · [Full MP4, 6:32](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/results/critical_path.mp4) · [Captions](results/critical_path.srt) · [Primary estimates and intervals](results/correlation_primary.csv) · [320 settings](results/correlation_sweep.csv) · [Numerical controls](results/correlation_controls.csv)

## One report, different amounts of shared noise

**Next experiment:** [32 alarms on a delayed plasma diagnostic](plasma/) tests the same question on simulated electron trajectories with a real FIFO packet backlog and a four-tick warning target. [Narrated film (1:42)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/plasma/results/plasma.mp4).

The [original experiment](RESONANCE.md) already gave all 32 alarms the **same** partly stale forecast. This follow-up changes the correlation of the noise added **before** each alarm thresholds that forecast. It does not add noise to service times or change the physical queue.

We kept noise SD at 2 time units from the earlier study. Each row uses the same 8,192 new test queues. We calibrated the hold rule separately for each condition to target a 10% false alarm rate on 2,048 development queues. The test rates differ slightly. The comparator uses the same calibration with no added noise, not an unrestricted hold every time a forecast exceeds the deadline.

| Noise correlation | Unanimous on close calls | Close-call AUC | False alarms | Late after control | Change in late batches, pp (95% CI) |
|---:|---:|---:|---:|---:|---:|
| No noise | 100% | .5691 | 10.69% | 24.36% | reference |
| 0 | 20.9% | .5824 | 9.94% | 22.47% | -1.89 [-2.14, -1.63] |
| .10 | 24.8% | .5808 | 9.98% | 22.46% | -1.89 [-2.13, -1.65] |
| .25 | 31.4% | .5786 | 10.01% | 22.47% | -1.88 [-2.11, -1.65] |
| .50 | 43.7% | .5749 | 10.03% | 22.49% | -1.87 [-2.09, -1.65] |
| .75 | 60.0% | .5702 | 10.05% | 22.74% | -1.62 [-1.81, -1.42] |
| .90 | 74.6% | .5653 | 10.16% | 23.65% | -0.70 [-0.84, -0.57] |
| .99 | 91.9% | .5584 | 10.20% | 24.70% | +0.35 [+0.25, +0.45] |
| 1 | 100% | .5550 | 10.16% | 25.17% | +0.82 [+0.71, +0.93] |

**Detection and intervention answer different questions.** The close calls are 1,659 forecasts within five time units of the deadline, 759 of which would miss without intervention. AUC is the probability that the score ranks a late batch above an on-time one, giving ties half credit. At zero correlation the gain over the noiseless bit was .0132 (95% CI .0007 to .0258). At .50 it was .0058 (-.0052 to .0169), inconclusive. At 1 the change was -.0142 (-.0247 to -.0037). The separate late-rate column covers **all** queues and includes the costs and outcomes of changing the release order. Throughput at .50 was 254.91 vs 254.82 jobs per 1,000 time units without noise.

The sweep tests a static threshold-array form of stochastic resonance. With independent draws, close-call AUC rose from .5691 at SD 0 to .5824 at SD 2 and fell to .5180 at SD 64. At .50 correlation the highest observed AUC was .5768 at SD 1, not 2. At .99 and 1 no tested positive SD beat the noiseless AUC. Peaks are exploratory. The late-rate reversal between .90 and .99 at SD 2 is not a universal cutoff.

**Calibration matters.** If we instead kept the cutoff and tie probability fitted at zero correlation, the test false alarm rate rose from 9.94% to 13.57% at full correlation. The apparent late rate there was only 21.73%, but this spends more of the alarm budget. The original unrestricted noiseless trigger also used more false alarms (13.30%) and finished 21.64% late. Retaining the numerical margin at the calibrated budget gave .5841 close-call AUC and 22.55% late. There is no basis here for replacing that margin with random votes.

## What if the reports themselves change?

| Telemetry available to the alarms | No noise: late | SD 2, correlation .50: late | SD 2, correlation 1: late |
|---|---:|---:|---:|
| Old estimates only, no updates | 29.18% | 27.99% | 29.38% |
| One shared partial report | 24.36% | 22.49% | 25.17% |
| Four partial reports, eight alarms each | 20.94% | 20.80% | 21.19% |
| Complete current service grid (oracle) | 14.09% | 15.33% | 15.41% |

In the four-report comparison only the trigger gets extra reports. The choice of order still uses report one. Each report independently sees each refreshed cell with probability .5, otherwise keeping its old value. The four masks can overlap: an update is visible to at least one group with probability 1 - .5⁴ = 93.75%. The controller votes on separate forecasts, not a merged grid. **This comparison increases collective information, not just the number of agents.** Averaging the four numerical margins instead of thresholding them yielded 20.46% late. The oracle is a diagnostic, not a deployable input; forcing the same false alarm target even there can waste holds.

## Reproduction and scope

- [Workloads](results/shared_queues.csv): synthetic 512-job, 512-server FIFO tandem queue. Independently redraw 10% of exponential service times in expectation. The generator checks all 2,048 historical development rows against the [prior study](POLICY.md) before using eight new test streams of 1,024 batches. All interventions see matched underlying queues.
- For forecast margin m = predicted finish + 1 - 2020, alarm i votes if `m + SD * (sqrt(rho) * Z + sqrt(1-rho) * Zi) > 0`. Independent standard normals Z and Zi are redrawn for each batch and trial, with Z common across the 32 alarms. Rho measures noise correlation, not vote correlation, time autocorrelation or the age of a report. The same underlying draws are reused across settings. At rho 0, conditional on a shared margin and positive SD, the count is binomial with success probability Φ(m / SD); at rho 1 the count is 0 or 32.
- One review unit is charged to every batch. A false alarm is a hold on a batch that would meet 2,020 including review. A hold consumes two more units and selects the better forecast of the original order or swapped job halves. All jobs finish. The monitor cannot see actual alternative outcomes. We integrate randomized ties at the cutoff and average 64 trials per batch; this is not 64 times as many independent batches. The sweep also records the frozen cutoff and strict majority alternatives.
- Pointwise paired 95% percentile intervals use 3,000 bootstrap draws of whole test queues, stratified by no-hold lateness for weak AUC. They condition on development calibration, are not adjusted for multiple comparisons and do not cover deployment shift. Each scene's close-call subset uses its first feed. The film replays the first 16 draws for the shared test margin nearest -1 (seed 920003, index 221), not a sequence of new measurements.
- [CUDA metadata and vote snapshots](results/correlation_run.json): RTX 5070 Ti Laptop GPU, CUDA 12.8. From this directory run:

```sh
python shared_queues.py
python shared_noise.py
python -m unittest test_shared_noise test_resonance test_policy test_joint test_passage
python critical_path_film.py
python critical_path_film.py --render --nvenc
```

The first two scripts require CUDA. Skip the first to reuse the published queue data. [CPU checks](test_shared_noise.py) include the analytic endpoints, input isolation, calibration records and filmed ballots. See [film dependencies and reuse of the published narration](PASSAGE.md). These are simulations of one pre-release decision, not network traces, a safety guarantee, or evidence of [blackness of the noise](PASSAGE.md#blackness-of-the-noise).
