# Can the first boundary reached predict learning?

**The four-facet meter did not beat the controls.** It tracked changing class information but did not reliably improve the forecast of the next ten optimizer updates. A cheap deterministic summary was competitive even when we gave the competing methods equally many learned coefficients.

[Watch the narrated comparison (2:20)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/harmonic_measure/results/boundary_motion.mp4) · [Open the interactive figure locally](explore.html) · [Methods & reproduction](METHODS.md) · [Original single-line case](../../case_studies/harmonic_measure/) · [Local evaluation lock](PROTOCOL.md)

[![Brownian first contact: watch the captioned film](../../case_studies/harmonic_measure/results/boundary_preview.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/harmonic_measure/results/boundary_motion.mp4)

## Follow-up: which boundary matters most?

**New: [Can delayed plasma telemetry warn in time?](plasma/)** In a separate CUDA two-stream simulation, age-aware voting gave timely warnings for 39.1% of crossings versus 34.4% for delay-blind voting at noise correlation 0.5. A simpler fixed numerical forecast reached 68.1%. These are simulated field thresholds, not reactor disruption forecasts. [Watch the narrated film (1:42)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/plasma/results/plasma.mp4).

[![Play the GPU plasma experiment](plasma/results/poster.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/plasma/results/plasma.mp4)

[Four gate speeds, last-passage queues and black noise](PASSAGE.md) · [Figure](results/passage.pdf) · Exploratory, separate from the primary test.

Using the fastest-moving gate instead of the mean gave no clear forecast gain on any task, even near a gate. In a separate 512-job tandem queue, resampling 10% of service times changed the finish by only 0.53% on average, but the old and new critical paths shared just 35% of their operations. The note explains what Yair Minsky's product metric suggests, how to resolve small exit shifts and why finite path sensitivity does not establish black noise.

[![Watch the narrated replay: two critical paths, nearly the same finish](results/critical_path_preview.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/results/critical_path.mp4)

**[Watch the narrated MP4 (6:32)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/results/critical_path.mp4)** · [Captions](results/critical_path.srt) · [GPU policy test](POLICY.md) · [All 216 settings](results/policy_summary.csv) · [Stochastic resonance](RESONANCE.md) · [Shared telemetry](CORRELATION.md)

**At 5:10: what if the noise is shared too?** On 8,192 different test queues, the 32 alarms used a single partly stale report. With the same calibration target, 24.36% finished late without added noise, 22.49% at noise correlation 0.50 and 25.17% at correlation 1. The improvement in ranking close calls at 0.50 was uncertain. [See the correlation sweep and four-report comparison](CORRELATION.md).

**At 4:00: can noise help?** In a new CUDA comparison, 32 noisy votes detected more impending misses than a binary alarm under a similar false-alarm budget. A second test on 8,192 queues found no clear advantage over retaining the numerical forecast. [Read the independent check](RESONANCE.md#did-it-replicate).

**Can the monitor actually help?** From 2:03, the film tests a release decision on 1,024 fresh synthetic queues with half the service updates visible. Holding and sometimes swapping the two job blocks cut late batches from **337 to 227**, with **+0.20%** throughput. Every job ran. Holding alone made 380 batches late. At five times the modeled overhead, even selective replanning did worse than FIFO. [See the matched comparisons and limits](POLICY.md).

## What changed

A single line gives an angular probability. In an activation cell the first facet reached by **one shared path** wins. A whole hyperplane may have no accessible face. In 120 stored cells, deleting gate four changed the law of the remaining exits even after renormalization. Mean total variation was 0.193 on circles, 0.144 on moons and 0.194 on the mixture (119 cells retained with at least 1% reference mass outside gate four). This is real competition, but that does not mean it predicts future learning. [Path-budget audit](results/budget.csv)

![Probe accuracy, geometric speed and association during training](results/trajectories.png)

**For the HKU discussion.** Our analogue of iterate calibration compares a single representation with up to three consecutive representations via label CCA. We then ask a harder, prospective question with frozen forecasters and disjoint outcome labels. On circles, a leave-one-example-out log-score gain from observing the facet reached about 0.250 nats at the final checkpoint, or 0.170 given a coarse angle bit. Yet adding the joint diagnostics increased next-step forecast error. A class association at time *t* is not a prediction of the gain after *t*. [Held-out scores](results/held_out_info.csv) · [Cheng et al.](https://arxiv.org/abs/2612.32051). This is a finite-network experiment, not a corollary of their state evolution.

## Primary test

64 independently seeded test networks per row. The mixture was absent from development. Each number is the mean trajectory MAE in **percentage points of held-out linear-probe accuracy per optimizer update**. Positive gain favors adding the joint summaries to a learned nonlinear geometry readout. The cheaper core uses standard diagnostics. Zero predicts no change.

| Test | Zero | Core | Learned geometry | + Joint | Gain [95% bootstrap interval] | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Circles | .22772 | .16850 | .19354 | .19768 | −.00414 [−.00728, −.00110] | .030 |
| Moons | .11852 | .11398 | .15253 | .15459 | −.00206 [−.00562, +.00148] | .550 |
| XOR mixture | .19298 | .21103 | .23804 | .23810 | −.00006 [−.00411, +.00413] | .976 |

The circles deterioration was 0.33 paired standard deviations. Mean per-run RMSE also got worse by .00168, .00297 and .00161 respectively; its intervals all included zero. **No stopping or assurance claim.** The predeclared screening condition failed. We did not backtest a controller or select a winning horizon. [Errors and RMSE](results/errors.csv) · [Intervals and effect sizes](results/pairs.csv) · [Per-seed MAE](results/seed_mae.csv)

### The compactness test

Replacing the 64 learned nonlinear geometry coefficients with 64 coefficients on the exit law reduced MAE by .01484, .02178 and .01302, respectively. The simpler deterministic geometry model *without that nonlinear block* still beat both. After seeing this, we substituted four normalized exponential distance weights into exactly the same nonlinear readout.

| Test | Four distance weights | Four exit probabilities | Distance MAE minus exit MAE [95% interval] |
|---|---:|---:|---:|
| Circles | .17749 | .17871 | −.00122 [−.00484, +.00235] |
| Moons | .12990 | .13075 | −.00085 [−.00439, +.00246] |
| XOR mixture | .21741 | .22503 | −.00762 [−.01285, −.00270] |

This [exploratory comparison](results/compact.csv) weakens a claim that **harmonic measure specifically** supplied the benefit. The fitted readout may have been sensitive to feature count, scaling, bandwidth or regularization. It is not an equivalence test.

### How small can we measure?

In the wedge, move $(1,1)$ to $(1,1+\varepsilon)$. At $\varepsilon=2^{-15}$ the true change is about 0.000009714. Exactly **54 of 64** coupled trials of 16,384 thresholds recorded zero. The predicted probability of that outcome is 85.29%. It takes 308,395 paired thresholds for a 95% chance of even one changed indicator, not for a precise estimate.

![Paired resolution compared with a separate vanishing-viscosity example](results/resolution.png)

These are different limits. On the left the starting point moves; the PDE stays the same. On the right the PDE changes and the annulus midpoint approaches 0.5. Neither is the numerical tolerance used by walk on spheres. Try the draggable start, sample count and perturbation controls in [explore.html](explore.html) in a local browser; no server, network or login required.

### Non-Gaussian initial weights

Inspired by [Ravi Bajaj's MIT report on Wigner log-determinants](https://web.mit.edu/18.338/www/projects/bajaj_report.pdf), we replaced Gaussian entries in the first two weight matrices only. Matching the first four Gaussian moments changed the forecast **gain** by +.00082 [−.00333, +.00511] on circles and +.00159 [−.00287, +.00623] on moons. Random signs instead shifted the circles contrast by +.00535 [+.00133, +.00938]; the sign-law gain itself was +.00121 [−.00223, +.00475]. These are matched exploratory intervals, not proof of insensitivity or of a useful sign-law meter. No materiality margin was set. [Results](results/weight_laws.csv)

### Transfer and cost

Binary image screens (24 runs each) gave gains of +.00803 on MNIST, −.02564 on Fashion-MNIST and −.01113 on CIFAR-10. Only the Fashion interval excluded zero, in the unfavorable direction, before multiplicity adjustment. Width 128 on circles looks promising against the large learned model (+.02521), but its joint MAE was .16154 versus **.01989 for no change**. The high-overlap mixture similarly lost to no change. The repeated-16-example arm reduced training loss from .695 to .166 while validation loss rose from .708 to .965.

![Stage cost versus accuracy on the primary tasks](results/cost.png)

Among the four timed variants, adding joint summaries to deterministic geometry was not on the one-step empirical frontier in any of the 30 test or stress blocks. These are amortized synchronized stage timings including instrumentation, not production latency or separately optimized implementations. Learned random-feature fits were not timed in this frontier. [Costs](results/frontier.csv) · [Curves](results/curves.csv) · [All run blocks](results/registry.json)

**Verdict:** A for the incremental forecasting claim under this protocol. B is a possible interpretation of the replacement result, but the simpler distance control is at least as competitive here. The experiments do not support C, D or E. A worthwhile next test would repeat independent development fits and compare soft distance weights with high-budget exit laws on a new task, selecting bandwidth only on development runs.
