# Does motion at a ReLU boundary predict learning?

[![Watch the first-hit paths and forecast comparison](results/boundary_preview.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/harmonic_measure/results/boundary_motion.mp4)

**[Watch or download the narrated MP4](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/harmonic_measure/results/boundary_motion.mp4)** · 2:20, captioned · [Joint-boundary follow-up](../../experiments/joint_harmonic_measure/README.md) · [Interactive figure](../../experiments/joint_harmonic_measure/explore.html)

At **0:52**, compare updates 10 to 20. The meter raised both average forecasts. On circles that corrected an underestimate (0.490 to 0.553, observed 0.615); on moons it amplified an overestimate (0.230 to 0.268, observed 0.192). Mean absolute error across seeds fell from 0.4651 to 0.4463 on circles and rose from 0.2710 to 0.2948 on moons in that interval. This illustrates the error pattern, not a causal law about shapes. At **1:25** the film switches to competing boundaries. The final four-gate experiment uses a different network and a stronger baseline.

The [render script](../../experiments/joint_harmonic_measure/film.py) uses saved forecasts, illustrative discretized paths and synthetic narration. Run it from the follow-up folder to reuse the published audio.

**Sometimes, but not reliably enough to stop training.** On concentric circles with a two-dimensional bottleneck, adding the boundary features reduced the error in forecasting the next gain by 3.2%. On two moons at the same width it increased error by 3.8%. On a held-out Gaussian mixture, simply predicting no change beat both models.

The most useful comparison was also the cheapest to understand: an exact Brownian hit probability and a rescaled deterministic angle gave **identical forecasts**. Simulating extra hits did not establish a reproducible advantage.

[Methods and derivations](METHODS.md) · [Original brief](https://github.com/rbajaj5/assured-autonomy-rag/blob/c4ca4fdbf014a1ab431a6edcab1b2aef91d78214/docs/harmonic_measure_gpu_prompt.md) · [Design before training](PROTOCOL.md) · [Per-seed errors](results/seed_mae.csv) · [All paired contrasts](results/paired.csv)

![Paired changes in next-gain forecast error by task and width](results/forecast.png)

## What the meter had to predict

At checkpoint $t$, fit a linear probe to the bottleneck and measure its accuracy $A_t$ on independent outcome examples. The forecast target is $100(A_{t+10}-A_t)/10$ in percentage points per optimizer update. The diagnostic gets separate calibration labels, **never** $A_t$. This tests whether it can predict what happens next, not whether it can describe training so far.

We trained one forecaster per feature set and width on development runs of moons and circles, then froze it. Each test row below uses 64 new seeds. The mixture task was absent from development. The strong baseline includes progress, learning rate, train and validation losses, gradients, margins, linear probes, present and historical CCA, CKA, covariance summaries and gate geometry. Full adds the analytical hit probe, Cauchy KL, Fisher-Rao speed and change in sign probability.

| Task | Width | No change MAE | Strong MAE | Full MAE | Strong minus full, 95% interval |
|---|---:|---:|---:|---:|---:|
| Moons | 2 | 0.12213 | 0.10825 | 0.11232 | −0.00408 [−0.00702, −0.00107] |
| Circles | 2 | 0.20658 | 0.17172 | 0.16621 | +0.00552 [+0.00152, +0.00951] |
| Mixture (transfer) | 2 | 0.14404 | 0.18477 | 0.18198 | +0.00279 [−0.00227, +0.00798] |
| Moons | 8 | 0.06969 | 0.06671 | 0.06585 | +0.00086 [+0.00022, +0.00144] |
| Circles | 8 | 0.02275 | 0.03667 | 0.03631 | +0.00036 [−0.00026, +0.00096] |
| Mixture (transfer) | 8 | 0.03612 | 0.06835 | 0.06932 | −0.00097 [−0.00175, −0.00019] |

Lower MAE is better. **Positive differences favor the meter.** Each interval resamples paired whole test trajectories 4,000 times, conditional on the fitted forecasters. These are pointwise, not multiplicity-adjusted, and do not cover uncertainty from refitting on new development runs. The [screening rule](PROTOCOL.md) required positive lower bounds on all three width-2 tasks. It failed. MNIST, Fashion-MNIST, CIFAR-10 and transformer runs were not started.

## Which part helped?

* **Motion, not necessarily the hit probe.** On width-2 circles, adding the three motion features alone reached MAE 0.16549, versus 0.16621 with the hit probe too. Fisher-Rao speed alone improved the strong baseline by 0.00428 [0.00213, 0.00643]. Its mixture gain changed from +0.00881 at width 2 to −0.00159 at width 8.
* **Angle control.** The full analytical and angular versions tied on every seed. Their standardized probe inputs differ only by floating-point rounding. This says nothing about whether a nonlinear transformation can help relative to *raw* features.
* **Sampling looked promising once.** On the width-2 mixture, replacing exact probabilities with 32-hit frequencies improved over full by 0.01191 [0.00766, 0.01640]. Even so, MAE 0.17006 was worse than 0.14404 for no change.

### A fresh test of sampling

After seeing that result, we wrote a [follow-up protocol](FOLLOWUP.md), refit on fresh development runs, and evaluated fresh test runs (320 additional trajectories). The mixture family was now known. On the mixture, relative to exact probabilities:

| Replacement | MAE reduction [95% interval] |
|---|---:|
| 32 binomial hits | +0.00052 [−0.00048, +0.00145] |
| 32 explicit normal-ratio hits | −0.00140 [−0.00220, −0.00065] |
| Deterministic fit-side noise penalty | −0.00307 [−0.00406, −0.00203] |

The two samplers have the same conditional law, not the same draws. Each has its own fitted forecast. The opposing estimates do not show that one sampler is intrinsically better. Binomial MAE was 0.22437 versus 0.17079 for no change. [Follow-up contrasts](results/extension/paired.csv) · [Follow-up errors](results/extension/mae.csv)

## Motion without learning

![Probe trajectories, including controls](results/curves.png)

On width-2 moons, the mean reference accuracy rose from 78.0% to 93.0%. Permuting training labels instead took it to 76.4%, but mean geometric speed was still 0.02050 versus 0.02585 in normal runs. Shuffling the diagnostic labels left the true trajectory unchanged and reduced final hit-probe calibration accuracy to 50.0%. Frozen networks had exactly zero motion and zero next gain, yet the fitted full forecast still made errors.

A stronger counterexample needs **no training**. Multiply the bottleneck by three and divide the next layer's weights by three. Comparing the two descriptions of the same network produced median KL **0.451 nats** across the ordinary primary checkpoints. Maximum absolute logit and hit-probability discrepancies were 0.000012 and 0.000038 or less. The movement was in coordinates, not predictive ability.

For runtime assurance, consider stopping when predicted gain is nonpositive. On width-2 circles the meter would stop at 26.14% of checkpoints, including **5.26% of all decisions** where the next gain was positive. The baseline figures were 24.15% and 4.97%. These are [one-step counterfactuals](results/stopping.csv), not a rollout. Neither a safety threshold nor a stopping policy is validated.

## Cost of the extra measurement

![Incremental compute time versus forecast error, two-dimensional bottleneck](results/frontier.png)

With boundary coordinates already available, the width-2 median incremental cost per seed per checkpoint was **19.8 µs** for motion only, **32.3 µs** for full with angles, **35.3 µs** for full with analytical probabilities and **216.0 µs** for full with 32 sampled hits. Each timing divides synchronized wall time by a batch of 64; these are not single-request latencies. The frontier compares add-ons to the strong baseline, not the standalone no-change forecast. It uses point estimates, not tests of dominance. [Raw timings](results/timings.csv) · [Both widths](results/frontier.csv)

## Reproduce

From a Git checkout, in `case_studies/harmonic_measure`, use Python 3.11+ with NumPy, PyTorch and Matplotlib. No external data or model services. For the full run use CUDA-enabled PyTorch and `nvidia-smi`. Select idle GPUs with `CUDA_VISIBLE_DEVICES` as needed.

```sh
python -m unittest -v test_meter  # check saved artifacts and formulas on CPU
python run.py smoke              # abbreviated CPU sweep in smoke/
python reproduce.py              # fresh GPU study in cache/replica/
python reproduce.py --resume     # restart there, checking completed blocks
```

The wrapper runs the primary experiment, follow-up, benchmark, figures and tests without overwriting this report's inputs. See [methods](METHODS.md#execution-record) for versions, hash checks and what counts as a checkpoint. On the same machine a second full execution reproduced 33 scientific CSV/JSON files byte for byte. That checks repeatability, not generalization.

## Evidence ledger

| Claim | Verdict | Decisive check |
|---|---|---|
| The sampler implements the specified harmonic measure | Supported for tested starts | [Conditional CDF, tails, bridge checks](results/brownian.json) |
| The geometry changes | Supported, coordinate-dependent | Rescaling changes KL with fixed function |
| The transformed features carry decodable class information | Supported on these tasks | True versus shuffled calibration labels; even random features can decode labels |
| The meter reliably predicts the next improvement beyond baselines | Not established | Mixed paired errors, exact angular tie, weak transfer and failed sampling replication |
