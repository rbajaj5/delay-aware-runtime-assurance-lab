# Locked comparison before training

[Research brief, c4ca4fd](https://github.com/rbajaj5/assured-autonomy-rag/blob/c4ca4fdbf014a1ab431a6edcab1b2aef91d78214/docs/harmonic_measure_gpu_prompt.md).
Local design record, not an externally timestamped preregistration.

* Train separate, vectorized MLPs. For each task and bottleneck width (2, 8)
  use 64 development seeds on moons and circles, then 64 fresh seeds per
  task on moons, circles and XOR Gaussian mixtures. Additional paired controls
  on moons: frozen, permuted training targets, shuffled diagnostic labels.
  Keep the reference probe target fixed across diagnostic shuffles.
* Each run has independent train / probe-fit / calibration / outcome examples
  (256 / 128 / 128 / 256). The outcome split is for the forecast target only:
  development validation trajectories first, then independent test trajectories.
  Same cases and gate indices at every checkpoint. No classifier selection.
* Fixed regularized least squares with intercept, standardized columns,
  penalty 0.01 times sample count. Primary target: next change in reference
  accuracy per optimizer update. Report MAE in percentage points per step.
  Sample every 10 steps from 0 through 120; predict at 10 through 110.
* Freeze one standardized ridge forecast per width and feature set on both
  development tasks, penalty 0.01 times row count. No test-driven tuning.
  Main comparison: strong baseline vs baseline plus exact hit probe and
  geometric motion. Contrast angular and finite-hit alternatives. Baseline
  minus augmented MAE is positive for improvement. Bootstrap independent
  whole seed trajectories (paired, 4,000 resamples, 95% percentile).
  Report tasks and widths separately; no checkpoint-level significance tests.
* Exploratory stopping proxy: sign of predicted next gain. No safety guarantee.
  Escalate to image/transformer screening only if the combined forecast improves
  both in-domain tasks and the transfer task at width 2 with intervals above zero.
  A tie with deterministic features is not evidence for stochastic computation.
* All times and hardware are machine-dependent. Keep raw state and telemetry
  scratch out of Git. Resume validated task/width/arm blocks; no partial-block
  claims. A retry recomputes an interrupted block.
