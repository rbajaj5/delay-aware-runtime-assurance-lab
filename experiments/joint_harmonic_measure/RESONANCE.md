# Can noise reveal an impending deadline miss?

**A little noise helped a bank of identical switches. It did not improve on keeping the forecast itself.** On 8,192 independent check queues, the expected share finishing late was 23.78% with a restricted binary alarm, 21.86% with 32 noisy votes, and 21.88% with the numerical forecast. The original unrestricted policy missed 21.18% but raised more false alarms.

[![Critical paths, release control and stochastic resonance](results/critical_path_preview.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/results/critical_path.mp4)

[Download the narrated MP4 (6:32)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/results/critical_path.mp4) · **Skip to 4:00** · [Captions](results/critical_path.srt) · [Noise sweep](results/resonance.csv) · [Paired records](results/resonance_pairs.csv) · [Independent check](results/resonance_check.csv) · [Shared telemetry](CORRELATION.md)

**At 5:10: what if the noise is shared too?** On 8,192 different test queues, the 32 alarms used a single partly stale report. With the same calibration target, 24.36% finished late without added noise, 22.49% at noise correlation 0.50 and 25.17% at correlation 1. The improvement in ranking close calls at 0.50 was uncertain. [See the correlation sweep and four-report comparison](CORRELATION.md).

## What is the weak signal?

The [earlier monitor](POLICY.md) compares a forecast with a deadline. Keep its 512 jobs, 512 servers, 10% independent redraws, 50% update visibility, one-unit review, two-unit additional hold and deadline of 2,020. Let **margin = forecast + review − deadline**. A positive margin triggers the original monitor. A positive **label** means the true unmodified order would finish late after review, before any hold. The label never enters the test-time decision.

For example, two forecasts in the film are 4.00 and 1.02 time units early, including review. A binary alarm is off for both. Add independent, zero-mean Gaussian noise with standard deviation 2 to each of 32 copies of each margin. The closer margin crosses zero more often. The film shows the saved counts for the examples nearest −4 and −1, not the identities of the individual switches. Noise never changes a job's service time or the choice between orders after a hold.

For fixed margin m, the number of votes is binomial with 32 trials and crossing probability Φ(m / σ) for positive σ. At zero noise every copy agrees. With very large noise the crossing probability approaches one half for either margin. In between, a vote count can distinguish margins that a single threshold maps to the same bit. **This requires access before thresholding.** Adding randomness after receiving a bit cannot recover the discarded margin.

This is a static, aperiodic threshold-array test in the spirit of [Stocks (2000)](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.84.2310) and [fixed-detector analysis](https://digitalcommons.uri.edu/ele_facpubs/1324/). We tested for a peak at intermediate noise, not periodic synchronization, physical resonance or [blackness of the noise](PASSAGE.md#blackness-of-the-noise). No new information is added to the full forecast.

## Does the detector improve?

On 2,048 previous queues, choose noise SD by highest ranking accuracy in the weak band (absolute margin at most five). Lock the result, **SD 2**, before generating 4,096 test queues. Of those, 810 fall in this band and 368 of the 810 would be late. The detector never receives a weak-band flag. AUC is the probability of ranking a late case above an on-time one, with half credit for ties. Chance is 0.5.

| Score | Weak-band AUC | All-queue AUC |
|---|---:|---:|
| Binary alarm, no noise | 0.596 | 0.824 |
| One noisy alarm, SD 2 | 0.585 | 0.822 |
| 32 votes, SD 2 | 0.635 | 0.872 |
| 32 votes, SD 64 | 0.527 | 0.825 |
| Numerical forecast | 0.636 | 0.916 |
| 32 fixed offset thresholds | 0.636 | 0.878 |

The weak-band gain over the noiseless bit was **+0.039** (paired 95% interval +0.020 to +0.058). Against the numerical forecast it was −0.002 (−0.005 to +0.002). The curve peaks at different noise scales for different objectives. We did not select a new setting on the test set. The deterministic control uses 32 evenly spaced bin midpoints from −5 to +5 and counts thresholds crossed. It recovers similar detail without random draws.

## Does it change actual releases?

To compare alarm budgets, calibrate each score separately on the old queues for a 10% false-positive rate, randomizing at tied scores. Apply the frozen thresholds to the new queues. **The target is not a guarantee:** the observed test rates differ. The unmodified controller is reported separately. When triggered, pay the hold cost and choose the faster forecast as in the original study. All jobs run. No additional simulation cost is charged for generating votes, an assumption favorable to the noisy policy.

| 4,096 test queues | Impending misses detected | False alarms | Batches late after action |
|---|---:|---:|---:|
| Budgeted binary alarm | 62.80% | 10.51% | 21.98% |
| Budgeted noisy votes | 71.72% | 9.88% | 20.16% |
| Budgeted numerical forecast | 71.16% | 9.87% | 20.29% |
| Original controller, no budget | 78.04% | 13.14% | 19.19% |

At **exactly 10% false positives** by descriptive, interpolated test ROC, the first three detect 59.37%, 71.98% and 71.67% respectively. These are not the deployed cutoffs. For the budgeted binary alarm the only way to lower false alarms is to discard some positive alarms at random. This is a restrictive baseline. Under the original unbudgeted rule, replacing the trigger with a strict noisy majority gave 19.25% late, versus 19.19% without noise.

## Did it replicate?

We kept the settings, generated 8,192 additional queues with disjoint random streams, and integrated the binomial vote counts and tie probabilities exactly conditional on each forecast. This removes vote sampling error, not queue uncertainty. This second test was added after observing a small apparent advantage over the numerical forecast.

| Independent check | Detection | False alarms | Late after action | Jobs per 1,000 units |
|---|---:|---:|---:|---:|
| Budgeted binary | 60.10% | 10.56% | 23.78% | 254.83 |
| Budgeted votes | 69.42% | 9.89% | 21.86% | 254.92 |
| Budgeted numerical | 69.43% | 9.70% | 21.88% | 254.92 |
| Budgeted fixed offsets | 69.39% | 9.64% | 21.85% | 254.92 |
| Strict noisy majority | 74.62% | 13.10% | 21.19% | 254.96 |
| Original controller | 74.79% | 13.14% | 21.18% | 254.96 |

Votes minus numerical forecast: **−0.011 percentage points** late (95% interval −0.069 to +0.047). Against the budgeted bit: **−1.916 points** (−2.158 to −1.649). There is no clear advantage over the numerical forecast. The original controller's higher false-alarm rate bought more opportunities to replan. Do not inject noise into that controller on this evidence.

## Reproduce

Use the [policy study environment](POLICY.md#evidence-and-reproduction), CUDA and SciPy for the independent rank test. Run in this directory in a scratch checkout. The first two commands regenerate their own result files; neither changes the earlier queues.

```sh
python resonance.py
python resonance_check.py
python -m unittest test_resonance test_policy test_passage test_joint
python critical_path_film.py
python critical_path_film.py --render --nvenc
```

[First run](results/resonance_run.json) · [Independent run](results/resonance_check.json) · [Simulation](resonance.py) · [Exact check](resonance_check.py) · [Tests](test_resonance.py)

The sweep uses 16 repeated noise trials per queue, with shared Gaussian samples across SDs and shared tie uniforms across rules. The paired CSV contains the SD 2 vote counts, numbers of holds and late finishes out of 16 per budgeted policy, and both order forecasts and potential finishes before costs. Fractional miss counts in the summary average over trials. The check CSV reports conditional expectations. Throughput divides total jobs by total elapsed simulated time (expected time in the exact check). The 3,000 paired percentile bootstrap draws resample queues, retaining votes together, stratifying by label for AUC and conditional rates. Intervals are pointwise and conditional on calibration. The study tests a synthetic pre-release decision, not live sensors or a safety guarantee.
