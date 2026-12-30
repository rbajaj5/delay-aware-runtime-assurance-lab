# Does correcting for repeated use of observations help dispatch?

Exploratory test, not a seminar report. [Follow-up: switching policies](QUEUE_SWITCH.md). Source: [Cheng et al.,
arXiv:2612.32051v1, section 3.2, equations 5-12](https://arxiv.org/abs/2612.32051v1).
The preprint was public on 19 December 2026. "Messages" here are numerical
updates to estimates, not conversations between agents.

## Paired replay

[Script](amp_pilot.py) and [per-seed results](amp_pilot.json). From this
directory, run `python amp_pilot.py --device cuda` to regenerate, then
`python amp_pilot.py --device cpu` to compare with the saved GPU run.
Requires the [original study](README.md) and its saved scores. Both
versions reuse its guard, ATIF calibration counts, mask, seed list and
check budget. No agent gets permission based solely on an estimate.

| Condition | Adapted AMP | No reaction | Original logistic CP | Oldest first |
|---|---:|---:|---:|---:|
| Normal reporting | 43.07 | 43.07 | 43.07 | 43.07 |
| Independent drops | 42.96 | 42.97 | 42.97 | 42.91 |
| Outage | 41.21 | 41.25 | 41.38 | 40.65 |
| Outage, reversed speeds | 39.71 | 39.64 | 38.84 | 40.55 |
| Outage, independent durations | 39.50 | 39.51 | 38.99 | 39.81 |
| Outage, no independent check | 33.62 | 33.62 | 33.62 | 33.62 |

Means are jobs completed out of 48 by tick 48 on 512 shared schedules.
Each main outage consumed 15 checks per policy. The two new variants
each recorded zero conflicting grants across all six conditions under
the same serialized, fresh-check assumptions. Scalar playback verified
all 6,144 new runs; CPU recomputation matched CUDA quantized scores and
all episode results.

On outages the paired AMP minus no-reaction difference was -0.035 jobs
(95% descriptive paired bootstrap interval -0.100 to +0.029; 4,000
resamples, seed 109). No clear gain from the correction here. AMP minus
original CP was -0.172 (-0.258 to -0.090). Under reversal the latter
contrast changed sign, but oldest first beat both. Differences are
conditional on one mask and fixed settings; no multiplicity correction.
The preserved exclusive access comes from the guard, not from AMP.

## What was transferred

Use an order-three unit superdiagonal rank-3 core. For each mode, contract
the observation against both complementary iterates. Subtract the
previous iterate times the mixed-time Onsager reaction, or omit just
that term for the control. Use the Gaussian shrinker B (I + K)^(-1).
Both arms use six synchronous steps, eight identical paired random starts
(seed 7) and an assumed effective variance of 4. Average the sigmoid of
the reconstructed entry over starts. No selection on test performance.

This is a heuristic application: the paper's fully observed Gaussian
tensor is replaced with a 4 x 8 x 8 array of add-one smoothed completion
logits clipped to [-4,4]. Missing and unsupported cells get neutral
logit zero, not an observed vacancy. The mask is applied before inference.
The table is tiny, structurally incomplete and correlated; multiple cells
reuse the same jobs. The paper's asymptotic result does not apply.
On 19 withheld supported cells, mean absolute error after six steps
was 0.290 with the reaction and 0.227 without, versus 0.044 for the
original masked CP fit. Neither this pilot nor that comparison tests
the validity of the authors' theorem.
