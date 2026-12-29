# One more check: swarm runtime assurance

[![One more check: watch the narrated swarm replay](one-more-check.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/swarm_rta/one-more-check.mp4)

**[Watch the narrated GPU study · 3:11](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/swarm_rta/one-more-check.mp4)** · [Captions](one-more-check.srt) · [All Hasse edges](edges.csv) · [Sensitivity results](nodes.csv) · [Risk and reward](frontier.csv)

At **0:55** read the Hasse diagram, **1:17** compare two flights, **2:01**
change a single data record and **2:34** compare policies at equal risk.

**Adding a check changes a controller, not just a risk score.** Under one
stress condition the identity check prevented 17 failures but introduced one.
That distinction is invisible if we report only the difference in totals.

Synthetic ring-constrained point masses, not a 6-DoF flight model or hardware
validation. A failure means that a sampled pair came closer than 1 m, not
that the aircraft crashed. This is an exploratory extension of the
[earlier queue study](../fleet_transfer/README.md), not a registered result.

## One Hasse edge

Each bit enables a monitor. In order: **S** checks the feedback spectrum,
**C** forecasts from the current state, **Q** forecasts after propagating the
pending commands, and **I** checks slot identity. One alarm switches the whole
swarm to a fallback. There are 16 subsets, 32 upward one-bit edges and five
ranks. Set inclusion does **not** define a risk ordering.

The film follows **0110 to 0111**. Both use C and Q. Only the second checks I.
Here the strong links alternate, the displacement inputs shift by one slot,
and external forcing is doubled. Compare the same 256 seeds in each row.

| Command lag | Failures with 0110 | Failures with 0111 | Rescued | Newly failed |
|---|---:|---:|---:|---:|
| 0.0 s | 0 | 0 | 0 | 0 |
| 0.1 s | 0 | 0 | 0 | 0 |
| 0.2 s | 1 | 0 | 1 | 0 |
| 0.4 s | 22 | 6 | 17 | 1 |
| 0.8 s | 215 | 216 | 0 | 1 |

The 0.8 s difference rests on **one** changed trial. It is not evidence
of a reliable increase in population risk. These cells were selected after
inspection. Across 2,560 edge/condition combinations per forcing level, the
ordinary sweep had 606 decreases, 1,954 ties and no increases in failure
count. With double forcing there were 736 decreases, 1,784 ties and 40
increases. These are correlated comparisons, not independent replications.

The replay uses the first rescued 0.4 s seed (71016, minimum separation
0.986 vs 1.020 m) and the sole newly failing seed (71095, 1.033 vs 0.956 m).
[All discordant trajectories](edge_clips.npz) include both arms of all
19 discordant pairs at 0.4 and 0.8 s. Rendered positions are logged samples,
shown in slow motion. The chord bar magnifies pair distances; icons are not
to physical scale. Decisions refer to the start of tick t, positions to its end.

## Smooth sensitivity

There are two graphs. For a real statistic f and undirected graph distance d,
we calculated the exact finite [Nissim, Raskhodnikova and Smith](https://people.csail.mit.edu/asmith/PS/stoc321-nissim.pdf)
envelope:

$$
L(x)=\max_{d(x,y)=1}|f(x)-f(y)|,\qquad
S_\beta(x)=\max_y e^{-\beta d(x,y)} L(y).
$$

* **Policy neighbors:** flip one bit in either direction. The statistic is
  the observed violation fraction at one fixed condition. Hamming distance
  is shortest-path distance. This is a robustness diagnostic, not privacy.
* **Dataset neighbors:** hold the controller fixed. Replace one binary
  episode outcome out of 256. The failure count k then moves at most one
  step. The raw rate has constant local and smooth sensitivity 1/256.
  For the illustrative score f(k) = -ln((k+1)/258), add-one smoothing
  avoids the singularity at zero. This smoothing is separate from the
  distance discount in the envelope.

At six failures, the largest adjacent change is ln(7/6) = 0.154.
At beta = 0.10 the smooth bound is 0.420, attained at count one:
exp(-0.5) ln(2). At 22 failures it is 0.085. **Fewer failures can make the
log score more sensitive to the data.** The envelope is not a confidence
interval, a probability of harm, or a private release. [All 257 counts](count_curve.csv)
and [all 16 policies](nodes.csv) include maximizers for beta 0.10, 0.25,
0.50 and 1.00. Preserve leading zeros when importing the bit strings.

## Two branches at matched risk

[Calculation](frontier.py) · [Mixtures and weights](frontier.csv).
For the main sweep only, weight the 80 conditions equally. Risk is the
fraction of runs crossing the separation threshold. Reward is the fraction
of decisions retaining primary control. Penalty is the share of drone-ticks
more than 0.45 m from the assigned unwrapped slot. Net score is reward
minus a chosen multiple of penalty. Retaining primary control is a preference,
not evidence of better tracking, profit or safety.

A lottery selects **one of the 16 policies before a run**. Expected risk
and score are therefore linear. At any attainable exact risk the best and
worst scores are found by enumerating single policies and two-policy
mixtures: there are only two equality constraints (mass and risk). At 20%
risk and unit penalty, the best score is **0.633** (46.87% 0010, rest 0100);
the worst is **0.478** (34.63% 1000, rest 1111). Other scores are possible
between them. Only the nondominated upper boundary is efficient. This is
not a mean-variance model and the lower curve is not a second optimum for
the same maximization. Changing penalty weight from 0.5 to 1 to 2 changes
the unconstrained best policy from 0000 to 0001 to 0100. This retrospective
exercise does not authorize any level of risk.

## Which checks mattered?

[Main results](summary.csv) · [Follow-ups](challenge.npz) · [Exterior products](exterior.csv)

* **Layout:** following [Lurie's space-time materials question](https://users.wpi.edu/~sweekes/KL/coefficts.pdf),
  fix the amount of strong coupling and rearrange it. Without supervision
  or injected fault, at 0.2 s lag, a fixed block had 256/256 violations,
  alternating links 162, forward motion 158 and reverse motion 67.
  The two traveling layouts have identical instantaneous spectra but
  different histories relative to the moving gust. This is a discrete
  analogy, not a G-closure characterization.
* **Spectrum:** [Charles H. Martin's training diagnostics](https://calculatedcontent.com/2025/12/13/ww-pgd-projected-gradient-descent-optimizer/)
  inspired checking the largest singular value of the actual controller,
  not neural weights. In a fixed block with a local gain fault and 0.2 s lag,
  spectral-only had 3 failures vs 256 for the Frobenius-norm check at
  the same 1.25 ratio. A max-entry alarm and a lower Frobenius threshold
  (1.10) matched spectral-only failure totals across the main grid.
  No unique spectral advantage is established.
* **Exterior products:** [Bajaj's 2016 log-determinant project](https://web.mit.edu/18.338/www/projects/bajaj_report.pdf)
  motivates distinguishing absolute volume from orientation. For this
  real nonsingular matrix, log |det W| = sum log singular values, and
  maximal two-area stretch is the product of the largest two. Both are
  unchanged by column permutations. A 24-cycle flips orientation, but
  its square does not. In the forward layout at 0.2 s delay the sign alarm
  had 0/256 violations for a one-slot shift but 256/256 for a two-slot shift.
  The direct slot check had zero for both. No Wigner or zeta asymptotics
  are assumed.
* **Queue:** with the intact fixed block at 0.4 s delay, current-only failed
  on 253/256 vs 0/256 with Q. Across all 20,480 main cases per policy,
  Q failed twice; Q+I, all four, and always-backup had none. They used
  fallback for 39.6%, 43.5%, 54.6% and 100% of submissions respectively.
  Always-backup tracked better on average. Under doubled disturbances,
  all four failed on 3,585 cases and always-backup on 3,440. The fallback
  is not a certificate of invariance.

## Follow-up: what can a dashboard forget?

The [paired telemetry audit](telemetry/README.md) finds six schedules where
both added checks were needed. All six pairwise tables together only narrow
that count to **0 through 8**. See the exact witnesses, an offline privacy
experiment and a contrasting case where two counts plus a queue suffice.

## Reproduction

Python 3.12, NumPy and CUDA PyTorch. Run from this directory. The main
sweep ran on an RTX 5070 Ti Laptop GPU, 368,640 trajectories in 4.67 s
including operator preparation and data retrieval, excluding disk writes.
That is batch throughput, not a live deadline measurement. See
[settings](settings.json) and [simulation and analysis details](METHODS.md).

```sh
python run.py --device cuda --check
python run.py --device cpu --check
python -m unittest test_swarm -v
```

To regenerate, run `python run.py` without --check, then
`python challenge.py`, `python edge_replay.py`, `python sensitivity.py`,
`python exterior.py`, `python frontier.py`, and `python privacy.py`.
[Movie](movie.py) uses the [shared lab renderer and local Kokoro assets](../coding_agent_claims/README.md#rebuild-the-video).
Run `python movie.py --voice PATH_TO_KOKORO_ASSETS`, then
`python movie.py --preview` and `python movie.py --render`. Narrated H.264
1080p, 24 fps with 25 caption cues. CPU render and mux took 38.71 s,
excluding speech generation. No external flight data or private records.
