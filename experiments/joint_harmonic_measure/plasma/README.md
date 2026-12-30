# Can a delayed plasma monitor warn in time?

**Yes, relative to a matched delay-blind monitor. No, relative to the best simple alternative we tried.** With partly shared alarm noise, using the age of a report raised timely warnings from **34.4% to 39.1%**. A fixed four-tick numerical forecast reached **68.1%**. These are synthetic warnings of an electric-field threshold crossing, not predictions of when a plasma first becomes unstable.

[![Watch: electron trajectories, delayed packets and 32 alarms](results/poster.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/plasma/results/plasma.mp4)

[Watch the narrated film (1:42)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/experiments/joint_harmonic_measure/plasma/results/plasma.mp4) · [Captions](results/plasma.srt) · [Selected monitors](results/selected.csv) · [Matched differences](results/contrasts.csv) · [Noise sweep](results/sweep.csv) · [Previous queue study](../CORRELATION.md)

## What happened on the GPU?

A periodic one-dimensional plasma contains two cold electron beams moving in opposite directions. We simulated their motion and electric field on an RTX 5070 Ti Laptop GPU. The monitor receives one noisy scalar measurement through a shared FIFO queue, not the simulated particles or the future field. The added noise affects only the 32 threshold comparisons.

We counted a warning as timely if the first alarm arrived **at least four sample ticks before** the first crossing of 0.12 by the fundamental mode amplitude. A tick is 0.5 inverse electron plasma frequencies in normalized time. False alarms are runs with any alert but no crossing by tick 80. In 4,096 new test runs there were **2,077 crossings and 2,019 non-events**. The first two columns below have different denominators.

| Input and detector | Timely warnings | False alarms | Mean lead, normalized |
|---|---:|---:|---:|
| Smoothed, delay blind; votes, correlation .5 | 34.4% | 4.77% | 1.426 |
| Age adjusted; votes, correlation .5 | **39.1%** | **3.56%** | **1.568** |
| Age adjusted; independent votes | 52.4% | 5.72% | 1.964 |
| Age adjusted; identical noise | 20.1% | 0.80% | 1.000 |
| Age adjusted; fixed switch, no noise | 13.3% | 0.00% | 0.824 |
| Smoothed, delay blind; numerical | 52.1% | 5.55% | 1.982 |
| Age adjusted; numerical | 55.0% | 5.45% | 1.994 |
| Latest raw packet; numerical | 65.3% | 6.84% | 2.652 |
| Fixed four-tick forecast; numerical | **68.1%** | 5.94% | 2.816 |
| Smoothed, immediate delivery; numerical | 97.9% | 5.60% | 3.229 |

Lead averages **all event runs**, including zero for absent or late warnings, capped at 12 ticks (6 normalized units). For votes at correlation .5, age adjustment gained **4.69 percentage points** in timely warnings (paired 95% interval +3.54 to +5.87) and **0.142** in mean lead (+0.106 to +0.178). With numerical scores, timely warnings improved by 2.84 points but the mean lead difference was inconclusive (+0.012, -0.051 to +0.073). We cannot conclude the timestamp rule uniformly warns earlier. It missed the four-tick target in 60.9% of event runs at .5 correlation.

**A failed first design.** The [pilot](results/pilot/selected.csv) extrapolated the latest reading exponentially from a six-sample log slope. This amplified spikes. At correlation .5 no positive noise level in the pilot could produce a non-silent vote rule within the development budget. We kept that result, changed the prediction rule, and evaluated the new comparison on **disjoint test seeds** with fresh telemetry. Replaying the pilot numerical predictor on those new seeds yielded just 14.5% timely. This is exploratory work, not a preregistered test.

## Is that stochastic resonance?

For the age-adjusted input at correlation .5, the switch-only timely rate rose from 13.3% without noise to 39.1% at SD .010, then fell to 15.7% at .030. At .060 and .090 even unanimity produced too many false alarms in development, so calibration disabled the detector. Those zeroes are a policy effect, not a physical disappearance of the signal.

We also [removed the decision cutoff](results/ranking.csv). At each event's warning deadline, use only the last delivered report; give non-events the same deadline distribution by cycling through them in seed order. AUC measures how often the event score outranks a non-event, giving ties half credit. With correlation .5 this **snapshot AUC** rose from .562 without noise to .800 at SD .020, then fell to .632 at .090. The numerical estimate scored .970. The maximum-over-time score uses a longer observation window for non-events; its AUC is a separate alarm-policy diagnostic. Neither AUC chose the deployed cutoff. The best tested SD is descriptive, not universal.

This is consistent with [Stocks' threshold-array form of stochastic resonance](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.63.041114). It is not the periodic forcing mechanism in [Benzi, Parisi, Sutera and Vulpiani](https://epubs.siam.org/doi/abs/10.1137/0143037). Noise can help recover distinctions lost by a fixed switch, not information missing from a stale report. **No noise was injected into the plasma.**

## Did extra false alarms buy the gain?

The main comparison allowed each monitor to tune on 1,024 development runs, targeting at most 5% episode-level false alarms there. The test rates need not equal 5%. Two checks separate that calibration from the clock effect:

- [Same hardware and cutoff](results/same_cut.csv): SD .010, correlation .5, two of 32 votes. Age adjustment improved timely warnings from 26.0% to 39.1% but raised false alarms from 1.02% to 3.56%. The main delay-blind arm instead selected SD .015 and four votes.
- [Equal false alarms](results/equal_fpr.csv): at exactly 5% on the **test** ROC, with SD .010 and correlation .5, blind voting scored 34.4% and age-adjusted voting 43.5%. Numerical scores reached 53.0% age-adjusted and 66.8% fixed. This retrospective interpolation uses one randomized threshold tie per run, **not** a deployable calibration. [Intervals](results/equal_contrasts.csv) condition on the fitted test operating points and resample event runs only.

A plausible reason for the fixed forecast's advantage is that it extrapolates even a prompt packet, compensating for smoothing lag and the requested advance warning. Age adjustment only compensates for waiting. This explanation needs a separate horizon-by-delay study. The practical question is whether to keep the numerical trend and combine a forecast horizon with packet age, not how to add more copies of the same alarm.

## Reproduce and audit

From this folder with Python 3.12, CUDA PyTorch and NumPy:

```sh
python beams.py --pilot
python monitor.py --pilot
python beams.py
python monitor.py
python compare_budget.py
python -m unittest test_plasma
python film.py
python film.py --render --nvenc
```

The first two commands regenerate the historical pilot, not required to run the revised comparison. The simulation and monitor use CUDA; the tests run on CPU against saved arrays. Film rendering needs Matplotlib, Pillow, OpenCV and FFmpeg. Omit `--nvenc` for software encoding. On a clean checkout [film.py](film.py) reuses the published synthetic narration and writes `../cache/plasma.mp4`. The individual synthetic voice takes were trimmed and joined; the captions transcribe the final narration.

- **Physics.** [beams.py](beams.py) uses 2,048 particles, a 64-cell periodic box of length 2π, immobile neutralizing ions, cloud-in-cell deposition/interpolation, Fourier Poisson solve with zero mean and Nyquist modes removed, and velocity Verlet with step .05. Particle acceleration is minus the electric field. Sample every ten steps; amplitude is twice the absolute first Fourier coefficient. Each equally spaced beam gets the same displacement ε sin(x + φ), ε log-uniform from .002 to .04, φ uniform over a period. Choose the drift magnitude uniformly in [.36,.94] or [1.06,1.38] with equal probability. This constructed population is not a real-world prevalence estimate.
- **Numerical check.** For equal cold beams, total plasma frequency 1 and fundamental wave number 1, the [linear dispersion relation](https://henry2004y.github.io/KeyNotes/contents/stability.html) is 1 = 0.5/(ω−v)² + 0.5/(ω+v)². At v² = 3/8 the growing root has rate √(1/8) = .35355. Fitting log amplitude at times 12 through 22 for displacement .0001 gave .35306 and .35336 after doubling grid and particle count and halving the step. The first 64 test runs had zero label changes on refinement; 37 crossed in both, mean absolute shift .081 ticks. Maximum relative energy drift was .38%. See [physics metadata](results/physics.json) and [fields and parameters](results/fields.npz).
- **Channel.** [monitor.py](monitor.py) adds independent Gaussian measurement error of SD .007 at each acquisition and clips negative readings to zero. All alarms share that reading and the same queue. Service takes 0, 1 or 5 ticks with probabilities .55, .35 and .10. Departure is max(acquisition, previous departure) + service. Mean packet delay was 4.67 ticks, 95th percentile 15. Only the latest of simultaneous arrivals can trigger; no new votes while waiting. Delay estimates use timestamps, not hidden future service times.
- **Scoring.** Average the last six samples (available prefix at startup). Add the nonnegative least-squares slope times min(age, 4) for age adjustment, zero for the matched blind comparator, or four times the slope for fixed prediction. Slope is zero until six samples arrive. Each vote compares the estimate plus SD × (√ρ Z + √(1−ρ) Zi) with .060, using independent standard normal draws except for the common Z. Rho measures **added noise** correlation, not binary agreement. Draws are fresh across samples and shared across matched arms. Six noise trials per run; the same physical trace is never counted as six independent episodes.
- **Selection.** Set the minimum integer count, or numerical cutoff just above the development negative order statistic, meeting the budget. Count 33 disables an infeasible detector. Choose positive SD by development timely rate, then capped lead, then smallest SD. The zero-noise bit is separate. [Pointwise intervals](results/contrasts.csv) resample whole matched test runs 3,000 times conditional on selection, with no multiplicity correction. [Paired arrays](results/paired.npz) include first-trial alarm ticks (81 = none) and per-run averages in order: timely, capped lead, any alarm, before crossing, more than 12 ticks early. Use the event mask for all but false alarms. [Run metadata](results/run.json) includes seeds and GPU usage.
- **Film.** [Replay](results/replay.npz) shows test index 3333, selected by median crossing tick before examining alarm outcomes. [compare_budget.py](compare_budget.py) verifies its field trace and saves every fourth particle for 441 integration frames. The vote close-up uses a common SD .010 for all three correlations, including superseded packets marked on screen. The aggregate bars use individually tuned rules.

This is a monitor-only runtime assurance experiment. It does not model tokamak disruptions, demonstrate mitigation, or certify a controller. A warning can be very early for unrelated reasons; we cap lead and report the fraction beyond the cap in the CSV. The next test should require sustained evidence and budget the time needed to act.
