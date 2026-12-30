# From first passage to a forecast

[Results](README.md) · [Design record](PROTOCOL.md) · [Sampling follow-up](FOLLOWUP.md) · [Calibration data](results/brownian.json)

## One boundary at a time

Let independent standard Brownian coordinates start at $(a,b)$ with $b>0$ and stop at the first hit of the entire line $y=0$. By reflection, $\Pr(\tau\le t)=2\Phi(-b/\sqrt{t})$. Thus $\tau$ has the law of $b^2/Z_1^2$; conditional on time, the tangential displacement is independent Gaussian noise of variance $\tau$. For independent standard normals,

$$
H\ \overset{d}{=}\ a+b Z_2/|Z_1|,\qquad
f(h)=\frac{b}{\pi((h-a)^2+b^2)},\qquad
\mathbb{E}[e^{iuH}]=e^{iua-b|u|}.
$$

The ratio has standard Cauchy law by Gaussian symmetry. Ordinary mean and variance are undefined. Use quantiles, tail indicators and

$$
p(a,b)=\Pr(H>0)=\tfrac12+\operatorname{atan2}(a,b)/\pi.
$$

At zero scale the hit is immediate; use the strict indicator $1[a>0]$, not a Cauchy density. For balanced labels with locations $\pm\mu$ and shared scale $b$, comparing the two densities gives the sign rule when $\mu>0$, and a tie at zero. Accuracy is $p(\mu,b)$. This is a **calibration model**, not an assumption about learned representations.

![First-hit distribution checks by start, sign task and censoring](results/calibration.png)

[geometry.py](geometry.py) uses float64 and seed 71031. In 262,144 hits per start at $(-2,0.5),(0,1),(1,1),(3,2)$, empirical half-IQRs were 0.49949, 0.99967, 1.00226 and 2.00026. The largest empirical CDF discrepancy was 0.00263. The probability integral transform is checked separately per start. The sign task at unit location/scale ratio gave 75.10% against 75%.

**Discretization check.** Simulate 32,768 planar paths per step size from $(0,1)$ until time 8. With two positive endpoints $y,y'$ a Brownian bridge crosses zero with probability $\exp(-2yy'/\Delta t)$. Sample this event to check first-crossing censoring, not to invent a hit position. The correct survival probability is $\operatorname{erf}(1/4)=0.27633$.

| Step | Endpoint survival | Bridge survival | Median overshoot below zero |
|---:|---:|---:|---:|
| 1/4 | 0.34769 | 0.27411 | 0.22701 |
| 1/16 | 0.31274 | 0.27533 | 0.11098 |
| 1/64 | 0.29156 | 0.27319 | 0.05629 |

The retained endpoint hits are censored and discretized. They are **not** an unbiased sample of the unconditional law. The exact sampler supplies the distribution checks.

## Measuring one affine ReLU gate

For a nonzero gate normal $w$ and bias $c$, set $n=w/\|w\|$, $q=-cn/\|w\|$, and $u=Jn$ where $J$ rotates each consecutive coordinate pair by 90 degrees. Then $u$ is a unit tangent orthogonal to $n$. At width eight this picks one reproducible plane, not a canonical projection of the full boundary. The rule is fixed even as weights move.

$$
a=u^\top(z-q)=u^\top z,\quad s=n^\top z+c/\|w\|,\quad b=|s|.
$$

A signed distance baseline retains the side lost by folding $s$. Brownian motion is an auxiliary probe. At a hit the ReLU itself is zero. We measure the position **along** a selected boundary, not the first gate to fire among competitors, not an ordinary activation and not stochastic gradient noise. The origin, gate identity and tangent convention matter.

For successive positive-scale laws let $r=((a_1-a_0)^2+(b_1-b_0)^2)/(4b_0b_1)$. The [closed-form Cauchy KL](https://arxiv.org/abs/1905.10965) is symmetric in this family. The [Fisher metric](https://arxiv.org/abs/2006.07020) is a scaled upper-half-plane metric:

$$
D_{\rm KL}=\log(1+r),\qquad
ds^2=\frac{da^2+db^2}{2b^2},\qquad
d_{\rm FR}=\frac{\operatorname{arcosh}(1+2r)}{\sqrt 2}
=\sqrt 2\operatorname{asinh}\sqrt r.
$$

Locally KL is approximately half the squared Fisher-Rao distance. We take the median over 128 matched calibration cases times 12 gate IDs per trajectory. Speed is median Fisher-Rao distance divided by ten updates. The third motion feature is median absolute change in $p$ divided by ten. The initial self-comparison is excluded from forecasts. Zero normals abort; a point mass is excluded from finite distance summaries. No zero normals, on-boundary calibration hits or invalid pairs were found in the primary ordinary runs.

Scaling **both** laws by a common positive factor preserves both distances. Scaling only one checkpoint can move the meter even if compensating network weights preserve all logits. This is why speed is not an estimate of bits learned per step.

## Model, side information and risk of leakage

[learn.py](learn.py) generates balanced synthetic examples independently for each seed. Moons have Gaussian noise SD 0.21. Circles have radii 1 and 0.45 with noise SD 0.128. The transfer task has four Gaussian centers at $(\pm0.64,\pm0.64)$ with SD 0.45 and labels determined by center quadrant parity. The network is a 2-input, 32-ReLU, linear bottleneck (2 or 8), 12-ReLU, single-logit MLP. Full-batch Adam uses 120 updates, standard 0.9/0.999 moments and a seeded rate from 0.002, 0.005, 0.01. Parameters train in float32; geometry and probe solves use float64.

| Disjoint split per seed | Count | Use |
|---|---:|---|
| Train | 256 | Network optimization, current loss and gradient norm |
| Probe fit | 128 | Fit standardized ridge probes with intercept, penalty 0.01 times sample count |
| Calibration | 128 | Current probe scores, validation loss, logit margins, CCA, geometry and change |
| Outcome | 256 | Reference bottleneck accuracy only; targets on development runs and evaluation on test runs |

Each hit probe has one row per example, not one per random draw. Binomial frequencies model 32 independent conditional signs per example and gate. The follow-up also counts $a|Z_1|+bZ_2>0$ directly. Given the coordinates, random draws are independent of the class. Noise can still alter finite-sample fitting. The deterministic penalty in [followup.py](followup.py) adjusts the training Gram diagonal by the sign-frequency variance; it does not duplicate noisy evaluation.

[forecast.py](forecast.py) fits standardized ridge, with the same relative penalty, to the 11 forecast times 10 through 110. Separate fits by width, common development tasks. Each test seed contributes one average absolute error across its 11 opportunities. Pair differences **before** bootstrapping seeds. [Results](results/mae.csv) include bias and RMSE. The zero forecast predicts no gain. The full subset of feature lists and contrasts is explicit in `FEATURES` and `PAIRS`. Step 0 is the random-initialization reference. Frozen, permuted-target and shuffled-side controls reuse matched moons seeds. The last changes probe-fit and calibration labels only; reference targets remain unchanged.

**What transfers from state evolution?** [Cheng et al., Appendix F and `H.4](https://arxiv.org/pdf/2612.32051) relate joint iterate histories to representation calibration, canonical correlations and affine risk under their model assumptions. The key methodological distinction is between information recoverable from the current iterate and from its history. Here we measure ridge-stabilized canonical correlation of the representation with a scalar calibration label, and separately concatenate up to three checkpoints to measure historical correlation. Linear [CKA](https://arxiv.org/abs/1905.00414) compares adjacent centered representations. We also include covariance trace and participation ratio. Calibration labels are not latent planted tensor factors and these empirical summaries are not state evolution. The paper's fixed-iteration, fully observed Gaussian tensor AMP setting does not give a theorem about Adam training. The [HKU event](https://ece.hku.hk/events/20270108-1/) motivated the question; the event page could not be independently retrieved. The technical comparison uses the paper.

**Novelty and limits.** Neither the hitting law, the distance formulas nor probabilistic boundary probes are new; see also [prior work on Brownian motion and decision boundaries](https://arxiv.org/abs/2101.06061). The contribution tested here is narrower: a matched, forward-looking evaluation of single-gate harmonic features with a deterministic angle control, a function-preserving counterexample and a fresh sampling check. No priority claim. A next experiment could compare geometry after fixing a scale convention and repeat multiple independent development fits. Any adaptive monitor would need prospective stopping-cost and shift tests first.

## Execution record

* [Primary manifest](results/manifest.json): 16 blocks of 64 trajectories (10 ordinary, six matched controls). [Exploratory manifest](results/extension/run.json): five more blocks of 64 fresh trajectories. Total 1,344 trajectories, **960 distinct training seeds**, 17,472 checkpoint rows. Reproduction runs do not add evidence. The parent commit records the lab before this case was added; source hashes identify the executed protocol.
* One accessible NVIDIA GeForce RTX 5070 Ti Laptop GPU, Windows, driver 610.91, Python 3.12.10, PyTorch 2.12.0.dev20260408+cu128, NumPy 2.4.2, Matplotlib 3.10.8. No accessible DGX Spark was identified. [Primary GPU samples](results/gpu_0.csv) reached 68% utilization and 342 MiB used. These are device snapshots, not allocator peaks. [Benchmark](benchmark.py) uses warmed, randomized variant order, 25 repeated timings, synchronization before and after, and fixed synthetic inputs with coordinates already computed.
* [Reproduction commands](README.md#reproduce). The wrapper copies only code and protocols. Its stages are `python run.py full` (or `resume`), `python followup.py`, `python benchmark.py`, `python figures.py` and `python -m unittest -v test_meter`. Primary blocks distribute across visible CUDA devices; first passage, follow-up and benchmark use the first. Resume verifies completed blocks and recomputes incomplete ones, not individual optimizer states. A smoke run uses four seeds per block and 30 steps. Fresh GPU runs should use the wrapper, not overwrite `results/`.
* The repeated-run comparison covers 21 block CSVs, three frozen forecast JSONs, one Brownian JSON and eight derived summary CSVs. Timings, telemetry, execution manifests, timing-dependent frontiers and images are excluded. Exact equality across machines or PyTorch builds is not guaranteed.
* Vector figures: [calibration](results/calibration.svg), [trajectories](results/curves.svg), [forecast](results/forecast.svg), [frontier](results/frontier.svg).
