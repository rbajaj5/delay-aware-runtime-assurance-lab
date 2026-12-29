# Which summaries preserve a decision?

[Results](README.md) | [Table experiment](tables.py) | [Count model](recall.py) | [GPU probe](probe.py)

## Matched outcomes and privacy

This follows the topics of a 40-slide reading of
[Dwork, Differential Privacy: A Survey of Results](https://www.microsoft.com/en-us/research/wp-content/uploads/2008/04/dwork_tamc.pdf).
The release examples and the learning probe are **alternative offline
analyses**, not serial stages of a deployed private controller.

### 1. The protected unit (slides 1-11)

A row is a schedule's entire four-policy outcome at one fixed public setting.
Rows can repeat. Neighbors add or remove one labeled schedule, not a drone,
a controller bit or a frame. The Boolean lattice on row IDs is different
from the [monitor lattice](../README.md). The selected setting was explored
on public synthetic results; selection using private data would itself require
accounting. A schedule reused across 80 cells is not 80 independent records.

For every output event $S$ and both orders of neighboring $D,D'$:

$$
\Pr[M(D)\in S]\le e^\epsilon\Pr[M(D')\in S]+\delta .
$$

Not equality, and $\delta$ is not added to a probability *ratio*. For pure
privacy and positive event probabilities the absolute log ratio is at most
$\epsilon$; near zero, small absolute differences can still give large ratios.
Inclusion does not determine which probability is larger. Our ideal examples
use $\delta=0$. No need for Gaussian noise for the queries here.

The original [smooth-sensitivity diagnostic](../sensitivity.py) treats
replacement at fixed $n$ and policy-bit changes separately. Neither is
calibration for this release. Global add/remove sensitivity of a single
count or a disjoint histogram is one in L1. Its local sensitivity is also
one, so the smooth envelope gives no discount. A count of **new** failures
can be released as one query even though it compares two policies, because
the comparison is inside a row. Substituting a row can change a histogram
by two. See [Nissim, Raskhodnikova and Smith](https://people.csail.mit.edu/asmith/PS/stoc321-nissim.pdf).

### 2. A sharp gap in pairwise inference (slides 12-15)

Write $(a,b,c,d)$ for the binary violation outcomes under C, CI, CQ and
CQI, in order. This is a response pattern, **not** a monitor mask.
In the example the last pair gives $P(d=1\mid c=0)=1/234$, versus
$P(d=1)=6/256$. It identifies the new failure without a separate noisy
denominator or a search for high-incidence subsets. We have all 16 cells,
so direct enumeration replaces heavy-subset sampling. This is not a claim
about causal inference from an uncontrolled log.

For the joint event $1110$ define $A=(-1)^a,C'=(-1)^c,D'=(-1)^d$.
Pointwise, irrespective of the second bit,

$$
\mathbf1_{1110}\le\mathbf1_{\{a=c\ne d\}}
=\frac{1+AC'-AD'-C'D'}4 .
$$

The right side is a sum of terms of order at most two. Summing over
the given pairwise tables gives **8**. Nonnegativity gives **0** below;
the [two witness histograms](witnesses.csv) attain both bounds with the
same six pair marginals. They need not be physically realizable by the
simulator. This is partial identification from a summary alone, not a
confidence interval. [The solver](tables.py) minimizes and maximizes the
event over nonnegative integer tables and checks the witnesses exactly.
The [test](test_telemetry.py) recounts each pair without the solver.

### 3. Fourier contingency release (slides 16-23)

For pattern counts $x$ let $W_{st}=(-1)^{s\cdot t}/4$ on four bits.
$W$ is orthogonal. All two-way marginal queries need just the 11 rows
$B$ of weights 0, 1, 2: indicators expand as products of at most two
one-bit indicators and conversely the parities can be read from marginals.
Adding a record changes every retained coefficient by $1/4$ in magnitude.
This gives a useful explicit privacy/utility comparison:

| Standalone output | L1 sensitivity | Independent Laplace scale |
|---|---:|---:|
| One fixed event count | 1 | $1/\epsilon$ |
| All 16 cells | 1 | $1/\epsilon$ |
| Eleven Walsh coefficients | 11/4 | $11/(4\epsilon)$ |

For the first two, clip at zero and round. For the third, fit a nonnegative
table minimizing the maximum absolute residual against the noisy coefficients,
then round each cell. This is postprocessing, not more queries. The true
row count is not used to fix the total. Nonunique optima can change with
solver versions. See [Barak et al.](https://www.boazbarak.org/Papers/privacy.pdf).

At $\epsilon=1$, mean absolute errors in **counts** over 256 draws for
$1110$ were 0.99 direct, 0.99 full and 5.46 pair reconstruction.
In this small domain, direct counting is preferable for a known question.
No increase in budget restores an omitted coefficient. This says nothing
against the pair release for its *intended* low-order workload.
[All settings](utility.csv), seed 27100; p90 is an empirical quantile.

### 4. Nearby halfspaces (slides 24-29)

With $z=(2a-1,2b-1,2c-1,2d-1,1)$, the event $1110$ is exactly
$z\cdot (1,1,1,-1,-3)\ge0$. The signed integer margin is at least one in
absolute value. A positive normalization doesn't change its sign. Project both
vectors by the same random sign matrix and retain the same decision rule,
including ties. At dimension 4 the mean absolute count error was 58.18 over
512 draws. [See dimensions 2-4](projection.csv), seed 27110. This deliberately
small stress test isolates projection error before noise. It is **not**
the survey's private net construction, a JL guarantee, or evidence against it.

### 5. Statistical queries, agnostic choice and uniform utility (slides 30-40)

For $k$ prespecified Boolean counts, independent noise at scale
$k/\epsilon$ gives simultaneous absolute error at most
$(k/\epsilon)\log(k/\rho)$ with probability at least $1-\rho$, by a
Laplace tail and a union bound. This is a noise bound before rounding, not
sampling error. A known workload can be much smaller than a full release.

For a different objective, choose **one** of four fixed policies with
probability proportional to $\exp(-\epsilon F_j/2)$, where $F_j$ is the
training failure count. Its sensitivity is one. On the separate 256 test
schedules the failure counts are 118, 122, 32, 12. Expected test failure
at epsilon 0.1 is 7.35%, versus 27.73% under uniform choice and 4.69%
always using CQI. This does not optimize waiting cost, nor is this
a private PAC theorem. [Choices](choices.csv) | [Kasiviswanathan et al.](https://arxiv.org/abs/0803.0924)

For this finite domain one need not invoke a general VC existence result.
All 65,536 Boolean predicates of four bits can be audited simultaneously:
the maximum count error over them is the larger of the sum of positive
cell errors and the absolute sum of negative ones. For equal totals this
is half the L1 error. Thus a nonnegative integer histogram provides a
concrete synthetic table and an exact finite-workload diagnostic, not
a scalable construction for arbitrary VC classes. At $\epsilon=1$ the
mean worst error over these queries was 8.27 records for the full noisy
table and 38.23 for pair reconstruction. The latter is evaluated beyond
its intended workload here, deliberately.

**No privacy claim for this repository.** Raw synthetic counts, deterministic
seeds, exact probabilities, alternative mechanisms, repeated draws and
diagnostics are public. The bounds describe an ideal *single* release
using fresh secret randomness. Multiple releases on overlapping records
consume additional budget. No raw operational telemetry or private notebook
is released. In particular, adding noise to a dashboard does not protect
an independently exposed trajectory.

## Two counts and a queue

A title belongs to tier $j$ of size $m_j$ and total offer mass $p_j$.
For the queue-aware policy, $r_j$ remembered titles and $q_j$ pending
titles are distinct within a viewer. An independent proposal is admitted
in tier $j$ with probability

$$
p_j(1-(r_j+q_j)/m_j).
$$

The remaining mass is rejection. A completion in tier $i$ removes the
corresponding pending entry. Each tier retains a binomial number of its
$r_j$ memories with survival probability $1-h$, independently; add one
memory in tier $i$ **after** thinning. Process simultaneous completions
in issuance order before either new offer. The reduced model retains
two memory counts and the ordered tier or empty marker in each delay
slot. Pending counts follow from these slots.

This gives the same transition law from any two labeled histories in
the same reduced state: the tier law is exchangeable and geometric
expiry is memoryless. Induct over ticks for equality in distribution of
admission totals. Expiry draws in the identity simulator are latent, not
visible countdowns. With deterministic expiry, retain an age distribution.
With nonuniform titles inside a tier, refine the classes. With blind retries,
multiplicities and overlaps matter. Even here, exact title-specific decisions,
or distinguishing a first viewing from a repeat, need more information.
One blocked title can remove offer mass $0.346/38$ or $0.654/342$;
a single total alone cannot determine both.

This is a [Markov aggregation](https://www.cambridge.org/core/journals/journal-of-applied-probability/article/abs/exact-and-ordinary-lumpability-in-finite-markov-chains/2DC748F09D80BEEB03CCF18036E149D7)
argument, not numerical clustering. Full and reduced simulators use
independent random streams (29340 and 9162); policies within the full model
share offer and expiry tapes. The same viewers recur across conditions.
The reported standard error uses the two independent sample variances.
The model does not learn ratings, predict a real person or delete history.

**Where a PDE could enter.** With independent viewers under a fixed
policy, population mass obeys the discrete update $m_{t+1}=m_t P$,
in expectation. No equilibrium or viscosity solver is required. A shared
capacity and one planner optimizing a congestion cost could instead give
[mean-field control on a simplex](https://arxiv.org/abs/2010.11569);
viscosity solutions concern the limiting HJB when derivatives need not
exist classically. Self-interested agents best responding to a consistent
population law would pose a [mean-field game](https://arxiv.org/abs/1203.3173).
Neither was solved here. A local ring of drones is not exchangeable merely
because it is large: keep slot identity and geometry for close approaches.

## Spectral test

[Wu et al.](https://arxiv.org/pdf/2608.25990), equations 4-9, motivate a
held-out probe and two head-anchored updates. We adapt the *idea* to one
44 by 16 matrix, not their training benchmark. $X$ has an intercept,
reference-coded lag, fault and layout, and all pair interactions, yielding
44 independent columns. $Y$ is the 80 by 16 table of violation rates.
Fit $XW$ on nominal seeds 71001-71128, choose a learning rate using
71129-71192, probe on 71193-71256, then evaluate against 81001-81256 under
nominal and double disturbance. The last sets were already used in the
parent study: disjoint from fitting, not a new prospective replication.

Use 48 full-batch steps from zero, momentum 0.9, exact thin SVD in float64,
discarding values at or below $10^{-10}$ of the maximum (no arbitrary
null-space update). Each profile gets the [same nine rates](tuning.csv).
Use unit weights, or ramp over 12 steps by a half cosine to 1 on the first
direction and 2 on the rest, or $1+\min(1,\log(i)/\log(4))$ for rank $i$.
All selected 0.1. RMSE is over raw rate forecasts, **not clipped** to
probabilities. A tuning-grid CPU/GPU comparison allows relative error
$5\times10^{-5}$ for unstable large rates; selected scores and probes
use $10^{-7}$ relative plus $10^{-8}$ absolute tolerance.

For momentum SVD $U\Sigma V^T$, held-out residual $E=XW-Y$ and step
$W\gets W-\sum_i a_i u_i v_i^T$, the change in half squared error is

$$
\sum_i\left(-a_i (Xu_i)^T E v_i + \frac{a_i^2}{2}\|Xu_i\|^2\right).
$$

All mixed terms vanish because the right vectors are orthogonal. The
optimal nonnegative steps are the positive parts of the slope coefficients
divided by the corresponding squared norms. Unlike a general neural loss
this quadratic is exact. The script checks joint decrease against a direct
evaluation. At step 1 the top optimum was 1.183 and the seventh zero; at
step 48 the top was zero and ranks 2-7 permitted positive steps. The
profile changed during training. One snapshot cannot justify a universal
tail multiplier. These singular values are unrelated to a guarantee on
the dynamics, to a count of interacting agents, or to the Walsh basis.
