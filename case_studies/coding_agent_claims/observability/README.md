# Three coding agents edit one function. What should the queue test?

**A new test caught a real historical problem, but it did not take three
edits to expose it.** In Fiber, two different responses carried the same
strong cache tag. The selected upstream tests passed. Our generated test
failed on A, B and the pair AB, then passed with C included.

[![Compare the two HTTP responses and their identical tags.](two-green-checks.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/coding_agent_claims/observability/two-green-checks.mp4)

**[Watch the narrated replay (2:08)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/coding_agent_claims/observability/two-green-checks.mp4)**
· [Captions](two-green-checks.srt) · [Results and reproduction](targeted/)
· [Generated Fiber test](targeted/fiber-1.go.txt) · [Go verifier](go/verifyqueue/)

**0:00** Two responses · **0:15** Three branches · **0:37** Test generation
· **0:53** Seven snapshots · **1:08** The tag change · **1:30** Coverage
· **1:44** Results and limits

The Go harness used public commits as proposals, not recorded agent sessions.
It selected a hand-written rule for the shared function, generated test
inputs, then ran the same test source on individual branches, pairs and the
combined tree. **Seven of 17 groups** had complete targeted runs. Of 444
group and test combinations, **420** passed all six simpler versions.
**None** failed only on the triple. The other ten groups remain inconclusive.
The cases are not independent; this is not a production failure rate.

**What helped?** Testing a specific behavior, not covering more lines.
The generated tests reached fewer blocks in Fiber's `SendFile` than the
selected upstream tests (33 vs. 46 of 52), but compared both representations.
In two etcd constructors they reached code that the earlier tests missed.
The queue identifies which edits belong together. These data do not show
that joint testing outperforms pairwise testing.

**Check locally without running any upstream code:** from [go/](go/),
`go run ./verifyqueue` checks the saved tree references, test hashes, tags
and verdicts. It checks consistency, not the authenticity of a run.
See [all 119 slots](targeted/cells.csv) or [replay public commits](targeted/).

## Earlier study: three coding agents edit the same Go function

**Did all three pairs pass while the combined change failed?** No, not in
the **9 groups** with complete test results. Of those, only **7** exercised
the shared function on all seven snapshots. Another **8** groups have no
test verdict. No bug was injected.

**[Watch the earlier replay (2:17)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/4356d415049338c9b13814d442105ebef13454ec/case_studies/coding_agent_claims/observability/two-green-checks.mp4)**
· [Captions](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/4356d415049338c9b13814d442105ebef13454ec/case_studies/coding_agent_claims/observability/two-green-checks.srt) · [Results and reproduction](same-function/)
· [All 17 groups](same-function/groups.csv) · [Go worker code](go/history/same_tests.go)

**0:00** Fiber edits · **0:22** Screening · **0:36** Concurrent merges
· **0:50** Leave one out · **0:57** Run Go tests · **1:17** Function coverage
· **1:38** All groups · **2:00** Queue decision

**What changed?** This time we required three distinct changes to a single
function, not just three edits to a repository. We screened 68,688 commits
in [11 public histories](same-function/screen.csv). Of 369 same-file triples,
17 qualified in Prometheus, etcd, Fiber and json-iterator/go. These are
recombined branch tips, not recorded AI sessions. Three goroutines tried
each choice of last arrival. All orders merged cleanly and agreed per group.
Removing any one branch changed the final function in all 17 groups.

**What would I put in a merge queue?** Test the exact combined tree and
check that the tests actually reached the shared function. Fiber's selected
tests hit 46 of 52 blocks in `SendFile`. A passing etcd suite hit **0 of 44**
in `NewServer`. Ask for a targeted test in that case, and invalidate results
if the base moves. This is engineering guidance: we did not measure a
detection advantage over pairwise tests, or prove that they suffice.
The [test log](same-function/cells.csv) separates unrun builds, runtime
aborts and missing dependencies from passes.

## Earlier study: 339 triples without the same-function requirement

**We tested all 339 triples. No combined package failed after all three pairs passed.**
The queue-aware check tested the exact tree about to ship, but it caught no
additional failure in this replay. No failure was injected.

**[Watch the earlier replay (2:15)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/89a2c756ee90a8371fe71d9d36437fbc7c60929c/case_studies/coding_agent_claims/observability/two-green-checks.mp4)**
· [Earlier captions](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/89a2c756ee90a8371fe71d9d36437fbc7c60929c/case_studies/coding_agent_claims/observability/two-green-checks.srt) · [All 339 groups](triple-results/full/groups.csv)
· [Protocol and reruns](triple-results/full/README.md) · [Go runner](go/history/full.go)

**0:00** Trace a failing test · **0:36** Parallel merges · **0:59** All 339 outcomes
· **1:18** A failure disappears · **1:31** Cobra reruns · **1:54** Queue decision

| Same 339 groups | Three passing pairs | Also passed all singles | ABC failed after passing pairs |
|---|---:|---:|---:|
| [Primary Windows run](triple-results/full/summary.csv) | 221 | 212 | 0 |
| [Cobra without test flags](triple-results/full/summary-plain.csv) | 241 | 232 | 0 |
| [Also match pflag to the older Cobra code](triple-results/full/summary-era.csv) | 326 | 317 | 0 |

**Why the denominator matters.** In the primary run, 117 final packages failed.
Every one already had a failing pair. For example, in uuid group 3,
`TestScan` failed on C, AC, BC and ABC. In the opposite direction, nine
pflag groups shared one failing single commit but passed every pair and ABC.

The last two rows are follow-up compatibility checks, not new samples.
Running the original Cobra tests with no arguments and an older dependency
for spring 2015 turned all 105 Cobra groups green. The 12 remaining failing
final packages were all in uuid, and all had earlier failures.

The [root-package tests](triple-results/full/) covered 2,373 subset results
via 567 distinct project/tree executions, plus two repeats of Cobra's 168
trees. The groups share only 224 distinct final trees. The suites vary,
and uuid skipped a race test. **This does not prove pairwise testing is sufficient.**
The tensor records observed results; it does not predict missing ones.

We screened six projects. [pflag](triple-results/pflag.json) supplied 205 groups,
[cobra](triple-results/cobra.json) 105, [uuid](triple-results/uuid.json) 19
and [mux](triple-results/mux.json) 10. The other two supplied none.
[Three goroutines](go/history/merge_batch.go) tried (AB)+C, (AC)+B and
(BC)+A. These are recombinations of public commits, not observations of
developers working concurrently. Groups share history.

### Earlier experiment: an injected example, separate from the 339

[Previous film: the 12-group sample and positive control (2:30)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/654d6458848acad4b7170cc033df2e266e73b2f9/case_studies/coding_agent_claims/observability/two-green-checks.mp4)
· [Original protocol](triple-results/README.md) · [ATIF adapter checks](evidence/README.md)

The [injected control](go/history/control.go) uses the real pflag API.
Agent A registers `log-level`. B registers `log_level`. C makes underscores
and dashes equivalent for that name. Without C, the names are distinct.
With C and only one registration, there is no duplicate. With all three,
registration fails: `lab flag redefined: log_level`.

Each binary axis of `T[a,b,c]` switches one change on or off. We ran all
eight cells. Every proper subset passed, but `T[1,1,1]` failed. In all six
arrival schedules, a pair-only rule promoted the failing tree to a disposable
Git ref. The joint check kept the first two changes and left **one patch
pending**. Those are six orders of one example, not six independent bugs.

The historical sample showed **no incremental catch over pair testing**.
The experiment also establishes no advantage over ordinary CI testing the
same combined tree. The practical rule is to test what would actually ship,
then check the expected revision before publishing.

## What held up on open-source code?

**Earlier two-agent study:** [Watch the 2:49 film](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/562a9dcbcd26ca2b1831b8df81f5f223636fe4ff/case_studies/coding_agent_claims/observability/two-green-checks.mp4)
· [Replay the histories](go/history/README.md) · [25 merge IDs](history-results/pairs.csv)
· [Policy table](history-results/summary.csv)

**The revision check protected newer commits. The extra tests traded fewer
automatic merges for more evidence about compatibility.** In a retrospective
replay, nine of 25 pairs qualified under the strictest rule, leaving **16
reviews instead of 25**. That is 36% fewer review decisions than reviewing
everything, not a measured reduction in staff time. Checking the merged
package alone would have required just eight reviews.

Two goroutines tested the parents of real historical Git merges. We assigned
the first parent the current-owner role and the other a late arrival. The
commit histories are real; the agents and timing are modeled.

| Public library | Screened | Eligible | Git clean | Merged suite passed | Strictest rule accepted |
|---|---:|---:|---:|---:|---:|
| [spf13/pflag](https://github.com/spf13/pflag) | 15 | 12 | 12 | 12 | 7 |
| [julienschmidt/httprouter](https://github.com/julienschmidt/httprouter) | 21 | 3 | 2 | 0 | 0 |
| [google/uuid](https://github.com/google/uuid) | 33 | 10 | 8 | 5 | 2 |
| **Total** | **69** | **25** | **22** | **17** | **9** |

Both sides had to change root-package implementation code since the common
base. Git reproduced the maintainers' entire tree for **all 22** clean
merges. The other three conflicted. With our current toolchain, one clean
result failed a test that also failed on a parent. Four others had build or
vet errors, so we have no runtime verdict on them. We found **no new merged
suite failure when both parents were green**. This is not evidence that
every accepted behavior is correct.

### What did the checks buy?

In [pflag #592](https://github.com/spf13/pflag/commit/db39167e52b6b5752418474a9c37159ce659f317),
one branch fixed flag ordering and the other trimmed whitespace in boolean
lists. Each passed 219 tests. Substituting the late code failed the current
branch's sorting test. The actual merge passed 220 tests.

Across the **same 15** clean pairs where both parents and the combined
package passed, we reran the original suites separately:

| Code tested | Original tests used | Passed | Failed | Could not run |
|---|---|---:|---:|---:|
| Late branch alone | Current branch | 3 | 10 | 2 |
| Merged implementation | Current branch | 15 | 0 | 0 |
| Merged implementation | Late branch | 9 | 5 | 1 |

The extra test-name check reduced 15 accepts to 13. Comparing changed
function bodies eliminated no more. Requiring both original suites as well
reduced 13 to nine. This last rule was developed during the analysis.
**Passing its own checks is not independent validation.** For instance,
two pairs lacked the same three test names after an [explicit
revert](https://github.com/spf13/pflag/commit/226db18e8810b68265da42f89c7d1df79ce5e067).
Restoring an old expectation can be the wrong fix.

### What did queue awareness buy?

In a separate [forced late-delivery replay](history-results/delivery.json),
21 of the clean merges had a later commit. We advanced a disposable ref to
that successor before delivering the older merge. An unconditional update
moved the ref backward in 21/21 cases. Checking the expected commit blocked
21/21 stale updates. Sixteen successors changed Go files. This is Git's
expected-revision check under an imposed ordering, not the frequency of
such events, a comparison with normal Git push, or permanent object loss.

**Practical rule:** check the revision at publication, re-read a changed
head before retrying, and send contradictory expectations to review.
The sample includes only landed merges from three libraries. It cannot
establish production error rates, actual review savings or general superiority
to ordinary Git plus CI.

[Selection and exclusions](history-results/selection.json) · [Package tests](history-results/runs.json)
· [Separate suite results](history-results/audits.json) · [Methods and limitations](go/history/README.md)

## Can we reduce reviews without losing an edit?

**Earlier, constructed Go service:** [Watch the 2:39 film](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/873d53e990f55f1b65e095ad31f096a919a9354e/case_studies/coding_agent_claims/observability/two-green-checks.mp4)
· [Reproduce](go/README.md#git-source-experiment) · [Data](git-results/summary.csv)

**Five of ten pairs merged automatically. All five built, passed the existing
tests, preserved both writers' tested behaviors and passed the later audit.**
The other five went to review. Git alone would have accepted nine, including
four with detectable problems.

Two goroutines edited the same [Go dispatch service](go/testdata/dispatch/)
in separate Git worktrees. All 20 branches passed alone. After writer A's
claim expired, A could submit a commit but only the current owner, B, could
publish a merge. Each policy saw the same [ten pairs](go/git_cases.go).
Review kept B's commit and left A's patch unresolved.

| Acceptance rule | Auto-merged | Reviews | Build or existing suite failed | B's behavior lost | Later audit failed |
|---|---:|---:|---:|---:|---:|
| Review all | 0 | 10 | 0 | 0 | 0 |
| Clean Git merge | 9 | 1 | 2 | 1 | 2 |
| + Build and existing tests | 7 | 3 | 0 | 1 | 2 |
| + Both writers' assertions | 6 | 4 | 0 | 0 | 1 |
| + Full-queue rule | 5 | 5 | 0 | 0 | 0 |

Each **+** adds a requirement. Failures count the commits selected by each
policy, not rejected candidates. Columns overlap: the lost behavior also
failed the audit. A build failure has no runtime verdict. No runnable
accepted patch failed A's assertion.

* **Git caught one same-line conflict.** It did not catch two files defining
  the same function or a combined retry budget of 3 × 40 ms exceeding 100 ms.
* **The existing tests missed a lost edit.** A returned the customer name
  directly. B's `Label` function still appeared in the code, but `Route("vip")`
  no longer called it. B's assertion expected `"priority"` and got `"vip"`.
* **Even both assertions missed an interaction.** A shortcut admitted jobs
  below depth 12. B lowered capacity to 8. The [shared rule](go/testdata/dispatch/contract_test.go)
  rejected a ninth job. A [separate audit](go/testdata/dispatch/holdout_test.go)
  checked depths 0 through 100 and four routes only after decisions were fixed.

Ownership prevents stale writes; the tests decide whether combining the
edits preserves the behavior we checked. The five accepted pairs included
four distinct compatible changes and one identical edit. These are
constructed examples, not an estimate of production reliability or labor saved.

## Earlier experiment: Boolean settings

[Watch the earlier ATIF and settings replay (4:23)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/684a47e0ef5018563d419dcf5ca71f0e7c3a504d/case_studies/coding_agent_claims/observability/two-green-checks.mp4)
· [Run the settings experiment](go/README.md#automatic-merge) · [One write or two?](#one-write-or-two)

**For separate settings, yes: 4,096 pending reviews became zero.**
Both `CACHE = True` and `RETRY = True` survived every run. The expired
writer A still cannot publish. Instead, the current owner B checks A's
patch against its original base and the latest file, then commits the
combined settings only if its own claim and revision still match.

| Simultaneous edits | Reviews with guard alone | Reviews after automatic check | Both requests satisfied after check | Accepted edits lost after check |
|---|---:|---:|---:|---:|
| Different keys | 4,096 | 0 | 4,096 | 0 |
| Same key and same value | 4,096 | 0 | 4,096 | 0 |
| Same key, opposite values | 4,096 | 4,096 | 0 | 0 |
| Delete versus edit | 4,096 | 4,096 | 0 | 0 |
| Different keys, forbidden combination | 4,096 | 4,096 | 0 | 0 |

Equal requests need no second write. For the last row we explicitly
forbid `FAST` and `SAFE` from both being true. Without that rule, a
key-only check would miss the conflict. Each unresolved patch stays
available for a human, and the already committed setting stays intact.

Across this equally weighted mix, pending reviews fell from **20,480 to
12,288 (40%)**. That percentage depends on the mix of edits. Two Go
goroutines ran 4,096 times per policy and edit type (40,960 sessions).
The [race-detector rerun](merge/race/orders.csv)
gave the same results within each lock order. These are repeated tests
of five synthetic Boolean configurations, not evidence that arbitrary
code can merge safely. Each automated run added one check; its service
time, testing cost and eventual labor savings are unmeasured.

[Results by order](merge/orders.csv) · [Examples and configuration](merge/runs.json)
· [Go implementation](go/merge.go) · [Exhaustive tests](go/merge_test.go)

## Does the result survive concurrency?

**Yes, in this synthetic model.** Two Go goroutines reproduced all 39
original traces. In the timeout arm, four of eight runs with two success
responses lost an edit. The queue-aware guard converted the six total
overwrites into six patches for review at the same total wait for B.

We then released both workers at a shared gate and let Go order their
operations. Every policy uses a mutex. It prevents simultaneous access to the
in-memory file but cannot tell whether a writer's private copy is stale.

**Publish test:** A and B both try to save at tick 7 under timeout and the
guard. Waiting for proof prevents that race: B does not get the file until
A's receipt arrives at tick 7, then saves at tick 9.

| Policy | Runs | Accepted edits lost | Patches awaiting review | Both edits in file | B's wait per run |
|---|---:|---:|---:|---:|---:|
| Timeout | 4,096 | 4,096 | 0 | 0 | 4 ticks |
| Queue-aware guard | 4,096 | 0 | 4,096 | 0 | 4 ticks |
| Wait for proof | 4,096 | 0 | 0 | 4,096 | 6 ticks |

**The table above is before automatic merging.** Zero lost edits does not
mean both changes shipped. The guard rejects
A's obsolete claim before committing. Waiting for proof is better here
if keeping both changes matters more than the extra two ticks. It can
also block indefinitely without a receipt; the original experiment stops
at tick 12 and counts five blocked writers under that policy.

**Handoff test:** at tick 5, A's save competes with B's acquisition.
If A wins, B copies the new revision and both edits survive. If B wins,
timeout loses A's edit and the guard diverts it to review. That second
order occurred 3,859 times under timeout and 3,920 under the guard out
of 4,096 each. The proof-only control serialized all 4,096 handoffs.
Compare outcomes **within the same order**: scheduler frequencies vary
between runs. These are stress cases, not production probabilities.

[Counts by lock order](contention/orders.csv) · [Recorded traces and configuration](contention/runs.json)
· [Worker source](go/workers.go) · [Method and limits](go/README.md#concurrent-writers)

**Race detector cross-check.** In a [second saved run under `-race`](contention/race/orders.csv),
B acquired the claim first in 2,410 timeout handoffs instead of 3,859.
All ten [per-order example histories](contention/race/runs.json) still
matched the uninstrumented run. Go reported no data race. A clean memory
access check does not rule out the logical error of saving a stale copy.

[Watch the original 2:52 replay](../README.md) · [Open case 07: timeout](traces/q07-timeout.atif.jsonl) · [Open case 07: guarded](traces/q07-fenced.atif.jsonl) · [All 39 sessions](sessions.csv)

![Two agents, one file. A's claim expires while its base revision still matches. The timeout accepts its change, then B overwrites it. The guard rejects it for review.](case07.png)

## One write or two?

In [case 07](traces/q07-timeout.atif-e.jsonl), A writes at tick 6 and B
overwrites A at tick 7. Suppose the collector sees B's request twice.
Did B actually write again?

| What the collector sees | B's write attempts | Total attempts, A + B | Final file |
|---|---:|---:|---|
| Original trace | 1 | 2 | B only |
| Same request event and same destination record delivered twice | 1 | 2 | B only |
| [B retries at tick 8](evidence/retry.atif-e.jsonl) with the same contents but a new action ID and commit record | 2 | 3 | B only |

Counting deliveries overcounts the replay. Grouping by file contents hides
the retry. **The final file cannot tell these histories apart.** The retry
is a separate synthetic example, not a 40th trial or an extra lost edit.

We challenged **all 69 write attempts** in the original 39 sessions, one
at a time. Replaying a request and its destination record left **69/69**
audits unchanged. Removing the destination record produced **69/69 unknown**
outcomes. A conflicting second record under the same destination sequence
number was rejected **69/69** times. These are deterministic checks of the
audit rules, not field reliability estimates.

**For an agent developer:** follow action IDs across retries. Two records can
also describe different parts of one operation: in our Claude Code example,
[Harbor #58](https://github.com/harbor-framework/atif/pull/58) grouped a
compaction boundary and summary into one step and kept both source IDs.

**For a platform operator:** trace who spawned the worker
([Harbor #44](https://github.com/harbor-framework/atif/pull/44)), then
check the destination separately. The [TypeScript validator in #57](https://github.com/harbor-framework/atif/pull/57)
warned about a duplicate event ID but returned **no finding** when B's
destination record was missing. That's valid format, insufficient evidence.
Only the destination can enforce the claim and revision checks.

[Per-write checks](evidence/challenges.csv) · [Go replay](go/delivery.go) ·
[Three upstream proposals vs. the released SDK, with reproduction steps](evidence/README.md)

## Debug the handoff

The question in **case 07** is which event to investigate first. At tick 5,
B takes ownership. At tick 6, A writes with an **expired claim but the
current file revision**. Checking revision alone would admit that attempt.
At tick 7, B is the rightful owner, but now its copy is stale. It erases A's
accepted line under timeout alone. Start debugging at tick 6, not just at
the overwrite. The guard checks both conditions atomically at the destination.

The [film](../README.md) illustrates the opposite write order, **case 10**.
B publishes first. A then writes with both an expired claim and an obsolete
copy. A claim mismatch and a revision mismatch are different signals.
This is not an ablation of the individual checks.

| Timing | Timeout | Wait for confirmation | Queue-aware guard |
|---|---|---|---|
| 07: A writes at 6, B at 7 under timeout | [Lost A](traces/q07-timeout.atif.jsonl) | [Both retained](traces/q07-proof_only.atif.jsonl) | [Review A](traces/q07-fenced.atif.jsonl) |
| 10: B writes at 7, A at 8 under timeout | [Lost B](traces/q10-timeout.atif.jsonl) | [Both retained](traces/q10-proof_only.atif.jsonl) | [Review A](traces/q10-fenced.atif.jsonl) |

## What a dashboard could miss

Each policy gets the same 13 deliberately chosen schedules. The agent columns
count responses observed by the replay horizon, including late receipts.
The destination columns count the actual effects on the file.

| Policy | Write attempts | Error responses | No response | Both writes reported success | Losses in those runs | All accepted edits lost | Patches to review | B still queued |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Timeout | 25 | 0 | 4 | 8 | 4 | 6 | 0 | 0 |
| Wait for confirmation | 19 | 0 | 4 | 7 | 0 | 0 | 0 | 5 |
| Queue-aware guard | 25 | 4 | 4 | 4 | 0 | 0 | 6 | 0 |

- **Agent builder:** Four guarded rejections reached the writer; two did not.
  The missing responses are unknown to the caller, not successes. Group
  intentional guard rejections separately from unexpected tool failures.
- **Platform administrator:** Join the claim handoff and actual file changes
  to the calls. Flag accepted writes from superseded owners, even if the
  file revision matched. Check for dropped lines and blocked claims separately.
- **Testing and integration:** Replay cases 07 and 10 as regression tests.
  Six silent overwrites become six visible review items in the same schedules.
  That counts arrivals, not time to review, test costs or eventual recovery.

[Machine-readable counts](policies.csv) · [Per-session diagnostics](sessions.csv) · [Source simulation](../replay.py)

## What is standard, and what we added

Inspired by [Google and Harbor's ATIF v2.0 article](https://opensource.googleblog.com/2026/12/one-open-format-for-ai-agent-trajectories-why-were-building-atif-v2-0-with-harbor.html?m=0),
we reconstructed [event streams](traces/all.atif-e.jsonl) and used the
[Harbor Python SDK](https://atif.harborframework.com/guides/quickstart) to
consolidate them into [ATIF v2.0 trajectories](traces/all.atif.jsonl).
This is an offline adapter for a synthetic simulation, not telemetry from a
production platform or a model. It does not invent prompts, hidden reasoning,
model usage or spend.

- **Standard ATIF:** One session per run, two peer root trajectories per
  session. Agent tool actions carry request arguments, timestamps, returned
  output and error status. The original tool name is preserved; the
  canonical overlay marks snapshot attempts as `file_write`. A delivered
  terminal write response ends this simulated writer's turn, even if rejected.
  An open trajectory at cutoff means no terminal response was captured, not
  that a process is known to be alive.
- **Experiment profile:** The tool arguments carry the claim number, base
  revision and proposed snapshot. The session's `io.github.rbajaj5.claims`
  extension supplies the scenario and observation horizon. Standalone extension
  rows record grants, write decisions and stored line IDs in destination order.
  These are our fields, not built-in ATIF queue semantics. A and B stand for
  the two distinct settings in the film. Each run has a fresh synthetic clock
  starting at 2000-01-01 UTC; one tick maps to one second for display only.
- **Join:** Match on session, trajectory and action IDs; check the resource
  path. Use the destination sequence instead of response order. No response
  is fabricated for A if its receipt was lost. B's immediate reply is part
  of the original model. Missing destination evidence for a write makes
  the audit fail rather than certify an intact file.

For a live version, correlate the client call and authoritative commit with
an operation ID and record the resource's ordered revision changes. Avoid
logging source code when version identifiers and change IDs suffice.
[OpenTelemetry and ATIF](https://atif.harborframework.com/guides/opentelemetry)
serve different purposes. This replay has no live collector. ATIF carries
the evidence; it does not enforce the policy.

## Reproduce and challenge the result

**Go, standard library only.** From this directory:

```sh
cd go
go test -count=1 ./...
go run .
go run . -audit ../traces/q07-timeout.atif-e.jsonl
go run . -audit ../evidence/retry.atif-e.jsonl
```

The [Go implementation](go/README.md) regenerates all 39 sessions from
the schedules, exports both ATIF forms and checks every write under three
delivery faults. The last two commands read saved data instead. Look for
`writes` changing from 2 to 3 while `lost=A` and `stored=B` stay fixed.

### Independent Python reference

From this directory, run the **standard-library audit** directly on the
consolidated export. It does not read the simulation, its labels or the
outcome tables. It regenerates both CSV files.

```sh
python audit.py
```

To rebuild in an isolated Python 3.12 environment:

```sh
python -m pip install -r requirements.txt
python export_replay.py
python audit.py
python delivery.py
python -m unittest discover -s . -v
python schema_check.py
```

[Export](export_replay.py) uses only the recorded events, policy, schedule
order and horizon from [results.json](../results.json). The [tests](test_profile.py)
check reproducibility without outcome labels, compare all 39 reconstructions
to the original run outcomes and remove or reorder destination records.
[Optional schema check](schema_check.py) fetches the three public JSON Schemas
at [this pinned commit](https://github.com/harbor-framework/atif/tree/19b2ecc0050fa49dcf5921daf2f50cd1877b493c/spec/v2.0/schema)
and validates locally. No traces are uploaded. The optional [figure](illustrate.py)
uses Pillow and Segoe UI.

**Validation:** 39 sessions, 78 trajectories, 147 steps and 142 destination
records in the consolidated batch. Both forms of the batch and six example
pairs passed the SDK and JSON Schema checks, as did the separate retry
pair. The six originals are excerpts, not additional trials. Validation
of the file format is not verification of a
controller. This is a single-file snapshot model without Git merges, real
latencies, or review service. Missing lines are losses only because neither
writer was meant to delete a line. The schedules are not a prevalence estimate.

### Reproduce the narrated replay

The [targeted test film](target_film.py) checks the saved data through
[target_report.py](target_report.py) before drawing the diagrams and
adding locally synthesized narration. It is not a live agent recording.
The older scripts supply rendering helpers and target the same output filenames.

With the [original film dependencies](../README.md#rebuild-the-video),
run from this directory:

```sh
python target_report.py
python target_film.py --voice PATH_TO_KOKORO_ASSETS
python target_film.py --preview
python target_film.py --render
```

Outputs: a 1920 x 1080 H.264/AAC MP4 at 24 fps with burned-in English
captions, a separate SRT, and a PNG poster. Rendering and muxing the
3,066 frames took 41.75 s, excluding replay and speech synthesis.
