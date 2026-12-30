# Two writers, one file: Go replay

For the [25 historical merges across three public Go projects](history/README.md),
use the separate `history` command. Its upstream tests are opt-in and
are not executed by the default simulation or the unit tests below.

Run from this directory with Go 1.22 or later. Tested with Go 1.27.5 on Windows amd64.
The executable and tests use only the Go standard library. There is no connection
to an agent, a production file store or a network service.

```sh
go test -count=1 ./...
go vet ./...
go run .
go run . -out my-replay
```

The default command runs in memory and prints the policy table. `-out`
writes 20 files to a **new** directory, refusing to overwrite an earlier run.
The default simulator uses an ordered event clock. The separate
`-concurrent` mode below uses two worker goroutines and a shared mutex.
Both propose snapshots of a fictional `settings.py`.

| Policy | Accepted edits lost | B blocked at tick 12 | Patches to review | Total wait for B (ticks, capped) |
|---|---:|---:|---:|---:|
| Timeout | 6 | 0 | 0 | 48 |
| Wait for confirmation | 0 | 5 | 0 | 103 |
| Claim and revision guard | 0 | 0 | 6 | 48 |

These are 13 deliberately selected schedules per policy. Review time is
unmodeled. The guard changes who has to resolve a conflict; it does not
make testing or recovery free.

## Concurrent writers

```sh
go test -race -count=1 ./...
go run . -concurrent 4096 -out my-contention
go run -race . -concurrent 4096 -out my-instrumented-run
```

Run from this directory. The race detector needs a supported Go toolchain
with cgo and a C compiler. The ordinary run needs no C compiler.
[Workers](workers.go) own private snapshots. One goroutine per writer
receives operations on a channel. The clock controls readiness, so ticks
are simulated, not milliseconds. Claims and writes share a mutex; the
guard checks both claim epoch and revision **inside** the write lock.
The clock waits for both acknowledgments before reading the result.
The agents are simulated editors, not live coding models or OS processes.

1. [Check parity](workers_test.go) with every original trace and both ATIF
   batch forms. The original schedules deliberately order operations.
2. At tick 5, let A's save contend with B's claim. A's receipt comes one
   tick later. If A saves before B takes ownership, B gets a fresh copy.
3. In a separate experiment, give B ownership at 5 and release both saves
   at 7. A's receipt follows the contested operations in that tick.
   The proof-only control always waits for a receipt before granting B.

For each boundary and policy, [the runner](contention.go) first forces
each possible order and audits its ATIF reconstruction. Those reference
runs are not counted. Then it alternates which worker reaches the gate
first, waits until both are ready and closes a common channel. Go decides
the lock order. The proof-only arm has no simultaneous contenders and
runs as a serial control. Every full trace must match its reference order.

[Saved run](../contention/runs.json): Go 1.27.5, Windows amd64,
`GOMAXPROCS=24`. It retains 39 parity traces and counts plus one example
per order, not 24,576 duplicate logs. If a rerun misses an order, its
count is zero and its example is the forced reference. The film uses the
published run, where all orders occurred. [CSV](../contention/orders.csv)
reports totals, including summed wait ticks. Scheduling proportions are
not reproducible rates. This is not a distributed file system, a throughput
benchmark or evidence that a passing Go race check prevents lost updates.
The [instrumented run](../contention/race/orders.csv) is a separate
cross-check, not pooled with the [film's run](../contention/orders.csv).

## Git source experiment

This mode requires Git on PATH and a local Go toolchain. No network access,
external packages, user checkout or API keys are needed. From this directory:

```sh
go run . -git-study -out my-source-run
go test -count=1 ./...
go vet ./...
go run -race . -git-study -out my-instrumented-source-run
```

Use new output directories. The instrumented command needs cgo and a
supported C compiler. It checks the orchestration process, not Git or the
separately launched fixture tests. Results: [policy table](../git-results/summary.csv)
and [commit IDs, edits, outcomes and failure messages](../git-results/runs.json).
Use Git 2.28+ with worktree support. Run only on the bundled, trusted
[dispatch code](testdata/dispatch/); this is not a sandbox for third-party code.

### Protocol

1. [Initialize](git_study.go) a temporary repository per pair, commit
   the baseline service and tests, verify the baseline, then create two
   worktrees at that commit. Two persistent Go workers start together,
   apply [scripted edits](git_cases.go), create two actual commits and
   [run the tests](git_fixture.go) with caching disabled. Each writer's
   assertion must first fail on the base. A missing symbol is expected for
   a new function. Both branches must pass alone. Tests added by the runner
   are untracked so they do not influence Git conflict resolution.
2. Advance the modeled claim from A to B. Release both submissions together.
   A's commit is staged; only B can publish. Each policy starts with its own
   private decision ref pointing at B. Run `git merge --no-ff --no-edit`
   from a detached checkout of B. Only unmerged index entries count as
   text conflicts. For clean merges check that both parents are present.
3. Evaluate all rules against that same candidate. A successful promotion
   requires B's epoch under the coordinator lock and `git update-ref` with
   B's expected commit. Read back each selected ref. Review leaves B in
   place. A Git failure or a changed ref stops the experiment.
4. After all five decisions, install [separate checks](testdata/dispatch/holdout_test.go)
   for depths 0 through 100 and four nonempty routing inputs. Re-run tests
   on each distinct selected tree. The behavior checks are not an independent
   validation corpus: they were designed for this fixture. A build failure
   counts in the build/suite column; runtime checks are unavailable, not passes.

The policy rows are matched decisions, not independent runs. Each uses
only the signals named in the table even though the harness measures all
of them. Compare the same pairs; do not infer timing or labor savings from
test invocation counts. An edit is considered preserved only with respect
to its declared assertion. Ref retention, compilation and passing an
assertion are distinct. A reviewed patch is unresolved, not merged.
SHA values in the report identify the disposable experiment's commits,
not commits on GitHub. Re-run to reconstruct them; the temporary repositories
are removed after each case. The outer scheduler and the held-out scoring
are lab code, not built-in Git or ATIF features.

With Go 1.27.5 and Git 2.55.0.windows.5, the ordinary and race-instrumented
experiments produced the same summary and selected commits. Two submission
orders differed. No race was reported. This is a cross-check of the same
ten inputs, not ten additional cases.

## Automatic merge

```sh
go run . -merge 4096 -out my-merge
go run -race . -merge 4096 -out my-merge-race
go test -count=1 ./...
```

This extension isolates the **publish** boundary, not the earlier handoff
or lost-receipt cases. A starts with the base file. B takes ownership at
tick 5 without any intervening commit. At tick 7 both workers submit private
copies through the same gate as the [original test](workers.go). The setting
values are synthetic inputs, not patches extracted from a live repository.

In both policies A's expired claim prevents a write. A's base and proposal
are saved. The guard-only policy stops there. Under `owner_merge`, B waits
for both operations to finish and resolves the pending proposal. Under one
lock it checks its own epoch and the revision returned by its save, then
computes the [three-way merge](merge.go):

1. Leave keys A never touched intact. If the requested value is already
   present, do nothing. Absence is distinct from `false`.
2. Apply A's other changes only where the current value matches the base.
   On disagreement, retain the entire patch for review. No partial writes.
3. Check the modeled cross-key constraint, if enabled. Commit a valid
   changed file once, or clear an already-satisfied patch without writing.
   An intervening commit or owner change stops resolution.

The [runner](merge_study.go) forces both lock orders first, then checks
every concurrent trace against its order's reference. The [CSV](../merge/orders.csv)
counts staged patches, automatic checks, new commits, no-ops, human reviews,
lost accepted changes, both requested states satisfied and rule violations.
The [JSON](../merge/runs.json) retains one example per order, including
the original file, both proposals, revision history and review outcome.
Counts vary by scheduler. The [instrumented run](../merge/race/runs.json)
is a cross-check, not additional independent workloads.

[Tests](merge_test.go) cover both orders, stale authority, concurrent
revision changes, and all 729 possible triples of two-key files over
absent/false/true without the optional cross-key rule. A separate negative
control exercises that rule. This is a trusted one-file store with one
pending patch, not a general source merge, authorization service or Git
integration. We measure neither merge latency nor test or review effort.

## Inspect events without running the simulator

```sh
go run . -audit ../traces/q07-timeout.atif-e.jsonl
go run . -audit ../traces/q07-fenced.atif.jsonl
go run . -audit ../evidence/retry.atif-e.jsonl
```

The first case reports successful writes by both agents. A used an expired
claim at tick 6. B's stale snapshot erased A at tick 7. The second case
diverts A to review. In the third, B submits the same contents again at
tick 8: three writes, still only one lost edit. The retry uses the original
session ID for comparison. Never concatenate this variant with the original.

[Simulation](simulation.go) feeds [events](events.go) into the
[consolidator](consolidate.go). The [audit](audit.go) only receives records.
It joins writes to ordered destination facts before inferring state, even
when a tool response is absent. The [delivery tests](delivery.go) challenge
each write with a replay, a missing fact and a contradictory fact.
Missing evidence or conflicting identities stop the audit with a nonzero exit.

[Parity tests](claims_test.go) compare the simulation JSON, 16 JSONL files
(1,216 records including example copies) and three CSVs with the Python
reference. JSON object key order and whitespace are ignored. CSV comparisons
normalize line endings. Both the raw and consolidated batches must reconstruct
the same per-session and per-policy rows.

This is a reader for **this lab's synthetic profile only**, not a general ATIF
validator or an implementation of the upstream SDKs. Inputs are trusted
fixtures with a common clock, stable IDs, ordered tool events and a single
authoritative destination. The [SDK cross-checks](../evidence/README.md)
are independent. [Back to the case study and film](../README.md).
