# Replay two-parent merges on open-source Go histories

[Case study and film](../../README.md) · [Saved evidence](../../history-results/) · [Paired results](../../history-results/pairs.csv)

The question is whether a coordinator can promote work from a late branch without discarding the current branch's behavior or reviewing every pair. These are public commit snapshots, not recorded agent sessions. The first parent is assigned the current-owner role; the second is assigned the late-topic role. No claim is made about the original developers' queueing, testing or review practices.

## Reproduce

Use a disposable, isolated development environment with Git (modern `merge-tree --write-tree` required), Go 1.22 or later, and Python 3.10+. The [recorded environment](../../history-results/environment.json) matters: diagnostics, vet defaults, build tags and tests can differ. The pinned projects are [pflag](https://github.com/spf13/pflag), [httprouter](https://github.com/julienschmidt/httprouter), and [uuid](https://github.com/google/uuid). From the parent `observability/go` directory:

```sh
git clone --bare --single-branch --no-tags https://github.com/spf13/pflag.git ../.cache/history/pflag.git
git clone --bare --single-branch --no-tags https://github.com/julienschmidt/httprouter.git ../.cache/history/httprouter.git
git clone --bare --single-branch --no-tags https://github.com/google/uuid.git ../.cache/history/uuid.git
go run ./history -out ../.cache/screen
```

Stop here to inspect `selection.json` without executing upstream source. Review code before opting in. Use a nonprivileged sandbox without credentials or network access. Dependency fetching and cgo are disabled for package tests but **that is not a security sandbox**. Only the initial clones need network access. Subsequent commands use the three bare object stores, temporary directories and fresh output paths. The history tool does not change any upstream ref.

```sh
go run ./history -test-history -out ../.cache/replay
go run ./history -cross-check ../.cache/replay/selection.json -out ../.cache/replay/cross
go run ./history -late ../.cache/replay/runs.json -out ../.cache/replay/late
go test -count=1 ./...
go vet ./...
go test -race -count=1 ./...
go run -race ./history -test-history -out ../.cache/replay-race
```

The last two commands require cgo and a compatible C compiler for the **orchestrator**, not the historical tests. Compare the two `runs.json` files. To rebuild the CSVs with no extra packages, place `cross/audits.json` and `late/delivery.json` next to `runs.json` and run `python ../history_report.py ../.cache/replay`. With no argument, the script regenerates the published CSVs from saved logs. Use fresh output folders for additional runs.

## What each result measures

1. **Eligibility.** [Pins and selection](select.go) walk first-parent history, newest first, through two-parent merges only. Require one merge base and a change to at least one root non-test Go file on each side relative to that base. Stop at 12 qualifying merges per project or exhaustion. Of 69 inspected, 41 had an ancestor parent, three lacked two-sided changes, and 25 qualified. All exclusions are in [selection.json](../../history-results/selection.json). This is a convenience sample, not random or independent.
2. **Parallel replay.** [Two goroutines](replay.go) test separate snapshots of the real parent commits. Git computes a three-way candidate with `git merge-tree --write-tree`. Its conflicted output is never used as a valid tree. The coordinator alone publishes decisions to disposable refs, conditional on the original owner tree. Review retains that tree and leaves integration pending. A clean candidate is compared with the **entire recorded Git tree** only after decisions, including files outside the tested package. Exact match measures reconstruction, not correctness. The audit never merges into the real projects.
3. **Scope of testing.** [Probe](probe.go) exports root regular `.go` files, including tests, and supplies an isolated module with the canonical import path and `go 1.22` even for pre-module commits. It runs `go test -count=1 -timeout=30s -buildvcs=false -json .`, including default vet, with no dependency downloads. This is not historical CI: no original toolchain, subpackages, module directives, ancillary assets or alternate platforms. A package must finish successfully with at least one passing top-level test. Subtest failures block package success. Skips are not evidence of preservation. Compile/vet failures without a test verdict are unavailable, not passes. Distinct contexts can disagree even when a merge was correct.
4. **Rules.** `review` holds everything. `git` accepts clean candidates. `combined` counts those passing the merged suite alone (a retrospective comparison). `suite` also requires both parents green. `test_union` additionally requires every passing top-level parent test name to pass after merging. `functions` additionally checks changed Go functions, methods and tests against each side's formatted syntax without comments, keyed by file, name and receiver type. Deletions must remain deleted. This conservative proxy can flag valid refactors and misses variables, type declarations, call-site effects and behavior not captured by these tests. It changed no decisions beyond the name check here. Neither proxy elicits a human's intent.
5. **Separate behavioral audit.** [Cross-tests](audit.go) run the first parent's original tests on the topic implementation alone (counterfactual replacement), then each original suite separately on the merged implementation. The same root-file conventions apply. This uses **old tests**, not held-out ground truth. The five red topic suites in the 15-pair subset all come from pflag, including changed usage output or short-flag behavior. One uuid suite could not compile against the merged code. The post-hoc `cross_check` policy requires `functions` and both cross-tests. Its nine passing cases are selected by that criterion, not an independent validation. The gate and `combined` are scored from saved outcomes rather than additional ref writes.
6. **Timing stress test.** [Late publication](late.go) uses the 22 clean exact replays regardless of tests. One has no next first-parent commit at the pin. For each of the other 21, advance two disposable refs from parent one to the next commit **after** the historical merge. Deliver that merge late, writing unconditionally in one arm and supplying the original expected commit in the other. Read both refs back. The newer commit already contains the historical merge: a retry should re-read and check ancestry before doing more work. This is an imposed stale-delivery ordering; it is not Git's normal push behavior, a measured frequency or permanent object deletion. The outcome follows from Git's compare-and-swap semantics, not a new locking algorithm.

## Reading the evidence

The primary replay and completed `-race` replay produced byte-identical
`selection.json` and `runs.json` on the recorded system (LF line endings).
An initial instrumented attempt hit the 90-second outer process deadline
during narration generation. The complete retry used a four-minute process
limit with the same 30-second Go test timeout. The separate cross-tests and
late-publication checks are not part of that repeat.

The upstream `uuid` test `TestClockSeqRace` was skipped in some executions.
The cross-test audit counts packages, not individual tests or complete
behavioral coverage. Running the replay coordinator with `-race` does not
enable race instrumentation in its child test processes.

* [runs.json](../../history-results/runs.json): project and commit IDs, tests, skips, diagnostics, candidate and historical trees, decisions. `MissingTests` is bookkeeping only when execution is incomplete. A conflict has no valid candidate.
* [audits.json](../../history-results/audits.json): same merge IDs with current tests on stale code, current tests on merged code and topic tests on merged code. Null means no candidate. `unavailable` means no executable verdict.
* [delivery.json](../../history-results/delivery.json): actual delayed commit, actual next commit, changed Go paths and observed ref tips. Only `injected` rows count toward the timing comparison.
* [pairs.csv](../../history-results/pairs.csv): one row per pair. Policies are accept indicators (1 = would promote, 0 = review). `stale`, `owner` and `topic` refer to the three cross-tests, in that order. `tree_match` is blank for conflicts. [summary.csv](../../history-results/summary.csv) counts outcomes among accepted pairs only.

For any merge, use `https://github.com/<repo>/commit/<commit>` with the first two CSV columns. The public corpus contains merges that eventually landed, not rejected or abandoned work. Several share history. The analysis measures decisions and compatibility, not an error rate for a population, elapsed review time or the effect of a production rollout.
