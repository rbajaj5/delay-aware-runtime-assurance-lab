# Three proposals, one Go function

[Watch the narrated replay](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/4356d415049338c9b13814d442105ebef13454ec/case_studies/coding_agent_claims/observability/two-green-checks.mp4) · [Captions](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/4356d415049338c9b13814d442105ebef13454ec/case_studies/coding_agent_claims/observability/two-green-checks.srt) · [Case study](../README.md)

**Question.** When the individual branches and every pair pass, does adding the
third branch expose a new failing test? Use the same named suite on A, B, C,
AB, AC, BC and ABC. Count a joint-only failure only if all six controls pass
and an upstream test fails on the combined tree. Do not turn missing tests,
build failures or process errors into evidence of a conflict.

## Results

[Repository screen](screen.csv) · [Per-triple results](groups.csv) · [All 119 subset slots](cells.csv)

Across 68,688 commits reachable from 11 pins, 369 triples shared a source
path and 17 met the stricter same-function rule. All 51 final merge attempts
were clean. For each triple the three orders produced the same tree.
**Leaving out any one branch changed the final function in all 17 groups.**
The 17 groups have 16 distinct joint bodies: the two Fiber groups have
different root trees but the same formatted `SendFile` body.

| Repository | Same-function groups | All seven snapshots passed | Shared body hit on all seven | Joint-only test failures |
|---|---:|---:|---:|---:|
| Prometheus | 9 | 4 | 4 | 0 |
| etcd | 5 | 3 | 1 | 0 |
| Fiber | 2 | 2 | 2 | 0 |
| json-iterator/go | 1 | 0 | 0 | Not evaluable |
| **Total** | **17** | **9** | **7** | **0 of 9** |

**No additional failure detected.** All nine complete groups passed every
subset. Requiring at least one hit inside the edited function on every subset
leaves seven groups with six distinct final function bodies. On ABC the two
Prometheus feature-flag suites each reached 7/42 blocks, the scrape and query
suites reached 15/17 and 32/38, and etcd compaction reached 19/25. This
stricter filter still does not establish that the changed lines were tested.

**Eight groups lack a verdict.** Two older etcd groups had missing dependencies
or a startup panic. The json-iterator suite aborted on every subset with
`invalid pointer found on stack`, including individual branches. Five
Prometheus `main` groups were screened and merged, but their command-package
tests were not run within the execution budget. They are not five failures.
The two smaller Prometheus suites and the feature-flag groups were completed
after narrowing the scope following initial build timeouts.

Across 119 subset slots there were 107 distinct checks: 57 passed, 14 were
unavailable, 7 aborted and 29 were not measured. Shared snapshots reuse the
same result. Repeats do not add to the sample size. A zero in `hit` with
`blocks=0` on an incomplete check means no usable coverage profile.

## How to read a group

In Fiber group 1, three mutually non-ancestral branch tips change different parts of
`(*DefaultRes).SendFile`: [attachment naming](https://github.com/gofiber/fiber/commit/35152e61279a5eefcffefcb66ca00a664ef6cf0b),
[path buffering](https://github.com/gofiber/fiber/commit/c7e3642cf26515316bb34760918d9b1b0ba7f381)
and [a compressed response's validator](https://github.com/gofiber/fiber/commit/b8455c44623cd07553e598aee3ed69bcaac8170a).
These are real commits, not a bug inserted for the demo. The agent roles and
their joint publication are a replay, not a record of three concurrent developers.

| Snapshot | A | B | C | AB | AC | BC | ABC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Passing top-level SendFile tests | 23 | 23 | 24 | 23 | 24 | 24 | 24 |

All seven had 23 passing names in common. A constant test selector does
not freeze the code inside a test. On ABC the suite covered **46 of 52**
instrumented blocks inside the edited function. In contrast, [etcd](etcd.json)
groups 3 and 4 also passed on every subset, but the selected tests covered
**0 of 44** and **0 of 116** blocks of `NewServer` on ABC. That is a test
coverage gap, not a demonstrated defect in etcd.

## Selection and checks

1. [Screen](../go/history/overlap.go) the pinned histories in `screen.csv`.
   Use the second parents of two-parent merges along the first-parent history.
   Index source paths that changed relative to the first parent, without
   rename detection. Skip `_test.go`, `.pb.go`, vendor and testdata. Require three
   incomparable tips and one best merge base per pair. The three bases may
   differ. Independently verify the 51 base comparisons with `git merge-base --all`.
2. Parse Go declarations at each tip and pair base. Require the same path,
   receiver type and function name. For each pair both bodies must differ
   from their base and from each other, using SHA-256 of Go-formatted bodies
   parsed without comments. Exclude `init` and blank names. This is syntactic,
   not semantic, and does not require overlap on one line or prove authorship.
3. [Three goroutines](../go/history/merge_batch.go) merge each clean pair with
   the remaining branch via `git merge-tree`, using real parents in temporary
   Git object stores. Check agreement of the three resulting root trees.
   The project JSON files store the function body hashes for AB, AC, BC, ABC
   in that order. In `groups.csv`, a letter in `changes_joint_body` means the
   final function differs when that branch is left out.
4. [Test workers](../go/history/same_tests.go) export regular files via Git
   archive, then run package-specific upstream tests on each distinct
   (project, tree, function) key. The exact test patterns and names are in
   [Fiber](fiber.json), [etcd](etcd.json), [Prometheus](prometheus.json) and
   [json-iterator](go.json). Report top-level tests, separately tracking skips.
   Count positive-statement coverage blocks inside the declaration. A hit
   does not guarantee execution of the changed lines or an assertion on them.
5. [Audit](../same_report.py) the pins, tree identities, seven cells per
   group, suites, passes, coverage and any retries. No estimated outcomes.
   Only a failed test on ABC after passing controls qualifies as a candidate;
   a real incident would also need repetition and diagnosis of the failure.

**What this cannot tell us.** First-parent merges select for branches that
made it through upstream review. Rejected changes, squash merges, renamed
functions and many interactions across functions are outside this screen.
Groups share code. The chosen test subsets are exploratory, not whole-repo CI.
The joint test is an extra check relative to pairwise testing, not a benefit
over existing CI on exactly the same combined tree. This is not a measured
production conflict rate, lost-edit rate, or proof that pairs are sufficient.

## Reproduce

From `observability`, with Python 3.10+ and assertions enabled, the following
requires no clones or network:

```sh
python same_report.py
python -m unittest test_same_report
```

For a fresh execution use a clean, disposable environment without secrets.
Review historical code before execution. The harness disables Go module
downloads during tests; it is not an OS sandbox. This run used Windows
amd64, Go 1.27.5, Git 2.55.0.windows.5, CGO off, GOMAXPROCS 4 per test
process, `-count=1 -vet=off -buildvcs=false -timeout=90s`, coverage, and
read-only modules or the historical GOPATH layout. The Go test timer
excludes compilation. The process budget includes compilation.

PowerShell, from `observability/go`, with fresh output directories:

```powershell
New-Item -ItemType Directory -Path ../.cache/history -Force
foreach ($row in Import-Csv ../same-function/screen.csv) {
    $name = $row.project.Split('/')[-1]
    git clone --bare --single-branch --no-tags "https://github.com/$($row.project).git" "../.cache/history/$name.git"
    go run ./history -overlap $name -out "../.cache/same-$name"
}
foreach ($name in 'fiber','etcd','go','prometheus') {
    go run ./history -same-tests $name -deps -workers 2 -out "../.cache/deps-$name"
}
go run ./history -same-tests fiber -workers 2 -out ../.cache/exec-fiber
go run ./history -same-tests etcd -workers 3 -out ../.cache/exec-etcd
go run ./history -same-tests go -workers 2 -out ../.cache/recheck-go
go run ./history -same-tests prometheus -only '8,9' -workers 3 -out ../.cache/scoped-prometheus
go run ./history -same-tests prometheus -only '1,2' -workers 3 -out ../.cache/feature-prometheus
go test -count=1 ./...
go test -race -count=1 ./...
go vet ./...
Set-Location ..
python same_report.py --cache .cache
python -m unittest test_same_report
```

The race check applies to the harness and needs a race-capable Go toolchain.
The first Prometheus job (`exec-prometheus`) stopped after four six-minute
process timeouts. Repeating those keys with `-retry ../.cache/exec-prometheus/checks.json`
into `../.cache/retry-prometheus` allowed 16 minutes per check. All four passed.
The feature-flag replay independently reran those keys and agreed, including
test names and block counts. The JSON retains both `timeouts` and `repeats`.
The commands above reproduce the selected suites, not machine-dependent cold
build timeouts. Optional additional runs: put Prometheus `-only '3,4,5,6,7'`
in `../.cache/main-prometheus` and any `-retry` of that run in
`../.cache/extended-prometheus` before regenerating tables. The unit tests
and film check the published counts, so they should flag changes.

Module availability, build budgets, OS and Go versions can change results.
See the [video instructions](../README.md#reproduce-the-narrated-replay) for
the separate narration and rendering steps.
