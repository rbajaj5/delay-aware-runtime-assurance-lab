# Three-agent replay: protocol and evidence

**Follow-up: [executable tests on all 339 groups, no injected failures](full/README.md).**
The 12-group pilot and separate control below are retained for comparison.

[Film and findings](../README.md) · [Count table](summary.csv) · [Go code](../go/history/) · [Recalculate](../triple_report.py)

## Selection and scope

[Primary screen](triples.json): the previous study's three histories plus gorilla/mux. [Additional Git-only screen](expanded.json): go-chi/chi and spf13/cobra, added after observing no three-way text conflicts in 234 groups. The additional screen found 105 eligible groups, below its 300-per-project bound. Each file contains the pinned repository tip, unique parent pool size and exact three input commits and three pairwise merge bases per group. Use `https://github.com/<project>/commit/<tip>` for a source snapshot. No upstream repository was edited.

* [Selection](../go/history/triads.go) collects unique parents of two-parent merges on first-parent history, newest merge first, parent one before parent two. Enumerate triples by increasing indices. Every pair must be incomparable by ancestry, have one best common ancestor and have distinct root implementation file/blob sets from each other and from that ancestor. This does not require the three bases to be equal. "Implementation" here means root-level non-test Go files, not a guarantee the functions changed semantically.
* These are counterfactual combinations of landed histories, not observed three-person PRs. Their ancestry, reuse and prior integration select for compatibility. 339 groups share 387 distinct pairs. They are not independent draws. Two repositories had no qualifying group. No rate for a population of future merges is estimated.
* [Replay](../go/history/merge_batch.go) uses Git's actual `merge-tree --write-tree --stdin`. Each clean pair becomes a disposable two-parent commit. For each group with all pairs clean, three goroutines independently run (AB)+C, (AC)+B and (BC)+A with separate Git object directories to avoid simultaneous writes to identical loose objects on Windows. Pair orientations are fixed, not all six permutations. A miss means a new conflict after clean pairs. Different clean final trees would be a separate order warning. Neither occurred. Raw results: [pflag](pflag.json), [uuid](uuid.json), [mux](mux.json), [cobra](cobra.json). Each row has input commits, three pair trees and three final trees in that order. Trees are local replay objects, not necessarily upstream commits.

## Executable sample

Both Git-only screens (`-triples` and `-expand`) were repeated with `go run -race`. The two selection files and four Git outcome files matched byte for byte. This repeat does not include the historical package executions. The injected control also ran with the race detector on the coordinator.

For each nonempty primary repository the [test runner](../go/history/triad_tests.go) takes the first four groups with passing pairwise Git checks, before considering test status. It tests the three original snapshots concurrently, then their three pair trees concurrently, then the (AB)+C tree, reusing measurements for repeated identifiers within a project. All three final trees matched in each group. The order of `Nodes` is A, B, C, AB, AC, BC, ABC. The test harness uses the same isolated root-package procedure as the [two-parent experiment](../go/history/README.md): a fresh module, default vet checks, cgo disabled, no dependency downloads, no historical CI or full repository test coverage. Counts are passing top-level tests, not assertions. Go 1.27.5 and Git 2.55.0.windows.5 on Windows amd64.

| Root-package run | All seven pass | Earlier failure | Incomplete | Only ABC fails |
|---|---:|---:|---:|---:|
| [pflag](pflag-tests.json), [uuid](uuid-tests.json), [mux](mux-tests.json), default | 5 | 0 | 7 | 0 |
| pflag unchanged; [uuid](uuid-compat.json) and [mux](mux-compat.json) compatibility rerun | 9 | 3 | 0 | 0 |

The seven incomplete groups are not successes. After observing old format-string vet errors and a missing dependency, we turned off vet for both legacy packages and supplied [gorilla/context at this pin](https://github.com/gorilla/context/commit/6a490e2f9d5230449188a699ba53618c3364b26d) to mux. This sensitivity run is not evidence the original configuration passed. Three uuid groups had `TestScan` failures at single and pair level, two of them also at ABC. Therefore only nine groups provided a green baseline for a new triple-only failure. Skipped tests are retained. No executable claim about the other 327 groups.

## A controlled three-way interaction

[Control source](../go/history/control.go) · [Cells and destination refs](control.json) · [Upstream pflag](https://github.com/spf13/pflag/tree/db39167e52b6b5752418474a9c37159ce659f317)

We supplied three synthetic changes to an integration test harness on the pinned, unmodified library. This replaces a generic capacity-limit example with a direct API interaction. A and B register `log-level` and `log_level`. C makes both names normalize to `log-level`. Installation order is fixed: configure the flag set, then register A and B. Arrival order affects which patch waits, not call order. A recovered duplicate-registration panic fails `TestJointRegistration`. The combined suite still passes 220 other tests.

For binary edit indicators, `T[a,b,c]` records a measured passing package (1) or a measured failure (0). No values are inferred. All eight subsets were executable. The measured truth table in this control is `1 - a*b*c`: every proper subset passes. A pair-only rule sees only the three two-edit cells. It cannot distinguish this table from an all-passing one. The group rule also requires the ABC result. The experiment uses an explicit table, not tensor completion or a learned model.

For all six arrivals the coordinator starts each policy ref at the tree of the first two changes and uses an expected-tree check when promoting. The pair-only arm promotes the failing combination. The group arm keeps the pair and holds the last change for review. We read the refs back. This is **one** injected interaction, not six independent failures. The check costs one additional group test beyond the pair jobs and leaves one unresolved change. No benefit over conventional CI that tests the same final tree is established.

## Reproduction

Use the [existing installation and isolation precautions](../go/history/README.md). The following commands assume the first three bare mirrors already exist in `observability/.cache/history`. Run from `observability/go`. Download only the additional public mirrors needed:

```sh
git clone --bare --single-branch --no-tags https://github.com/gorilla/mux.git ../.cache/history/mux.git
git clone --bare --single-branch --no-tags https://github.com/gorilla/context.git ../.cache/history/context.git
git clone --bare --single-branch --no-tags https://github.com/go-chi/chi.git ../.cache/history/chi.git
git clone --bare --single-branch --no-tags https://github.com/spf13/cobra.git ../.cache/history/cobra.git
go run ./history -triples -out ../.cache/screen3
go run ./history -expand -out ../.cache/more3
```

The next three runs **execute upstream Go code**. Review it first and run in a disposable, unprivileged offline sandbox. Use new output folders. Do not use untrusted mirrors.

```sh
go run ./history -triples -test-history -out ../.cache/executable3
go run ./history -legacy -out ../.cache/compat3
go run -race ./history -control -out ../.cache/positive3
go test -count=1 ./...
go test -race -count=1 ./...
go vet ./...
python ../triple_report.py
```

The race detector needs a supported C compiler and instruments the runner, not external Git processes or child tests. The Python command verifies the **published** records here and rewrites summary.csv, not the new cache. Compare fresh JSON to the corresponding files here: `-legacy` emits `uuid-tests.json` and `mux-tests.json`, published as `uuid-compat.json` and `mux-compat.json`. The second Git screen runs no upstream tests. A conflict, unavailable check or unobserved cell is not a passing test.
