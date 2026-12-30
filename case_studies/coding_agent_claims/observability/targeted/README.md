# Can a generated Go test find a conflict that needs three edits?

[Watch the 2:08 replay](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/coding_agent_claims/observability/two-green-checks.mp4) · [Captions](../two-green-checks.srt) · [Case study](../README.md) · [17 groups](groups.csv) · [119 snapshots by group](cells.csv) · [Named outcomes and HTTP tags](observations.json)

**No three-edit-only failure observed.** A focused test did find an HTTP
cache validator problem that the selected project tests missed. The same
test found it in a pair and even in individual branches. No production
code was modified to make a test fail.

## Read the evidence without running the upstream projects

Open [cells.csv](cells.csv) and filter to `fiber-1`. The `example` field
gives two response tags and two byte counts, plain then gzip. With an
application-supplied `ETag: "queue"` on each request for `queue.txt`:

| Tree | Plain (7,680 bytes) | Gzip (69 bytes) | Generated tests passed |
|---|---|---|---:|
| A, B, AB | `"queue"` | `"queue"` | 84/96 each |
| C, AC, BC, ABC | `"queue"` | `W/"queue"` | 96/96 each |

The [test](fiber-1.go.txt) issues two in-process GETs, checks the body
after decoding and compares the raw representations. Equivalent content
does not permit reusing a **strong** tag across distinct encodings of the
resource ([RFC 9110, section 8.8.3.3](https://www.rfc-editor.org/rfc/rfc9110.html#section-8.8.3.3)).
The 12 red cases were six names times two download dispositions, with
gzip, the full file and a preset tag. Branch C already includes the
[upstream change to weaken the tag](https://github.com/gofiber/fiber/commit/b8455c44623cd07553e598aee3ed69bcaac8170a).
This is historical behavior under a specific application setup, not a
claim about current Fiber or a defect introduced by merging.

The [first pass](fiber-pilot.go.txt) compared the compressed tag against
the application input. A second run with actual plain responses reproduced
the same named verdicts on all 11 distinct Fiber trees. Only the second
run counts. The two groups have the same ABC function body.

For an offline consistency check, from [observability/go](../go/):

```sh
go run ./verifyqueue
```

This [standard-library program](../go/verifyqueue/main.go) reads the
pinned groups, generated tests and results. It checks source digests
(LF line endings), tree and function keys, tag comparisons and case names.
It does not clone, build or run the upstream projects. You can also read
the tables directly without executing any code. Consistency is not proof
of provenance or of the intended behavior. Independent confirmation
requires replaying the public code; neither maintainer access nor human
feedback was used to determine each pass or failure.

## Which results count?

The [previous screen](../same-function/) found 17 triples in 11 public Go
histories. They are recombined branches, not observed AI sessions.
Each changes the same function; three merge orders yield one final tree
per group. [Goroutines](../go/history/same_tests.go) consume a queue of
distinct (Git tree, function) jobs in disposable copies. Equal keys can
share evidence within a batch.

The [generator](../go/history/targeted.go) locates the shared declaration
in the combined Go syntax tree and selects a human-written contract by
file, receiver and method. It enumerates inputs, formats one test source
per group and reuses it on A, B, C, AB, AC, BC and ABC. Repository helpers
and dependencies can still differ. This is targeted test generation, not
automatic inference of developer intent. The generated suite runs separately
from the [earlier upstream tests](../same-function/cells.csv).

For each **named case** require the same inventory of cases, with complete
verdicts and no skips on all seven snapshots. A candidate must pass on all
three singles and all three pairs and fail on ABC. An unrelated earlier
failure cannot hide another case. A timeout, missing result or partial
panic is not a pass. This is a search for examples, not a random sample.

| Complete group | Generated inputs | Cases | Six controls pass | ABC blocks reached: upstream to generated |
|---|---|---:|---:|---:|
| [etcd 3](etcd-3.go.txt) | NewServer: bootstrap errors | 4 | 4 | 0 to 8 of 44 |
| [etcd 4](etcd-4.go.txt) | NewServer: invalid configuration and paths | 8 | 8 | 0 to 20 of 116 |
| [etcd 5](etcd-5.go.txt) | Compaction: batches, revisions, retained keys | 36 | 36 | 19 to 24 of 25 |
| [Fiber 1](fiber-1.go.txt) | SendFile: names, encodings, disposition, range, tag | 96 | 84 | 46 to 33 of 52 |
| [Fiber 2](fiber-2.go.txt) | Same contract, other trees | 96 | 84 | 46 to 33 of 52 |
| [Prometheus 8](prometheus-8.go.txt) | Restart scrape loops | 24 | 24 | 15 to 16 of 17 |
| [Prometheus 9](prometheus-9.go.txt) | Series visibility after deletions | 180 | 180 | 32 to 35 of 38 |
| Total | Group and case combinations | 444 | 420 | 0 ABC-only failures |

Five groups passed throughout. Every complete group reached its target
on all seven trees. For five, the union of covered ABC block spans overlaps
new-side lines from all three leave-one-out diffs (`diff_span_overlap` in
[groups.csv](groups.csv)). For the two constructors only A or B overlaps.
A span can include non-executable lines. This is not evidence that a single
case exercised all edits together. The 420 comparisons overlap and are
not 420 independent trials. No detection advantage over running these
same checks in ordinary pairwise CI was demonstrated.

**Ten groups remain inconclusive.** The two oldest etcd groups lacked
a dependency or aborted on startup. The json-iterator/go sweep panicked
on an empty map on all seven snapshots before completing five cases.
For Prometheus groups 1 and 2, 336 ordered flag triples were generated per
group. Three distinct jobs reached the 16-minute process limit during
cold builds (five slots including reuse); the batch was stopped. No
targeted run was attempted for the five other Prometheus main groups
3 through 7. There is no verdict for any of these ten.

## Reproduce

From `observability`, independently recompute the CSVs with Python 3.10+
and run the saved-data checks:

```sh
python target_report.py
python -m unittest test_target_report
```

For a fresh replay use a disposable, unprivileged environment with no
secrets. Review the code before running it. Prepare the public mirrors
and module cache using the clone, overlap and `-deps` steps in the
[previous protocol](../same-function/README.md). Disconnect networking
before executing upstream tests. The Go download restrictions are not
a sandbox. Neither a private repository nor an upstream write token is
needed. The original run used Windows amd64, Go 1.27.5, Git 2.55.0.windows.5,
CGO off for upstream tests, `-count=1`, `-run ^TestQueueTarget$`, a 90 s
Go test timer and a 16 min process limit including compilation.

From `observability/go` with fresh output folders:

```sh
go run ./history -targeted -same-tests fiber -only '1,2' -workers 2 -out ../.cache/target-pairtags
go run ./history -targeted -same-tests etcd -only '1,2,3,4,5' -workers 2 -out ../.cache/target-etcd
go run ./history -targeted -same-tests go -only '1' -workers 2 -out ../.cache/target-json
go run ./history -targeted -same-tests prometheus -only '8,9' -workers 2 -out ../.cache/target-storage
go run ./history -targeted -same-tests prometheus -only '1,2' -workers 3 -out ../.cache/target-flags
go test -count=1 ./...
go test -race -count=1 ./...
go vet ./...
cd ..
python target_report.py --cache .cache
```

The last history command can be expensive. Each completed job persists a
check; a warm build may finish more jobs than the recorded run. The race
check requires a race-capable toolchain and covers our harness, not upstream
snapshots. The collector expects all five batches, not the optional earlier
`target-fiber` pilot. Run it in a separate checkout to retain the original
records. [Film instructions](../README.md#reproduce-the-narrated-replay)
use the published counts and should flag changed results.
