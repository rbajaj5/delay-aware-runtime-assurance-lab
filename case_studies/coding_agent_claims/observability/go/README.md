# Two writers, one file: Go replay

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
The two writers are simulated using an ordered event clock, not wall-clock
goroutine scheduling. They propose snapshots of a fictional `settings.py`.

| Policy | Accepted edits lost | B blocked at tick 12 | Patches to review | Total wait for B (ticks, capped) |
|---|---:|---:|---:|---:|
| Timeout | 6 | 0 | 0 | 48 |
| Wait for confirmation | 0 | 5 | 0 | 103 |
| Claim and revision guard | 0 | 0 | 6 | 48 |

These are 13 deliberately selected schedules per policy. Review time is
unmodeled. The guard changes who has to resolve a conflict; it does not
make testing or recovery free.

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
