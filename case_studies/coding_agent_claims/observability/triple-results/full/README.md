# Executable replay of all 339 historical triples

[Film and findings](../../README.md) | [Frozen selection and merge rules](../README.md) | [Go runner](../../go/history/full.go) | [Audit](../../full_report.py)

**Did a combined root package fail after every pair passed? No.** This test did not inject a change, a test or a failure. Public commit snapshots stand in for agent proposals. Their combination and queue order are simulated. These are not records of three developers submitting simultaneous changes.

| Same 339 groups | All pairs pass | ABC fails after passing pairs | All six smaller sets pass | ABC fails after passing six | Any ABC failure |
|---|---:|---:|---:|---:|---:|
| [Primary](summary.csv) / [rows](groups.csv) | 221 | 0 | 212 | 0 | 117 |
| [Cobra without test flags](summary-plain.csv) / [rows](groups-plain.csv) | 241 | 0 | 232 | 0 | 97 |
| [Also match dependency era](summary-era.csv) / [rows](groups-era.csv) | 326 | 0 | 317 | 0 | 12 |

The last two rows replace only Cobra's results. They are **post hoc environment checks**, not independent replications. The queue policy compares the same candidates: admit if AB, AC and BC pass versus also require ABC. In all three environments the policies make the same admission decisions. This measures test outcomes, not merged edit intent, throughput, waiting time or production incidents. No extra protection over ordinary CI testing the exact candidate was demonstrated.

## What ran

* [pflag](pflag.json): 205 groups, 340 trees. [uuid](uuid.json): 19 groups, 32 trees. [mux](mux.json): 10 groups, 27 trees. [cobra](cobra.json): 105 groups, 168 trees. The selection and every Git tree were reconstructed and compared to the previous snapshot before tests started. Each group has three incomparable commits, not necessarily one common merge base.
* Three goroutines replay (AB)+C, (AC)+B and (BC)+A. All three produced identical final trees within every group. Pair orientations were fixed. Each group contributes seven observed cells A, B, C, AB, AC, BC, ABC. There is no inferred all-absent base. This is a sparse table of outcomes, not tensor completion.
* Per-project goroutine pools execute tests in separate temporary directories. 2,373 cell results reused **567** distinct project/tree executions (386 pass, 181 fail, zero unavailable), keyed by exact full tree ID within that project and environment. The 387 distinct commit pairs gave 281 distinct pair trees. Of 224 distinct ABC trees, 167 were not already a single or pair tree anywhere in the same project. Tree reuse, shared ancestry and selection from integrated history prevent treating 339 as independent trials. No population rate is inferred.
* Windows amd64, Go 1.27.5, Git 2.55.0.windows.5. Test regular root-level Go files, including upstream tests, from Git archives. Temporary modules target Go 1.22. Local pinned dependencies only; cgo, module downloads and workspace mode off. Primary command: `go test -count=1 -timeout=30s -buildvcs=false -json -vet=off .`. Vet is separate from executing old tests. No repository-wide subpackage or upstream CI matrix coverage. The uuid suite skipped TestClockSeqRace on all 32 trees. One run per tree does not test for flakes.
* A pass in the primary run requires a successful package exit and at least one named pass. A failed package needs a named failure. No build-only, missing, or timed-out outcome counts as a pass. A single failure may stop a suite early; passed counts are not a fixed test denominator. Different snapshots can have different tests.
* In [group 3 of uuid](../uuid.json), TestScan failed on [C](https://github.com/google/uuid/commit/6a70b0ec9821d6240e8436d79b2972877cd2e930), AC, BC and ABC. It was visible before the joint test. In pflag groups 194 through 202, one single input (3f939ad5) failed TestPrintDefaults, yet every pair and ABC passed. The nine groups explain the difference between the pair and six-check denominators.

## Why repeat Cobra?

Cobra spans two clusters of 2015 code. With October pflag and ordinary Windows test invocation, every group had an earlier failure. One [historical command](https://github.com/spf13/cobra/blob/193b182195dad17ec904d4851f33e3ee3696bf07/command.go) checks the executable basename against `cobra.test`. A Windows `.exe` suffix can expose test flags to the command parser. This is a plausible mechanism, not a diagnosis for every failure.

1. [No arguments](cobra-plain.json): build with `go test -c -vet=off -buildvcs=false -o suite.exe -json .` and launch with an empty argument list and 30-second limit. All 168 suites rebuilt and ran. 41 trees passed, representing 20 fully passing groups. TestChildCommandFlags and TestFlagsBeforeCommand still failed on the 127 spring trees.
2. [Dependency sensitivity](cobra-era.json): repeat all 168 without flags. For 85 groups with all three commit dates before May 1, 2015, use April pflag `db78b3f` instead of October `08b1a58`. The 20 later groups keep October. No group straddles this boundary. All 168 trees passed. The older dependency was not recovered from a lockfile; it is a compatibility choice, not proof of the original build environment.

Only the library revision and invocation varied in these checks; no historical Go file was patched. Neither sensitivity run observes individual pass/skip counts: `Passed: -1` means unavailable count, not a negative number of passes. The primary and two additional Cobra executions total **903** package runs across four projects (567 + 168 + 168).

## Inspect or reproduce

Run `python full_report.py` in observability to regenerate all CSVs offline. Each CSV group number is one-based within the corresponding frozen project JSON. Use `Tips` in each run log to map input commits to trees, then look up `Checks` by tree ID. `new_failure_names` lists top-level failing names first observed at ABC, even when smaller packages failed for other reasons. None were observed. This cannot detect distinct bugs hidden behind one test name.

To run code, first review the [sandbox precautions](../../go/history/README.md) and prepare the pinned bare mirrors for pflag, uuid, mux, context and cobra in `observability/.cache/history`. From `observability/go` fetch the four remaining libraries if absent:

```sh
git clone --bare --single-branch --no-tags https://github.com/inconshreveable/mousetrap.git ../.cache/history/mousetrap.git
git clone --bare --single-branch --no-tags https://github.com/cpuguy83/go-md2man.git ../.cache/history/go-md2man.git
git clone --bare --single-branch --no-tags https://github.com/russross/blackfriday.git ../.cache/history/blackfriday.git
git clone --bare --single-branch --no-tags https://github.com/shurcooL/sanitized_anchor_name.git ../.cache/history/sanitized_anchor_name.git
```

Use a disposable, unprivileged offline environment for execution. Review all public sources first. The following run upstream code, not just Git. Output folders must be new.

```sh
go run ./history -full pflag -workers 6 -out ../.cache/sweep-pflag
go run ./history -full uuid -workers 3 -out ../.cache/sweep-uuid
go run ./history -full mux -workers 3 -out ../.cache/sweep-mux
go run ./history -full cobra -workers 4 -out ../.cache/sweep-cobra
go run ./history -full cobra -plain -workers 4 -out ../.cache/sweep-cobra-plain
go run ./history -full cobra -plain -era -workers 6 -out ../.cache/sweep-cobra-era
go test -count=1 ./...
go test -race -count=1 ./...
go vet ./...
```

From observability, `python full_report.py --cache .cache` imports the six fresh logs and **replaces** these results. Use a separate checkout for new runs. `python -m unittest discover -s .` checks the recorded outcomes and CSVs. Changes in platform, flags, test code or toolchain can change the results. The records contain commit pins and test summaries, not copies of upstream source code.
