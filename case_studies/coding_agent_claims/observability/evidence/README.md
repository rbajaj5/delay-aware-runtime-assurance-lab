# What an ATIF trace can establish

[Back to the case study](../README.md) · [Go replay](../go/README.md) ·
[Per-write results](challenges.csv) · [Counterfactual retry](retry.atif.jsonl)

## Three different kinds of identity

| Question | Observation in a synthetic fixture | Interpretation |
|---|---|---|
| Who started this worker? | Python 2.0.0 reported no parent for `rollout-worker`. [ShaDowYr21, Harbor #44](https://github.com/harbor-framework/atif/pull/44) reported `desk` and left both roots parentless. | A parent **thread ID** is not a rollout filename. Resolve the thread ID from the header before joining sessions. |
| Did two records mean two compactions? | Python 2.0.0 returned two compaction steps with no post-token counts. [robertnowell, #58](https://github.com/harbor-framework/atif/pull/58) returned one with source IDs `b` and `s`, the summary text and 720 tokens after compaction. | These were a boundary and a summary, not a replay or a second write. Preserve both source IDs. |
| Does passing format checks mean we know what was committed? | [rstagi, #57](https://github.com/harbor-framework/atif/pull/57) reported `duplicate-event-id` for the repeated request and `invalid-json` for malformed input. Removing the last destination record produced **no format finding**. | A valid trace can leave a write unresolved. The claims audit reports **unknown**. |

[Adapter outputs](../adapter_check.json) · [TypeScript findings](typescript.json)

These were three **open proposals when tested**, each at its own commit.
They are not one release or a combined patch. The tests compare complete
snapshots with the pinned Python package, not isolated causal effects.
The synthetic worker and compaction fixtures are separate from the two peer
writers. No real agent sessions, model outputs or private messages are used.

## How to read the delivery checks

For each of 69 writes, [Go](../go/delivery.go) and the [Python reference](../delivery.py)
perturb **one session at a time**. First they redeliver the request event and
destination observation. Then, separately, they remove that observation or
append a conflicting version of it. The three checks per write are not
207 independent operational trials.

- Event identity: session, trajectory, event ID. Destination identity:
  session, claims namespace, destination order. Identical records under
  the same identity count once; conflicting payloads stop reconstruction.
- An action ID and trajectory link the writer to the destination in that
  session. The audit checks the resource and ordered versions, not just the
  text. See the [original](../traces/q07-timeout.atif-e.jsonl) and
  [retry](retry.atif-e.jsonl) separately. A delivered success and proof
  of a durable effect are different observations.
- The audit assumes trusted IDs and complete records except for the injected
  faults. It cannot detect every unlogged operation. Deduplicating a log is
  not exactly-once execution or a lock on the destination.

## Optional independent checks

The [Go tests](../go/claims_test.go) do not download these sources.
To repeat the SDK comparisons, work from the parent `observability` directory
in an isolated Python 3.12 environment with the pinned requirements installed.
Use Node 24 with TypeScript support (tested on 24.24.0). The Python probes
create their own temporary fixtures. No npm package or live session directory
is needed.

Fetch the pinned public sources into an ignored cache with a POSIX shell:

```sh
mkdir -p .cache/harbor
fetch_sdk() {
  curl -fsSL "https://codeload.github.com/harbor-framework/atif/tar.gz/$1" \
    -o ".cache/harbor/$1.tar.gz" &&
  tar -xf ".cache/harbor/$1.tar.gz" -C .cache/harbor "atif-$1/sdks/$2/src"
}
fetch_sdk 7ce19d6b04e1649c5c2c7891eb5f0eafb1e78123 python
fetch_sdk c93bfb2ed9918b6b9657dc32e45ee796163b7c20 python
fetch_sdk ffb6ee72272a7b4e3e63b5cd966f34f626a610be typescript
```

Review the snapshots before running them. [Python adapter probe](../harbor_probe.py)
imports each in a separate process. [Node check](../check_streams.mjs)
compares whole buffers with 127-byte stream chunks. Each rewrites its
respective report. The optional schema check retrieves the public schemas
and validates locally.

```sh
python -I harbor_probe.py
node check_streams.mjs
python -m unittest discover -s . -v
python schema_check.py
```

To check a fresh Go export instead of the saved traces:

```sh
(cd go && go run . -out ../.cache/go-parity)
python -c "from pathlib import Path; from export_replay import checked; files=list(Path('.cache/go-parity').rglob('*.jsonl')); assert len(files)==16; print(len([checked(f.read_bytes()) for f in files]), 'SDK checks passed')"
python schema_check.py .cache/go-parity
node check_streams.mjs .cache/go-parity
```

The 16 exports passed the stock SDK, pinned schemas and TypeScript proposal.
The extra negative controls run in memory. No upstream sources or generated
binaries are included here.
