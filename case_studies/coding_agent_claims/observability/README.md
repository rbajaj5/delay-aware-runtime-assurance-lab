# When both coding agents report success, did both changes survive?

[![Watch the narrated ATIF replay: two coding agents report success while the cache setting disappears.](two-green-checks.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/coding_agent_claims/observability/two-green-checks.mp4)

**[Watch: Two green checks, one lost edit (2:40)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/coding_agent_claims/observability/two-green-checks.mp4)**
· [English captions](two-green-checks.srt) · [Video source](trajectory_film.py)

See the first overwrite at **0:50**, match the two ATIF actions to the
file history at **1:02**, then replay the same handoff with an ownership
and revision check at **1:30**. Each agent reports what its own tool
returned. The lower strip shows the destination's recorded state.

**Four of the eight timeout runs with two successful write responses lost an
edit.** An error counter would miss all four. The queue-aware guard returned
more visible errors, yet lost no accepted edits. It still left six patches
to review.

[Watch the original 2:52 replay](../README.md) · [Open case 07: timeout](traces/q07-timeout.atif.jsonl) · [Open case 07: guarded](traces/q07-fenced.atif.jsonl) · [All 39 sessions](sessions.csv)

![Two agents, one file. A's claim expires while its base revision still matches. The timeout accepts its change, then B overwrites it. The guard rejects it for review.](case07.png)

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
pairs passed the SDK and JSON Schema checks. Examples are excerpts, not
additional trials. Validation of the file format is not verification of a
controller. This is a single-file snapshot model without Git merges, real
latencies, or review service. Missing lines are losses only because neither
writer was meant to delete a line. The schedules are not a prevalence estimate.

### Reproduce the narrated replay

The [film](trajectory_film.py) reads the consolidated case files and audits
the full batch for the count comparison. It reuses the first video's drawing
and local speech helpers. Each case pauses the simulated clock for narration.
The film is an illustration of these records, not a recording from a live
observability service. The agent names and voice are synthetic.

With the [original film dependencies](../README.md#rebuild-the-video),
run from this directory:

```sh
python trajectory_film.py --voice PATH_TO_KOKORO_ASSETS
python trajectory_film.py --preview
python trajectory_film.py --render
```

Outputs: a 1920 x 1080 H.264/AAC MP4 at 24 fps with burned-in English
captions, a separate SRT, and a PNG poster.
