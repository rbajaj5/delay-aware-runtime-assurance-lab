# Two coding agents, one file: when should a claim expire?

[![Watch the two agents edit settings.py under three claim policies](coding-agent-claims.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/coding_agent_claims/coding-agent-claims.mp4)

**[Watch the narrated MP4 · 2:52](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/coding_agent_claims/coding-agent-claims.mp4)**
| [Captions](coding-agent-claims.srt) | [Trace data](results.json) | [Replay code](replay.py)

**[ATIF v2.0: both agents got success responses. Which edit survived?](observability/README.md)**
| [Watch: Three coding agents, 339 Git triples and one injected control (2:30)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/coding_agent_claims/observability/two-green-checks.mp4)

Inspect the two trajectories and the destination's write history. In four
timeout runs, both write calls reported success but one accepted line vanished.

At **0:28**, watch the retry setting disappear. At **1:26**, the same late
write meets a queue-aware guard. At **2:16**, compare the testing work that
could follow each outcome. The six review requests are measured; the time
needed to resolve them is not.

A timer can tell a waiting agent when to start. It cannot tell the system
whether an earlier writer has stopped. **Can we let the next agent start
without giving two agents permission to overwrite each other?**

This small [Python replay](replay.py) runs three policies on the same 13
deliberately chosen schedules. It models a shared file updated by replacing
its contents, not a Git merge, a production service or an evaluation of any
specific coding tool. [All 39 traces and counts](results.json) are available.

## What changed

| Claim policy | Accepted edits later overwritten | B still waiting at tick 12 | Patches sent for review | Total B wait (ticks) |
|---|---:|---:|---:|---:|
| Reassign on timeout | 6 | 0 | 0 | 48 |
| Wait for completion receipt | 0 | 5 | 0 | 103 |
| Reassign on timeout, check ownership and revision at publication | 0 | 0 | 6 | 48 |

The guarded policy put **six patches into review** instead of silently
losing an accepted edit in each of those six schedules. It did not finish
those patches. Its waiting time matches timeout by design: both grant the
second claim on the same schedule. Wait stops at grant or at tick 12, so
103 ticks understates eventual waiting if blocked requests remain queued.
These stress cases do not estimate how often any outcome occurs in practice.

## Follow one handoff

| Tick | Timeout alone | Guarded publication |
|---:|---|---|
| 0 | A reads revision 0. | A reads revision 0 with ownership number 1. |
| 1 | B joins the queue. | B joins the queue. |
| 5 | A's claim expires. B reads revision 0. | B gets ownership number 2 and reads revision 0. |
| 7 | B publishes its line. | B publishes its line. |
| 8 | A resumes. Its old snapshot erases B's line. | The destination rejects A's outdated write. B's line stays; A's patch needs review. |

There is a second failure order. If A resumes at tick 6, *before* B
publishes, A can write while the base revision still matches. B's snapshot
can then erase A's line. This is why the model checks who owns the claim,
not just how old the file is. It tests the combined policy, not the marginal
effect of each check.

## Who bears the cost?

- **Runtime coordination:** Maintain the pending queue and issue a new
  ownership number on transfer. At the destination, accept a write only
  when both the ownership number and base revision are current, in one
  atomic operation. A client-side pre-check or an advisory lock alone
  cannot enforce this if writers can bypass it.
- **Testing and integration:** Timeout can leave an apparently successful
  change missing. A guard makes the conflict visible earlier, but someone
  still has to reconcile the patch and retest the result. Count review
  arrivals separately from reviewer minutes, reruns and eventual completion.
  The replay measures only the arrivals. A slow review queue can still
  become the bottleneck.
- **Formal verification:** Use the traces as regression cases and specify
  a property: after the destination grants ownership number 2, no write
  under number 1 may change the file. Check progress separately. These
  examples neither prove that property for an implementation nor establish
  that review will finish.

For an operation already in progress, such as a migration, changing a
claim cannot undo the effect. Reconcile the operation ID against a durable
record of its outcome. If still unknown, escalate after a bounded wait
instead of automatically repeating it. This is a proposed extension, not
an outcome of the file replay.

## Reproduce

From the repository root, with Python 3.10+ and no third-party dependencies:

```sh
python case_studies/coding_agent_claims/replay.py
python -m unittest discover -s case_studies/coding_agent_claims -v
```

A starts with an empty file. B arrives at tick 1 and needs two ticks after
grant. Each adds a distinct line to a private snapshot. A tries to publish at
tick 2, 4, 6 or 8. Its response arrives immediately, four ticks later, or
never. The thirteenth schedule is a crash before publication. The first and
third policies reassign at tick 5 if still waiting. All three advance on
earlier confirmation. The wait-only policy needs a successful completion
receipt, not a formal proof. The model assumes one authoritative destination,
no direct writes, no review service and no merge automation.

The same missing-receipt question motivated our
[simulated landing-pad study](../command_integrity/README.md). The file
experiment stands on its own. To estimate actual cost, replay anonymized
claim, renewal, write, receipt and handoff times, then measure patch review,
test reruns, recovery effort and unfinished work under each policy.

### Rebuild the video

The film uses the saved traces, with A and B illustrated by two lines in
`settings.py`. The simulation clock pauses and slows for narration. The
comparison uses the schedule with A writing at tick 8 and no receipt delay;
the missing-receipt example uses a tick-4 write. The full grid follows the
order of [results.json](results.json) within each policy. It does not model a
Git merge or test execution.

Run from this folder. The standard-library simulation above needs no film
dependencies. The film used Python 3.12, Pillow 12.1.1, NumPy, FFmpeg 8.1.1
with libx264 and AAC, and Windows Segoe UI and Consolas fonts. Local synthetic
English narration uses kokoro-onnx 0.7.0 with the af_heart voice. Supply the
directory containing kokoro-v1.0.onnx and voices-v1.0.bin. No speech service,
API key or recordings of people are needed.

```sh
python film.py --voice PATH_TO_KOKORO_ASSETS
python film.py --preview
python film.py --render
```

The preview is in `.film/preview.jpg`. The [renderer](film.py) produces an
MP4 with burned-in English captions, an SRT transcript and a PNG poster.
