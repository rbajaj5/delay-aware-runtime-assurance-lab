"""Export the existing replay as ATIF v2. No model calls or invented reasoning."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import atif

ROOT = Path(__file__).resolve().parent
NS = "io.github.rbajaj5.claims"
PATH = "settings.py"
ZERO = datetime(2000, 1, 1, tzinfo=timezone.utc)
LINES = {"A": "CACHE = True", "B": "RETRY = True"}


def stamp(t):
    return (ZERO + timedelta(seconds=t)).isoformat().replace("+00:00", "Z")


def events(sid, case, policy, trace, deadline):
    """Only trace entries and experiment settings are inputs, no outcome labels."""
    rows = []
    grants = {}
    state = []
    seq = 0

    def emit(t, who, **payload):
        nonlocal seq
        seq += 1
        row = dict(type="event", session_id=sid,
                   event=dict(event_id=f"{sid}-e{seq}", timestamp=stamp(t), **payload))
        if who:
            row["trajectory_id"] = f"{sid}-{who}"
        rows.append(row)

    def op(who, name):
        return f"{sid}-{who}-{name}"

    def call(t, who, name, **fields):
        aid = op(who, name)
        action = dict(action_id=aid, name=name, type="tool", start_time=stamp(t), **fields)
        emit(t, who, step=dict(source="agent", content=[dict(action_id=aid)],
                               actions=[action], stop_reason="tools"))

    def result(t, who, name, message, failed=False):
        patch = dict(action_id=op(who, name), end_time=stamp(t),
                     output=[dict(text=message)], errored=failed)
        if failed:
            patch["error"] = dict(code="STALE_WRITE", message=message)
        emit(t, who, action=patch)

    emit(0, None, session=dict(title=f"Case {case:02} / {policy}", extensions={
        NS: dict(case=case, policy=policy, horizon=deadline, synthetic=True,
                 clock="One synthetic second per tick; independent time origin per run.")}))
    for who in "AB":
        emit(0, who, trajectory=dict(agent=dict(name=f"simulated-writer-{who}"),
                                     title=f"Agent {who}: {LINES[who]}"))
    for order, (tick, who, kind, *values) in enumerate(trace):
        if kind == "queued" or (who == "A" and kind.startswith("granted")):
            call(tick, who, "request_claim", arguments=dict(path=PATH))
        if kind.startswith("granted"):
            epoch = int(kind.split()[-1])
            base = values[0]
            grants[who] = dict(path=PATH, epoch=epoch, base_revision=base,
                               snapshot=sorted(state + [who]))
            result(tick, who, "request_claim", f"Grant {epoch}; revision {base}")
            datum = dict(kind="grant", epoch=epoch, base_revision=base)
            target = "request_claim"
        elif kind == "published" or kind.startswith("rejected;"):
            call(tick, who, "publish_snapshot", arguments=grants[who],
                 canonical={"file_write": dict(path=PATH, operation="edit", scope="workspace")})
            if kind == "published":
                state = values[0]
            datum = dict(kind="write", disposition="accepted" if kind=="published" else "review",
                         stored_lines=state)
            target = "publish_snapshot"
            if who == "B":  # The source model specifies immediate B receipts.
                result(tick, who, target, "published")
                emit(tick, who, trajectory={"status": "completed"})
        elif kind.startswith("epoch 1 response:"):
            answer = kind.split(": ")[1]
            result(tick, who, "publish_snapshot", answer, answer=="rejected")
            emit(tick, who, trajectory={"status": "completed"})
            continue
        elif kind == "queued":
            continue
        else:
            raise ValueError(kind)
        # Destination evidence stays separate from the writer-visible response.
        rows.append(dict(type="extension", session_id=sid, trajectory_id=f"{sid}-{who}",
                         extension=dict(namespace=NS, data=dict(
                             order=order, tick=tick, path=PATH, action_id=op(who, target), **datum))))
    # A captured response ends the writer's turn, not necessarily a successful
    # publication. Unanswered operations stay open. Only the fault injector
    # knows whether silence is a crash, so do not infer it from a missing result.
    return rows


def encode(rows):
    return b"".join((json.dumps(r, separators=(",", ":"))+"\n").encode() for r in rows)


def checked(data):
    findings = atif.validate_bytes(data)
    if findings:
        raise ValueError([(f.rule_id, f.message, f.line) for f in findings[:5]])
    return atif.loads(data)


def pair(rows):
    meta = dict(schema_version="ATIF-v2.0", document_type="events")
    stream = encode([dict(type="meta", meta=meta), *rows])
    doc = atif.consolidate(checked(stream), create_time=stamp(0))
    body = atif.dumps(atif.hydrate(doc, recompute=False))
    checked(body)
    return stream, body


def build(data):
    counts = defaultdict(int)
    all_events = []
    files = {}
    for run in data["runs"]:
        policy = run["policy"]
        counts[policy] += 1
        case = counts[policy]
        sid = f"q{case:02}-{policy}"
        rows = events(sid, case, policy, run["trace"], data["horizon"])
        all_events.extend(rows)
        if case in (7, 10):
            files[sid] = pair(rows)
    files["all"] = pair(all_events)
    return {f"{key}.{ext}.jsonl": content for key, docs in files.items()
            for ext, content in zip(("atif-e", "atif"), docs)}


if __name__ == "__main__":
    files = build(json.loads((ROOT.parent / "results.json").read_text()))
    out = ROOT / "traces"
    out.mkdir(exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    print(f"{len(files)} validated ATIF documents under traces/")
