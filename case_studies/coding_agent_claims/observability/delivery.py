"""Replay duplicate observations without collapsing genuine write attempts."""

import csv
import io
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from audit import NS, audit, require
from export_replay import pair, stamp

ROOT = Path(__file__).resolve().parent


def source(name):
    meta, *rows = map(
        json.loads, (ROOT / "traces" / f"{name}.atif-e.jsonl").read_bytes().splitlines()
    )
    require(meta["meta"]["document_type"] == "events", "expected ATIF events")
    return rows


class ConflictingDelivery(ValueError):
    pass


class MissingEvidence(ValueError):
    pass


def recover(deliveries):
    """Only for this experiment's event streams, before consolidation."""
    seen = {}
    recovered = []
    for row in deliveries:
        sid = row["session_id"]
        if row["type"] == "event":
            key = (sid, "event", row.get("trajectory_id"), row["event"]["event_id"])
        else:
            require(
                row["type"] == "extension" and row["extension"]["namespace"] == NS,
                "unsupported record",
            )
            # The simulator numbers destination operations across both writers.
            key = (sid, NS, row["extension"]["data"]["order"])
        payload = json.dumps(row, sort_keys=True, allow_nan=False)
        if key in seen:
            if seen[key] != payload:
                raise ConflictingDelivery(key)
            continue
        seen[key] = payload
        recovered.append(row)
    return recovered


def facts(rows):
    for row in rows:
        if row["type"] == "extension" and row["extension"]["data"]["kind"] == "write":
            yield row


def calls(rows):
    return {
        (r["trajectory_id"], a["action_id"]): r
        for r in rows
        if r["type"] == "event"
        for a in r["event"].get("step", {}).get("actions", [])
        if a["name"] == "publish_snapshot"
    }


def inspect(rows):
    clean = recover(rows)
    # A missing early commit can otherwise look like a bad revision at a later grant.
    destinations = {
        (f["trajectory_id"], f["extension"]["data"]["action_id"]) for f in facts(clean)
    }
    missing = calls(clean).keys() - destinations
    if missing:
        raise MissingEvidence(sorted(missing))
    _, body = pair(clean)
    (report,) = audit(body)
    return report


def challenge(rows, reference):
    require(inspect(rows) == reference, "unmodified replay mismatch")
    for fact in facts(rows):
        data = fact["extension"]["data"]
        key = (fact["trajectory_id"], data["action_id"])
        call = calls(rows)[key]
        # Simulate a second delivery of the request observation and its destination record.
        replay = rows + [deepcopy(call), deepcopy(fact)]
        require(inspect(replay) == reference, "replay changed the audit")

        missing = [r for r in rows if r is not fact]
        try:
            inspect(missing)
        except MissingEvidence as exc:
            require(exc.args[0] == [key], "incorrect missing action")
        else:
            raise AssertionError("certified a missing write")

        other = deepcopy(fact)
        other["extension"]["data"]["stored_lines"].append("unexpected")
        try:
            inspect(rows + [other])
        except ConflictingDelivery:
            pass
        else:
            raise AssertionError("silently resolved a conflict")
        yield {
            "session": fact["session_id"],
            "trajectory": key[0],
            "action": key[1],
            "disposition": data["disposition"],
            "observed_calls": reference["writes"] + 1,
            "recovered_calls": reference["writes"],
            "replay": "unchanged",
            "missing": "unknown",
            "conflict": "rejected",
        }


def retry_case():
    """Separate counterfactual file, not a new draw in the matched batch."""
    rows = source("q07-timeout")
    call, result, terminal, fact = rows[-4:]
    step, reply, write = deepcopy((call, result, fact))
    action = step["event"]["step"]["actions"][0]
    require(
        action["name"] == "publish_snapshot"
        and action["arguments"]["snapshot"] == ["B"],
        "unexpected fixture",
    )
    retry_id = action["action_id"] + "-retry"
    for row in (step, reply):
        row["event"]["event_id"] += "-retry"
        row["event"]["timestamp"] = stamp(8)
    step["event"]["step"]["content"][0]["action_id"] = retry_id
    action.update(action_id=retry_id, start_time=stamp(8))
    reply["event"]["action"].update(action_id=retry_id, end_time=stamp(8))
    data = write["extension"]["data"]
    data.update(action_id=retry_id, tick=8, order=data["order"] + 1)
    terminal["event"]["timestamp"] = stamp(8)
    return rows[:-2] + [fact, step, reply, write, terminal]


def build():
    sessions = defaultdict(list)
    for row in source("all"):
        sessions[row["session_id"]].append(row)
    reports = audit((ROOT / "traces/all.atif.jsonl").read_bytes())
    require({r["session"] for r in reports} == set(sessions), "session mismatch")
    checks = [
        trial
        for reference in reports
        for trial in challenge(sessions[reference["session"]], reference)
    ]
    require(
        len(checks) == sum(r["writes"] for r in reports), "incomplete write coverage"
    )
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(checks[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(checks)

    retry = retry_case()
    raw, body = pair(retry)
    (repeated,) = audit(body)
    original = inspect(sessions["q07-timeout"])
    require(
        repeated["writes"] == original["writes"] + 1
        and repeated["stored"] == original["stored"]
        and repeated["lost"] == original["lost"],
        "unexpected retry outcome",
    )
    require(
        inspect(retry + [retry[-4], retry[-2]]) == repeated,
        "replaying the retry changed the audit",
    )
    return {
        "challenges.csv": stream.getvalue().encode(),
        "retry.atif-e.jsonl": raw,
        "retry.atif.jsonl": body,
    }


if __name__ == "__main__":
    target = ROOT / "evidence"
    target.mkdir(exist_ok=True)
    files = build()
    for name, data in files.items():
        (target / name).write_bytes(data)
    print(
        len(files["challenges.csv"].splitlines()) - 1,
        "writes checked under all three changes",
    )
    print("Separate retry:", audit(files["retry.atif.jsonl"]))
