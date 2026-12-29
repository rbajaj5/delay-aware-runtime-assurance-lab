"""Inspect our two-writer ATIF profile, without opening results.json or the simulator."""
import csv
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NS = "io.github.rbajaj5.claims"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def inspect_session(records):
    session, = [r for r in records if r["type"] == "session"]
    sid = session["session_id"]
    settings = session["session"]["extensions"][NS]
    actors = {r["trajectory_id"]: r["trajectory"]["agent"]["name"].split("-")[-1]
              for r in records if r["type"] == "trajectory"}
    require(sorted(actors.values()) == ["A", "B"], "need one trajectory per writer")
    actions, facts = {}, []
    for r in records:
        if r["type"] == "step":
            for a in r["step"].get("actions", []):
                key = (r["trajectory_id"], a["action_id"])
                require(key not in actions, "duplicate action")
                actions[key] = a
        if r["type"] == "extension" and r["extension"]["namespace"] == NS:
            facts.append((r["trajectory_id"], r["extension"]["data"]))

    # Receipts are observations, not the authoritative order of updates.
    claims = {actors[k[0]]: a for k,a in actions.items() if a["name"] == "request_claim"}
    require(set(claims) == {"A", "B"}, "incomplete claim actions")
    writes = {k:a for k,a in actions.items() if a["name"] == "publish_snapshot"}
    replies = [a for a in writes.values() if a.get("output")]
    errors = sum(a["errored"] for a in replies)
    epoch = revision = 0
    stored = set()
    grants, seen, overwrites, review, violations, rejected, late = {}, set(), [], [], [], [], []
    stale_matching = 0
    last_order, last_time = -1, -1
    for tid, fact in sorted(facts, key=lambda item:item[1]["order"]):
        tick = fact["tick"]
        require(last_order < fact["order"] and last_time <= tick <= settings["horizon"],
                "ambiguous destination ordering")
        last_order, last_time = fact["order"], tick
        key = (tid, fact["action_id"])
        require(key in actions and key not in seen, "unknown or repeated destination event")
        seen.add(key)
        writer, action = actors[tid], actions[key]
        args = action["arguments"]
        require(fact["path"] == args["path"] == "settings.py", "wrong resource")
        if fact["kind"] == "grant":
            require(action["name"] == "request_claim" and fact["base_revision"] == revision
                    and fact["epoch"] > epoch, "inconsistent grant")
            epoch = fact["epoch"]
            grants[writer] = tick, epoch, revision
            continue
        require(fact["kind"] == "write" and key in writes and writer in grants, "unmatched write")
        require(action["canonical"]["type"] == "file_write", "expected file write")
        require((args["epoch"], args["base_revision"]) == grants[writer][1:], "wrong claim")
        outdated = args["epoch"] != epoch
        after = set(fact["stored_lines"])
        accepted = fact["disposition"] == "accepted"
        require(accepted or fact["disposition"]=="review", "unknown disposition")
        if action.get("output"):
            require(action["errored"] != accepted, "response disagrees with destination")
        if outdated and args["base_revision"] == revision:
            stale_matching += 1
        if accepted:
            if outdated:
                violations.append(tick)
            if args["base_revision"] != revision:
                late.append(tick)
            require(after == set(args["snapshot"]), "wrong stored snapshot")
            overwrites.extend(sorted(stored - after))
            stored = after
            revision += 1
        else:
            require(stored == after, "rejected write modified file")
            rejected.append(tick)
            review.append(writer)
    expected = {k for k,a in actions.items() if k in writes or a.get("output")}
    require(seen == expected and "A" in grants, "missing destination evidence; outcome unknown")
    start = datetime.fromisoformat(claims["A"]["start_time"].replace("Z", "+00:00"))
    b = datetime.fromisoformat(claims["B"]["start_time"].replace("Z", "+00:00"))
    wait = grants.get("B", (settings["horizon"],))[0] - int((b-start).total_seconds())
    return dict(session=sid, case=settings["case"], policy=settings["policy"],
                writes=len(writes), errors=errors, unanswered=len(writes)-len(replies),
                two_successes=int(len(replies)==2 and not errors),
                stale_grant_accepted=violations[0] if violations else None,
                stale_base_accepted=late[0] if late else None,
                old_grant_matching_base=stale_matching,
                lost="".join(overwrites), review="".join(review),
                blocked=int("B" not in grants), wait=wait, stored="".join(sorted(stored)))


def audit(data):
    meta,*records = map(json.loads, data.splitlines())
    require(meta["meta"]["schema_version"] == "ATIF-v2.0" and
            meta["meta"]["document_type"] == "trajectories", "need consolidated ATIF v2")
    sessions = defaultdict(list)
    for r in records:
        sessions[r["session_id"]].append(r)
    return [inspect_session(sessions[s]) for s in sorted(sessions)]


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["policy"]].append(row)
    for policy, arm in groups.items():
        def count(key):
            return sum(row[key] for row in arm)
        yield dict(policy=policy, sessions=len(arm), write_attempts=count("writes"),
                   error_receipts=count("errors"), no_receipt=count("unanswered"),
                   both_returned_success=count("two_successes"),
                   loss_despite_two_successes=sum(r["two_successes"] for r in arm if r["lost"]),
                   old_claim_fresh_base=count("old_grant_matching_base"),
                   old_claim_accepted=sum(r["stale_grant_accepted"] is not None for r in arm),
                   lost_edits=sum(len(r["lost"]) for r in arm),
                   review=sum(len(r["review"]) for r in arm),
                   blocked=count("blocked"), total_capped_wait=count("wait"))


if __name__ == "__main__":
    rows = audit((ROOT/"traces/all.atif.jsonl").read_bytes())
    totals = list(summary(rows))
    for name, data in [("sessions",rows), ("policies",totals)]:
        with (ROOT/f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    print((ROOT/"policies.csv").read_text())
