"""Two coding agents, one shared file. Synthetic schedules, no real writes.

python replay.py          # save the individual traces and a summary
"""
import json
from pathlib import Path

TTL, HORIZON, ARRIVAL, SERVICE = 5, 12, 1, 2
POLICIES = ("timeout", "proof_only", "fenced")


def run(policy, finish, delay):
    # A starts at t=0 with an empty file. B wants to add a different line at t=1.
    # A completion receipt can be delayed or lost. B's receipt is immediate.
    response = None if finish is None or delay is None else finish + delay
    revision, epoch = 0, 1
    lines, accepted, review = set(), set(), []
    pending = {"A": (1, 0, {"A"})}
    start = None
    trace = [[0, "A", "granted epoch 1", 0]]

    def write(agent):
        nonlocal revision, lines
        token, base, patch = pending.pop(agent)
        # Single authoritative, atomic compare-and-write. No direct bypass.
        if policy == "fenced" and (token != epoch or base != revision):
            review.append(agent)
            trace.append([t, agent, "rejected; preserve patch for review"])
            return
        lines = patch
        accepted.add(agent)
        revision += 1
        trace.append([t, agent, "published", sorted(lines)])

    for t in range(HORIZON + 1):
        if t == ARRIVAL:
            trace.append([t, "B", "queued"])
        # For ties, process A's write, then delivery, then new grants.
        if t == finish:
            write("A")
        if t == response:
            outcome = "published" if "A" in accepted else "rejected"
            trace.append([t, "A", "epoch 1 response: " + outcome])
        if t >= ARRIVAL and start is None and (
            (t == response and "A" in accepted) or (policy != "proof_only" and t == TTL)
        ):
            start = t
            epoch += 1
            pending["B"] = (epoch, revision, lines | {"B"})
            trace.append([t, "B", "granted epoch 2", revision])
        if start is not None and t == start + SERVICE:
            write("B")
    return dict(policy=policy, a_write_attempt_tick=finish, a_response_tick=response,
                b_wait_ticks=(HORIZON if start is None else start) - ARRIVAL,
                b_blocked=start is None, review=review,
                accepted_but_overwritten=sorted(accepted - lines),
                final_lines=sorted(lines), trace=trace)


def main():
    schedules = [(end, lag) for end in (2, 4, 6, 8) for lag in (0, 4, None)]
    schedules.append((None, None))  # crash before publishing
    rows = [run(p, *case) for case in schedules for p in POLICIES]
    summary = {}
    for policy in POLICIES:
        arm = [r for r in rows if r["policy"] == policy]
        summary[policy] = dict(schedules=len(arm),
            lost_accepted_edits=sum(len(r["accepted_but_overwritten"]) for r in arm),
            blocked_at_horizon=sum(r["b_blocked"] for r in arm),
            rejected_for_review=sum(len(r["review"]) for r in arm),
            total_b_wait_ticks_capped=sum(r["b_wait_ticks"] for r in arm))
    assert run("timeout", 8, 0)["accepted_but_overwritten"] == ["B"]
    assert run("timeout", 6, 0)["accepted_but_overwritten"] == ["A"]
    assert run("proof_only", 4, None)["b_blocked"]
    assert run("fenced", 4, None)["final_lines"] == ["A", "B"]
    assert run("fenced", 8, 0)["review"] == ["A"]
    assert all(not r["accepted_but_overwritten"] for r in rows if r["policy"] != "timeout")
    result = dict(scope="Synthetic stress cases, not measured workloads or failure rates.",
                  expiry=TTL, horizon=HORIZON, b_arrival=ARRIVAL, b_service=SERVICE,
                  summary=summary, runs=rows)
    Path(__file__).with_name("results.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
