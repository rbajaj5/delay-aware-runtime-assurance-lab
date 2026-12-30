"""ATIF v2.0 training inputs and held-out event/trajectory replays."""

import argparse
import json
import sys
from datetime import datetime

from workload import KINDS, NS, ROOT, TEST, TRAIN, H, N, inputs

sys.path.insert(0, str(ROOT.parent / "coding_agent_claims" / "observability"))
from export_replay import checked, pair, stamp


def document(seed, arm, jobs, starts, frames):
    sid = f"personal-{arm}-{seed}"
    rows = []

    def emit(i, t, **payload):
        row = dict(
            type="event",
            session_id=sid,
            event=dict(event_id=f"{sid}-e{len(rows)}", timestamp=stamp(t), **payload),
        )
        if i is not None:
            row["trajectory_id"] = f"{sid}-a{i + 1:02}"
        rows.append(row)

    train = arm == "calibration"
    emit(
        None,
        0,
        session=dict(
            title=sid,
            extensions={
                NS: dict(
                    synthetic=True,
                    seed=seed,
                    policy=arm,
                    horizon=None if train else H,
                    workload="isolated service samples" if train else "outage",
                    clock="one synthetic second per tick",
                )
            },
        ),
    )
    actions = []
    for i, (z, a, k, d) in enumerate(jobs):
        emit(i, 0, trajectory=dict(agent=dict(name=f"Personal agent {i + 1:02}")))
        actions.append((a, 0, i))
        if train or starts[i] >= 0:
            actions.append((a + d if train else starts[i], 1, i))
    for t, stage, i in sorted(actions):
        uid = f"{sid}-call-{i}"
        z, _, k, _ = jobs[i]
        if stage == 0:
            action = dict(
                action_id=uid,
                type="tool",
                start_time=stamp(t),
                name="run_isolated" if train else "request_workspace",
                arguments=dict(agent=i, workspace=z, job=KINDS[k]),
            )
            emit(
                i,
                t,
                step=dict(
                    source="agent",
                    actions=[action],
                    content=[dict(action_id=uid)],
                    stop_reason="tools",
                ),
            )
        else:
            emit(
                i,
                t,
                action=dict(
                    action_id=uid,
                    end_time=stamp(t),
                    errored=False,
                    output=[dict(text="finished" if train else "granted")],
                ),
            )
            emit(i, t, trajectory=dict(status="completed"))
    for f in frames:
        rows.append(
            dict(type="extension", session_id=sid, extension=dict(namespace=NS, data=f))
        )
    return pair(rows)


def tick(ts):
    return int(
        (
            datetime.fromisoformat(ts.replace("Z", "+00:00"))
            - datetime.fromisoformat(stamp(0).replace("Z", "+00:00"))
        ).total_seconds()
    )


def calibrate():
    samples = []
    for seed in TRAIN:
        # Isolated calibration tasks, no queue or censoring; only parse the
        # client tool timestamps and type from the consolidated document.
        jobs, _ = inputs(seed, "clean")
        _, body = document(seed, "calibration", jobs, None, [])
        for row in map(json.loads, body.splitlines()):
            if row["type"] != "step":
                continue
            (a,) = row["step"]["actions"]
            assert a["name"] == "run_isolated" and not a.get("errored")
            k = KINDS.index(a["arguments"]["job"])
            d = tick(a["end_time"]) - tick(a["start_time"])
            assert d > 0
            samples.append([seed, a["arguments"]["agent"], k, d])
        if seed == TRAIN.start:
            (ROOT / "traces/calibration.atif.jsonl").write_bytes(body)
    assert len({(s, i) for s, i, _, _ in samples}) == len(TRAIN) * N
    (ROOT / "calibration.json").write_bytes(
        (json.dumps(sorted(samples)) + "\n").encode()
    )
    print(len(samples), "completed ATIF training calls")


def replay():
    data = json.loads((ROOT / "results.json").read_bytes())["example"]
    assert data["seed"] == TEST.start
    for arm, run in data["arms"].items():
        docs = document(data["seed"], arm, data["jobs"], run["start"], run["frames"])
        for kind, body in zip(("atif-e", "atif"), docs):
            file = ROOT / f"traces/{arm}.{kind}.jsonl"
            file.write_bytes(body)
            checked(file.read_bytes())
        print(arm, "both ATIF documents validated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["calibrate", "replay", "validate"])
    args = parser.parse_args()
    (ROOT / "traces").mkdir(exist_ok=True)
    if args.mode == "validate":
        for p in sorted((ROOT / "traces").glob("*.jsonl")):
            checked(p.read_bytes())
            print("validated", p.name)
    else:
        {"calibrate": calibrate, "replay": replay}[args.mode]()
