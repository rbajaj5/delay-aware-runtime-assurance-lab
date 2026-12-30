"""Narrated film from consolidated ATIF replays and matched results."""

import json
import sys
from functools import lru_cache

from narration import CUES
from workload import NS, ROOT

sys.path.insert(0, str(ROOT.parent / "coding_agent_claims" / "observability"))
import trajectory_film as media
from trajectory_film import art, dot, label, line, rect, text

media.CUES = art.CUES = CUES
media.CACHE = art.CACHE = ROOT / ".film"
media.STEM = ROOT / "who-can-write"
media.MOVIE_TITLE = (
    "Who can write? Personal agents, ATIF v2.0 and queue-aware verification"
)
if __name__ == "__main__" and "--voice" in sys.argv:
    media.main()
    raise SystemExit

DATA = json.loads((ROOT / "results.json").read_bytes())
OUT = DATA["modes"]["outage"]
FIT = DATA["fit"]
INK = "#10263c"
NAVY = "#10283c"
BLUE = "#215bd6"
TEAL = "#03745e"
MINT = "#d5f5e9"
ICE = "#e0edff"
RED = "#bd3840"
PINK = "#fce3df"
WHITE = "#ffffff"
GRAY = "#4c6577"
LIGHT = "#afc8db"
PALE = "#e6edf2"
GOLD = "#ffca70"
GREEN = "#72f2c5"
NAMES = {
    "hold": "Wait for reports",
    "timeout": "Four-tick timer",
    "predict": "Model alone",
    "oldest": "Oldest first",
    "empirical": "Masked lookup",
    "tensor": "Tensor + guard",
    "full": "Full lookup",
}
COLORS = {
    "hold": GRAY,
    "timeout": RED,
    "predict": "#ab510d",
    "oldest": "#5656ac",
    "empirical": BLUE,
    "tensor": TEAL,
    "full": "#235778",
}


def read(arm):
    rows = [
        json.loads(r)
        for r in (ROOT / f"traces/{arm}.atif.jsonl").read_bytes().splitlines()
    ]
    calls = {}
    frames = {}
    for row in rows:
        if row["type"] == "step":
            (act,) = row["step"]["actions"]
            info = act["arguments"]
            calls[info["agent"]] = dict(
                info,
                arrival=int(act["start_time"][17:19]),
                start=int(act["end_time"][17:19]) if act.get("output") else -1,
            )
        if row["type"] == "extension" and row["extension"]["namespace"] == NS:
            data = row["extension"]["data"]
            frames[data["tick"]] = data
    return calls, frames


RUN = {a: read(a) for a in NAMES}


def verify():
    assert DATA["example"]["seed"] == 61001
    for a, (calls, records) in RUN.items():
        assert [records[t] for t in range(48)] == DATA["example"]["arms"][a]["frames"]
        assert [calls[i]["start"] for i in range(48)] == DATA["example"]["arms"][a][
            "start"
        ]
        assert len(done(a, 48)) == OUT["metrics"][a]["completed"][0]
    assert all(intervals(a)[0] == (6, 13) for a in ("timeout", "tensor"))
    assert intervals("timeout")[1] == (10, 13) and intervals("tensor")[1] == (13, 16)
    assert [RUN["tensor"][1][t]["probe"] for t in (10, 13, 15, 16)] == [
        [46],
        [11],
        [32],
        [32],
    ]
    assert [RUN["tensor"][1][t]["grants"] for t in (10, 13, 15, 16)] == [
        [4],
        [32],
        [],
        [1],
    ]
    assert OUT["means"]["predict"]["any_violation"] == 25
    assert OUT["means"]["timeout"]["any_violation"] == 512
    assert [
        round(OUT["tensor_minus"][a]["delta"], 2) for a in ("oldest", "empirical")
    ] == [0.73, 0.12]
    assert all(
        OUT["means"][a]["checks"] == 15 for a in ("tensor", "oldest", "empirical")
    )
    assert all(OUT["metrics"][a]["completed"][0] == 43 for a in ("oldest", "tensor"))


def done(arm, t):
    return {i for k in range(t) for i in RUN[arm][1][k]["audit"]["finished_at_end"]}


def intervals(arm):
    jobs, frames = RUN[arm]
    return [
        (
            jobs[i]["start"],
            next(t + 1 for t in frames if i in frames[t]["audit"]["finished_at_end"]),
        )
        for i in (11, 32)
    ]


def header(section, heading, detail):
    rect(0, 0, 1920, 1080, "#f5f8fa")
    rect(0, 0, 1920, 80, NAVY)
    rect(65, 26, 8, 29, GREEN)
    text(93, 40, "AGENT OBSERVABILITY    /    " + section, 26, WHITE, "b")
    text(1852, 40, "SYNTHETIC REPLAY    /    ATIF v2.0", 25, LIGHT, "c", "rm")
    text(67, 153, heading, 61, INK, "h", width=1775)
    text(70, 225, detail, 33, GRAY, width=1760)


def note(s, fg=WHITE):
    rect(68, 783, 1784, 81, NAVY, 8)
    text(960, 822, s, 32, fg, "b", "mm", 1698)


def agent(x, y, i, color, rad=33):
    dot(x, y, rad, color)
    text(x, y - 2, f"{i + 1:02}", int(rad * 0.84), WHITE, "c", "mm")


def start(step):
    header(
        "01    /    THE POLICY",
        "Who can write?",
        "48 independent personal agents   /   4 shared workspaces   /   1 writer per workspace",
    )
    if not step:
        for x, i in ((300, 11), (1550, 32)):
            agent(x, 432, i, BLUE if i == 11 else "#6557b1", 76)
            text(x, 566, "Agent " + str(i + 1), 45, INK, "b", "mm")
            label(x - 100, 645, "GRANTED", TEAL, MINT, 200)
        for x, sign in [(400, 1), (1450, -1)]:
            end = 680 if sign == 1 else 1240
            line(x, 442, end, 442, color=GRAY, width=6)
            line(
                end - 20 * sign,
                426,
                end,
                442,
                end - 20 * sign,
                458,
                color=GRAY,
                width=6,
            )
        rect(713, 311, 495, 374, NAVY, 14)
        text(961, 382, "WORKSPACE  D", 31, LIGHT, "c", "mm")
        text(961, 488, "2 writers", 76, WHITE, "h", "mm")
        text(961, 596, "Capacity: 1", 40, "#ffaaa3", "b", "mm")
        note("Both tool calls succeeded. The shared policy failed at tick 10.", GOLD)
    else:
        jobs = RUN["tensor"][0]
        for z in range(4):
            x = 70 + 448 * z
            group = [i for i in range(48) if jobs[i]["workspace"] == z]
            rect(x, 289, 432, 446, WHITE, 10, PALE)
            text(x + 29, 351, "Workspace " + "ABCD"[z], 38, INK, "b")
            text(x + 30, 405, f"{len(group)} requests", 28, GRAY)
            for p, i in enumerate(group):
                agent(
                    x + 58 + p % 5 * 79,
                    478 + p // 5 * 82,
                    i,
                    TEAL if i in (11, 32) else BLUE,
                    31,
                )
        note("Each agent requests one job. Only the dispatcher sees the queues.")


def timeline(step, t):
    header(
        "02    /    TWO VIEWS OF ONE GRANT",
        "The trace says yes. Was the workspace free?",
        "Seed 61001   /   Workspace D   /   Colored bars show actual use, reconstructed from audit events.",
    )
    x0, unit = 463, 77

    def x(k):
        return x0 + (k - 1) * unit

    for k in range(1, 19):
        text(x(k), 301, str(k), 24, GRAY, "c", "mm")
    text(77, 301, "SIMULATION TICK", 25, GRAY, "c")
    end = [8.85, 10.05, 13.1, 16.7, 16.8][step]
    begin = [1, 8.85, 10.05, 13.1, 6][step]
    now = begin + (end - begin) * art.smooth(t / 0.78)
    for row, arm in enumerate(("timeout", "tensor")):
        y = 332 + row * 224
        if row and step < 4:
            rect(68, y + 7, 1784, 197, WHITE, 9, PALE)
            text(96, y + 59, "Before dispatch", 35, INK, "b")
            text(96, y + 128, "Agent 12 report", 30, GRAY)
            for k in range(1, 19):
                col = PALE if k > now else "#fbe3bb" if k >= 9 else ICE
                rect(x(k) + 2, y + 37, 70, 125, col, 4)
                report = RUN["timeout"][1][k]["reports"][11]
                s = "?" if report is None else str(report)
                text(x(k) + 37, y + 96, s if k <= now else "", 36, INK, "c", "mm")
            continue
        rect(68, y + 7, 1784, 197, WHITE, 9, PALE)
        text(94, y + 54, NAMES[arm], 34, COLORS[arm], "b")
        text(94, y + 119, "12  /  sync", 27, GRAY, "c")
        text(94, y + 173, "33  /  build", 27, GRAY, "c")
        rect(x(9), y + 16, x(19) - x(9), 180, "#fff3de", 4)
        text(x(9) + 20, y + 44, "ROUTINE REPORTS OFFLINE", 23, "#894512", "c")
        for lane, (a, b) in enumerate(intervals(arm)):
            yy = y + 97 + 54 * lane
            if now > a:
                w = (min(b, now) - a) * unit
                rect(x(a), yy, w, 45, (BLUE, "#6557b1")[lane], 5)
                if w > 143:
                    text(x(a) + 15, yy + 22, f"Agent {(12, 33)[lane]}", 24, WHITE, "b")
        if not row and now > 10:
            w = (min(13, now) - 10) * unit
            rect(x(10), y + 97, w, 99, RED, 4)
            if w > 155:
                text(x(10) + w / 2, y + 146, "2 writers", 30, WHITE, "b", "mm")
        if row and now > 13:
            text(x(13) + 7, y + 78, "Clear at 13", 24, TEAL, "b")
    line(x(now), 320, x(now), 764, color=INK, width=4)
    note(
        [
            "Agent 33 is waiting. Agent 12 starts at tick 6.",
            "0 = absent     /     1 = active     /     ? = unknown, not vacant",
            "Conflict: ticks 10, 11 and 12. Both requests still show granted.",
            "Client record: granted at 10.    Workspace record: previous owner finished at 13.",
            "Waiting three more ticks removes the overlap. Both jobs still finish.",
        ][step]
    )


def tensor(step):
    header(
        "03    /    ESTIMATE",
        "Which workspace should we check first?",
        "Learn from isolated jobs. Rank unresolved owners. Verify one live status per tick.",
    )
    if step == 0:
        for z in range(4):
            xx = 72 + 448 * z
            rect(xx, 312, 430, 389, NAVY, 10)
            text(xx + 214, 379, "WORKSPACE " + "ABCD"[z], 29, LIGHT, "c", "mm")
            text(xx + 214, 489, "?", 107, GOLD, "h", "mm")
            text(xx + 214, 626, "Report missing", 33, WHITE, "b", "mm")
        note("One independent status check. Four queues competing for it.")
        return
    mat = FIT["tables"]["tensor"][1]
    mask = FIT["mask"][1]
    text(77, 317, "Isolated tool calls", 37, INK, "b")
    text(76, 415, "768", 82, BLUE, "h")
    text(75, 507, "16 calibration schedules", 29, GRAY)
    text(75, 557, "4 job types, 8 by 8 age grid", 29, GRAY)
    text(75, 607, "Rank 3 tensor model", 29, GRAY)
    text(
        75,
        674,
        f"{FIT['held_out_cells']} of {FIT['supported']} supported cells hidden",
        29,
        INK,
        "b",
    )
    if step == 1:
        rows = [
            json.loads(line)
            for line in (ROOT / "traces/calibration.atif.jsonl")
            .read_bytes()
            .splitlines()
        ]
        calls = [r["step"]["actions"][0] for r in rows if r["type"] == "step"]
        text(720, 310, "ATIF v2.0    /    First calibration session", 33, INK, "b")
        for x, s in zip(
            (740, 907, 1145, 1362, 1590), ("AGENT", "TOOL JOB", "START", "END", "TICKS")
        ):
            text(x, 387, s, 25, GRAY, "c")
        for n, call in enumerate(calls[:4]):
            a = call["arguments"]
            start, end = [int(call[k][17:19]) for k in ("start_time", "end_time")]
            yy = 452 + 72 * n
            rect(722, yy - 31, 1080, 63, WHITE, 5, PALE)
            for x, s in zip(
                (740, 907, 1145, 1362, 1590),
                (a["agent"] + 1, a["job"], start, end, end - start),
            ):
                text(x, yy, str(s), 31, TEAL if x == 1590 else INK, "c")
        note("ATIF v2.0   /   run_isolated   /   completion time minus start time")
        return
    text(
        720,
        310,
        "Build jobs   /   Chance of finishing by this age",
        33,
        INK,
        "b",
    )
    text(720, 382, "Last busy", 25, GRAY, "b")
    for k in range(1, 8):
        text(911 + 128 * (k - 1), 382, f"Age {k}", 24, GRAY, "c", "mm")
    for l in range(4):
        yy = 445 + 74 * l
        text(764, yy, str(l), 30, INK, "c", "mm")
        for k in range(1, 8):
            xx = 911 + 128 * (k - 1)
            prob = mat[l][k] / 10000
            valid = FIT["counts"][1][l][k] > 0
            color = TEAL if prob >= 0.7 else BLUE if prob >= 0.3 else ICE
            if not valid or step < 2:
                rect(xx - 60, yy - 32, 120, 64, PALE, 5)
            elif not mask[l][k] and step == 2:
                rect(xx - 60, yy - 32, 120, 64, "#ffedce", 5)
                text(xx, yy, "?", 31, INK, "b", "mm")
            else:
                val = (
                    prob if step == 3 else FIT["free"][1][l][k] / FIT["counts"][1][l][k]
                )
                color = TEAL if val >= 0.7 else BLUE if val >= 0.3 else ICE
                rect(xx - 60, yy - 32, 120, 64, color, 5)
                text(
                    xx,
                    yy,
                    f"{100 * val:.0f}%",
                    28,
                    INK if color == ICE else WHITE,
                    "c",
                    "mm",
                )
    note(
        [
            "",
            "ATIF v2.0   /   run_isolated   /   completion time minus start time",
            "Observed frequencies   /   ? = withheld for fitting   /   gray = unsupported",
            "Fitted scores include estimates for the hidden cells. They are not receipts.",
        ][step]
    )


def board(step, t):
    jobs, frames = RUN["tensor"]
    f = frames[step]
    header(
        "04    /    LIVE CHECK",
        f"Tick {step}    /    One check, four queues",
        "Estimated probability the current owner has finished   /   Seed 61001   /   All routine reports missing",
    )
    for x, txt in [
        (80, "WORKSPACE"),
        (397, "RESERVED FOR"),
        (737, "EST. FREE"),
        (1342, "LIVE CHECK"),
        (1600, "NEXT GRANT"),
    ]:
        text(x, 315, txt, 24, GRAY, "c")
    selected = f["probe"][0]
    for entry in f["candidates"]:
        i = entry["agent"]
        z = jobs[i]["workspace"]
        p = entry["free_bp"] / 10000
        y = 388 + z * 104
        chosen = i == selected and t > 0.19
        rect(
            69, y - 45, 1780, 90, MINT if chosen else WHITE, 8, TEAL if chosen else PALE
        )
        text(98, y, "ABCD"[z], 41, INK, "h")
        group = sorted(
            (v["arrival"], a)
            for a, v in jobs.items()
            if v["workspace"] == z
            and v["arrival"] <= step
            and (v["start"] < 0 or v["start"] >= step)
        )
        text(162, y, f"{len(group)} waiting", 28, GRAY)
        agent(435, y, i, TEAL if chosen else INK, 31)
        text(497, y, jobs[i]["job"].title(), 30, INK, "b")
        rect(737, y - 12, 402, 24, PALE, 5)
        if p > 0.001:
            rect(
                737,
                y - 12,
                max(3, 402 * p * art.smooth(t / 0.21)),
                24,
                TEAL if chosen else BLUE,
                5,
            )
        text(1280, y, f"{100 * p:.1f}%", 33, INK, "c", "rm")
        if chosen:
            clear = i in f["clear"]
            label(
                1340,
                y,
                "Checking" if t < 0.40 else "Free" if clear else "Busy",
                WHITE,
                TEAL if clear or t < 0.4 else "#a24d04",
                185,
            )
            if t > 0.54:
                if clear:
                    assert f["grants"] == [group[0][1]]
                    text(1600, y, f"Agent {group[0][1] + 1:02}", 34, TEAL, "b")
                else:
                    text(1600, y, "Hold", 33, "#a24d04", "b")
    note(
        {
            10: "Agent 05 gets workspace B at tick 10. Oldest first would grant it at tick 14.",
            13: "Workspace D is free. The guard hands it from agent 12 to agent 33.",
            15: "The highest score is only 45%. Agent 33 still holds workspace D.",
            16: "Agent 33 has finished. Agent 02 can now use workspace D.",
        }[step]
    )


def sample(t):
    header(
        "05    /    ONE REPLAY",
        "A different order, the same finish count",
        "Seed 61001   /   One mark per completed job by the current tick   /   48 jobs requested",
    )
    current = round(48 * min(1, t / 0.78))
    for idx, a in enumerate(["hold", "oldest", "tensor"]):
        y = 380 + idx * 138
        text(82, y, NAMES[a], 37, COLORS[a], "b")
        n = len(done(a, current))
        for i in range(48):
            rect(488 + 25 * i, y - 28, 20, 56, COLORS[a] if i < n else "#dce4ed", 3)
        text(1837, y, str(n), 51, INK, "c", "rm")
    text(80, 740, f"TICK {current:02} / 48", 25, GRAY, "c")
    rect(488, 735, 1196, 8, PALE)
    if current:
        rect(488, 735, 1196 * current / 48, 8, TEAL)
    note(
        "At tick 48:  36 jobs with routine reports alone.  43 with either check policy shown."
    )


def results(step):
    header(
        "06    /    512 MATCHED SCHEDULES",
        "Which policies protect a single writer?",
        "Reporting outage, ticks 9 to 23   /   Job completions by tick 48   /   GeForce RTX 5070 Ti Laptop GPU",
    )
    for x, txt in [
        (90, "POLICY"),
        (524, "MEAN JOBS FINISHED   /   48"),
        (1318, "CHECKS"),
        (1530, "VIOLATING RUNS"),
    ]:
        text(x, 315, txt, 25, GRAY, "c")
    focus = ["tensor", "timeout", "predict", "hold"][step]
    for r, a in enumerate(("timeout", "predict", "hold", "tensor")):
        data = OUT["means"][a]
        n = data["completed"]
        y = 390 + 102 * r
        c = COLORS[a]
        rect(
            69,
            y - 43,
            1780,
            88,
            WHITE,
            8,
            c if a == focus else PALE,
            4 if a == focus else 1,
        )
        text(93, y, NAMES[a], 34, c, "b")
        rect(524, y - 13, 551, 26, PALE, 4)
        rect(524, y - 13, 551 * n / 48, 26, c, 4)
        text(1245, y, f"{n:.2f}", 35, INK, "c", "rm")
        text(1357, y, str(data["checks"]), 33, INK, "c", "mm")
        v = data["any_violation"]
        text(1642, y, f"{v} / 512", 35, RED if v else TEAL, "c", "mm")
    note(
        [
            "One violation = admitting a new writer while another is active.",
            "Timeout counts include work that violated the policy.",
            "A score of at least 90% can release the lock in the model-only policy.",
            "Waiting prevents overlapping grants here. It also costs throughput.",
        ][step]
    )


def fair(step):
    header(
        "07    /    EQUAL BUDGET",
        "What did the tensor itself add?",
        "15 live checks per schedule for every row   /   0 conflicting grants observed   /   512 matched schedules",
    )
    for x, s in [
        (85, "CHOOSER"),
        (569, "MEAN FINISHED"),
        (940, "TENSOR ADVANTAGE"),
        (1434, "95% PAIRED INTERVAL"),
    ]:
        text(x, 318, s, 25, GRAY, "c")
    for r, a in enumerate(("oldest", "empirical", "tensor", "full")):
        y = 390 + 102 * r
        c = COLORS[a]
        rect(69, y - 43, 1780, 86, MINT if a == "tensor" else WHITE, 8, PALE)
        text(92, y, NAMES[a], 35, c, "b")
        text(655, y, f"{OUT['means'][a]['completed']:.2f}", 37, INK, "c", "mm")
        if a == "tensor":
            text(965, y, "Reference", 30, TEAL, "b")
            continue
        comp = OUT["tensor_minus"][a]
        delta = comp["delta"]
        left, right = comp["ci"]
        text(990, y, f"{delta:+.3f}", 35, TEAL if delta >= 0 else RED, "c")
        text(1435, y, f"{left:+.3f} to {right:+.3f}", 31, INK, "c")
    note(
        [
            "How much of the gain remains when every scheduler can verify?",
            "Mask 19 of 95 historical cells. Tensor ranking beats the masked table by 0.119 jobs.",
            "With complete calibration data, a lookup table beats the tensor by 0.084 jobs.",
        ][step]
    )


def shift(step):
    header(
        "08    /    STRESS TEST",
        "A useful ranking can go stale",
        "Tensor minus oldest first   /   Mean jobs finished per 48-tick schedule   /   Same fitted scores",
    )
    zero = 1280
    for x, s in [(80, "WORKLOAD"), (745, "FEWER FINISHED"), (1410, "MORE FINISHED")]:
        text(x, 308, s, 24, GRAY, "c")
    for r, (mode, name) in enumerate(
        [
            ("outage", "Usual job times"),
            ("reversed", "Job times reversed"),
            ("iid", "Job type uninformative"),
            ("no_probe", "Checks unavailable"),
        ]
    ):
        y = 388 + r * 101
        rect(70, y - 42, 1780, 85, WHITE, 8, PALE)
        text(98, y, name, 32, INK, "b")
        val = DATA["modes"][mode]["tensor_minus"]["oldest"]["delta"]
        end = zero + val * 355
        c = TEAL if val > 0 else RED if val < 0 else GRAY
        if val:
            rect(min(zero, end), y - 17, abs(end - zero), 34, c, 5)
        text(
            end + 19 if val >= 0 else end - 19,
            y,
            f"{val:+.2f}",
            32,
            c,
            "c",
            "lm" if val >= 0 else "rm",
        )
    line(zero, 340, zero, 742, color=INK, width=3)
    note(
        [
            "Reversed durations: tensor 38.84, oldest first 40.55. No conflicting grants in either arm.",
            "No live checks: both guards wait for routine evidence and finish 33.62 jobs.",
        ][step]
    )


def finish(step):
    header(
        "09    /    TAKEAWAY",
        "Separate a prediction from permission",
        "Simulated workspaces only. The guard assumes an accurate, immediate check and exclusive dispatch.",
    )
    for k, (role, first, second, third) in enumerate(
        [
            (
                "AGENT BUILDER",
                "Did work finish?",
                "Request, grant and completion",
                "Queue wait and service duration",
            ),
            (
                "PLATFORM ADMIN",
                "Was the grant allowed?",
                "Owner, probe and release evidence",
                "Conflicting grants across all traces",
            ),
        ]
    ):
        x = 69 + 905 * k
        rect(x, 304, 874, 407, NAVY, 12)
        text(x + 44, 366, role, 28, GREEN if k else GOLD, "c")
        text(x + 44, 455, first, 47, WHITE, "b")
        line(x + 44, 519, x + 815, 519, color="#49647b", width=2)
        text(x + 44, 576, second, 34, WHITE)
        text(x + 44, 646, third, 34, LIGHT)
    note(
        "ATIF records the calls. The tensor ranks checks. The guard enforces exclusive access.",
        GREEN if step else WHITE,
    )


@lru_cache(maxsize=16)
def still(scene, step, phase):
    im = art.canvas()
    if scene == "intro":
        start(step)
    elif scene == "trace":
        timeline(step, phase / 100)
    elif scene == "board":
        board(step, phase / 100)
    elif scene == "fit":
        tensor(step)
    elif scene == "sample":
        sample(phase / 100)
    elif scene == "results":
        results(step)
    elif scene == "fair":
        fair(step)
    elif scene == "shift":
        shift(step)
    else:
        assert scene == "end"
        finish(step)
    return im


def frame(idx, t, pos):
    scene, step, caption = CUES[idx]
    phase = round(t * 100) if scene in ("trace", "board", "sample") else 0
    im = art.canvas(still(scene, step, phase).copy())
    art.footer(caption)
    rect(0, 1070, 1920 * pos, 10, GREEN)
    return im


if __name__ == "__main__":
    media.frame = frame
    media.verify = verify
    media.main()
