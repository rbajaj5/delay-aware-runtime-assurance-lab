"""Make the narrated film from retained tables and matched close-ups."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "coding_agent_claims" / "observability"))
import trajectory_film as media
from trajectory_film import (
    BLUE,
    GRAY,
    GREEN,
    ICE,
    INK,
    MINT,
    PINK,
    RED,
    RULE,
    WHITE,
    art,
    dot,
    line,
    rect,
    text,
)

CUES = [
    (
        "intro",
        0,
        "Can we catch a crowd without checking every possible group? | These simulated drones share one circular route.",
    ),
    (
        "intro",
        1,
        "We went from twenty four drones to more than sixteen thousand. | The dots around this ring each represent thirty two drones.",
    ),
    (
        "queue",
        0,
        "Imagine sending a correction now. Four earlier commands | are still waiting to move the drones.",
    ),
    (
        "queue",
        1,
        "One monitor looks at today's positions and speeds. | The other predicts where those four commands will leave the fleet.",
    ),
    (
        "flight",
        24,
        "Here is the same patch of the ring in both runs. | The lower monitor calls for backup six ticks earlier.",
    ),
    (
        "flight",
        88,
        "Each correction still waits its turn. As the drones move, | the lines below track the closest pair anywhere on the ring.",
    ),
    (
        "flight",
        111,
        "Watch the two highlighted drones above. They finish less than | a meter apart. The lower run never crosses that limit.",
    ),
    (
        "counts",
        0,
        "That was one example. Out of thirty two matched runs, | fifteen breached the limit using current state alone.",
    ),
    (
        "counts",
        1,
        "The queue forecast had none, but used backup more often. | It spent almost three quarters of the time on backup.",
    ),
    (
        "blocks",
        0,
        "Now look beyond pairs. We check short arcs containing | three, four, or eight drones, as well as the closest pair.",
    ),
    (
        "blocks",
        1,
        "Each block borrows seven positions from its neighbor. | That keeps a group of eight visible even across the boundary.",
    ),
    (
        "blocks",
        2,
        "Send just the smallest margin from each block. | On both tests, every alarm matched the full queue forecast.",
    ),
    (
        "grammar",
        0,
        "Can grouping alone change the answer? In this grammar example, | each symbol gets just one category. The order of symbols stays fixed.",
    ),
    (
        "grammar",
        1,
        "Start on the left, or start on the right. | Each step combines two neighbors. Look at the final slashes.",
    ),
    (
        "grammar",
        2,
        "One result needs a partner on its left. The other needs one | on its right. A unique label did not give us a unique result.",
    ),
    (
        "fold",
        0,
        "That suggests a test, not a theorem about drones. | Here are four actual block reports. A negative margin means alarm.",
    ),
    (
        "fold",
        1,
        "Average two numbers at a time. Starting from the left | gives an alarm. Starting from the right gives the all clear.",
    ),
    (
        "fold",
        2,
        "The last number added gets half the weight. | Taking the minimum instead keeps the same warning either way.",
    ),
    (
        "fold",
        3,
        "Regrouping changed six hundred sixty six fleet decisions with | that averaging rule. With minimums, not one alarm changed.",
    ),
    (
        "triple",
        24,
        "But matching a decision does not make it right. | Here we double the disturbances and follow a group of three.",
    ),
    (
        "triple",
        30,
        "The group now fits inside three point two meters. | Even the closest pair on the entire ring is over a meter apart.",
    ),
    (
        "stress",
        0,
        "This happened in nineteen of thirty two runs. | None broke the pair limit. All nineteen broke the group limit.",
    ),
    (
        "stress",
        1,
        "With twice the delay, all thirty two runs had crowding. | Preserving the full monitor also preserves its failures.",
    ),
    (
        "learn",
        0,
        "What if one block stops reporting? Its drones are still moving. | We keep them in the score, even when their report is missing.",
    ),
    (
        "learn",
        1,
        "On smaller rings we learned how quickly the safety margin | could shrink. We froze those estimates before testing on larger rings.",
    ),
    (
        "outage",
        0,
        "Ignoring the missing block missed over two thousand alarms. | Reusing its last report cut that count roughly in half.",
    ),
    (
        "outage",
        1,
        "The rule learned from pairs missed none. The catch? | It called for backup on every missing tick, just like a blanket rule.",
    ),
    (
        "outage",
        2,
        "Training on groups instead saved some extra alarms, | but missed fifteen. Neither rule reduced the number of failed runs.",
    ),
    (
        "end",
        0,
        "So keep the commands in order and the groups intact. | We compressed the reports, not the drones themselves.",
    ),
    (
        "end",
        1,
        "This is a simulation on a ring, not a flight test. | On a different route, we would need a new way to find the groups.",
    ),
]
media.CUES = art.CUES = CUES
media.CACHE = art.CACHE = ROOT / ".film"
media.STEM = ROOT / "beyond-pairs"
media.MOVIE_TITLE = "Beyond pairs | 16,384 simulated drones | Ravi Bajaj"
if __name__ == "__main__" and "--voice" in sys.argv:
    media.main()
    raise SystemExit

clips = dict(np.load(ROOT / "clips.npz"))
pairs = dict(np.load(ROOT / "episodes.npz"))
groups = dict(np.load(ROOT / "groups.npz"))
tr = dict(np.load(ROOT / "transfer.npz"))
aqua, sky, orange = art.AQUA, art.SKY, art.ORANGE
DARK = "#0b2031"
BRICK = "#aa4517"


study = json.loads((ROOT / "reductions.json").read_text())


def verify():
    assert sum(d["mean_fleet_flips"] for d in study["audit"]) == 666
    assert sum(d["min_flips"] for d in study["audit"]) == 0
    assert sum(d["ticks"] for d in study["audit"]) == 7168
    for d in study["audit"]:
        w = d["witness"]
        a, b, c, e = w["margins"]
        assert abs((a + b + 2 * c + 4 * e) / 8 - w["left"]) < 1e-9
        assert abs((4 * a + 2 * b + c + e) / 8 - w["right"]) < 1e-9
        assert w["left"] * w["right"] < 0
    for data in (pairs, groups):
        assert (
            data["alarm_diff"][..., 2, :].sum()
            == data["backup_diff"][..., 2, :].sum()
            == 0
        )
        assert data["violation"][..., 2, :].size * 112 == 86016
    assert pairs["violation"][2, 0, 2].sum(1).tolist() == [15, 0, 0, 0, 32]
    assert groups["group_only"][2, 1, 2, 2].sum() == 19
    assert groups["crowded"][2, 1, 3, 2].sum() == 32
    assert clips["episodes_t"] == 111 and clips["groups_t"] == 30
    assert clips["groups_ids"][3] == 0
    assert clips["groups_log"][30, 1, 5] < 3.2
    assert clips["groups_log"][:, 1, 2].min() > 1
    assert [np.flatnonzero(v)[0] for v in clips["episodes_log"][:, :, 0].T] == [11, 5]
    assert tr["missed"].sum((0, 1, 3))[3:].tolist() == [2003, 1073, 0, 15, 0]
    assert tr["unneeded"].sum((0, 1, 3))[3:].tolist() == [0, 168, 1147, 1088, 1147]
    assert tr["violation"].sum((0, 1, 3))[2:].tolist() == [29] * 6
    assert tr["crowded"].sum((0, 1, 3))[2:].tolist() == [54] * 6


def head(section, title, context):
    rect(0, 0, 1920, 900, WHITE)
    rect(74, 36, 14, 31, GREEN)
    text(104, 49, section, 27, GREEN, "b")
    text(1840, 49, context, 27, GRAY, "c", "rm")
    line(74, 94, 1843, 94, color=RULE, width=2)
    text(73, 167, title, 62, INK, "h", width=1790)


def drone(x, y, r, c):
    for i in (-1, 1):
        for j in (-1, 1):
            a, b = x + i * r * 0.63, y + j * r * 0.63
            line(x, y, a, b, color=c, width=max(3, int(r * 0.23)))
            dot(a, b, r * 0.42, c)
            dot(a, b, r * 0.24, WHITE)
    dot(x, y, r * 0.42, c)


def orbit(t, end):
    rect(0, 0, 1920, 900, DARK)
    text(86, 95, "RAVI BAJAJ    /    QUEUE-AWARE CONTROL", 29, aqua, "b")
    text(
        82,
        290,
        "Beyond pairs" if not end else "Keep the queue.",
        103,
        WHITE,
        "h",
        width=920,
    )
    text(
        85,
        426,
        "16,384 simulated drones" if not end else "Check the whole group.",
        58,
        sky,
        "b",
        width=930,
    )
    text(
        88,
        535,
        "How much can the swarm forget?" if not end else "512 reports. Same decisions.",
        41,
        WHITE,
    )
    text(88, 721, "CUDA    /    SYNTHETIC RING    /    0.4 s DELAY", 27, aqua, "c")
    text(88, 788, "Illustrative model, not flight validation", 30, WHITE)
    cx, cy = 1420, 450
    for radius in (232, 291, 350):
        art.pen.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            outline="#284255",
            width=2,
        )
    for j, gap in enumerate(clips["episodes_ring"][t, 0]):
        theta = 2 * np.pi * j / 512 - np.pi / 2
        dx, dy = np.cos(theta), np.sin(theta)
        r = 250 + max(0, 2 - gap) * 150
        c = aqua if gap >= 1.5 else (orange if gap >= 1 else "#ff7471")
        line(cx + dx * 242, cy + dy * 242, cx + dx * r, cy + dy * r, color=c, width=2)
        dot(cx + r * dx, cy + r * dy, 2, c)
    text(cx, cy - 63, "512", 92, WHITE, "h", "mm")
    text(cx, cy + 22, "blocks of 32", 33, aqua, "b", "mm")
    text(cx, cy + 85, f"{(t + 1) / 10:.1f} s", 30, WHITE, "c", "mm")
    text(cx, 853, "Current state: longer spoke = smaller slot gap", 24, sky, "r", "mm")


def pipeline(phase):
    head(
        "01    /    THE DELAY",
        "A new command goes to the back of the line",
        "0.1 s PER TICK",
    )
    for i in range(5):
        x = 178 + i * 336
        rect(x, 335, 220, 130, INK if i < 4 else GREEN, 6)
        text(x + 110, 400, ("Q" + str(i + 1)) if i < 4 else "NEW", 46, WHITE, "c", "mm")
        if i:
            line(x - 95, 400, x - 20, 400, color=GRAY, width=5)
            line(x - 75, 383, x - 95, 400, x - 75, 417, color=GRAY, width=5)
    text(177, 292, "Next to execute", 29, BLUE, "b")
    text(1745, 292, "Candidate", 29, GREEN, "b", "rm")
    rect(78, 562, 1760, 264, INK, 9)
    for i, (key, words) in enumerate(
        [
            ("CURRENT", "Test the candidate from the measured state."),
            ("QUEUE-AWARE", "Apply Q1 to Q4 in the forecast first."),
        ]
    ):
        text(134, 637 + 105 * i, key, 33, sky if i == 0 else aqua, "c")
        text(550, 637 + 105 * i, words, 38, WHITE, "b")
    line(135, 689, 1760, 689, color="#405362", width=2)
    line(180, 506, 180 + 1225 * phase, 506, color=GREEN, width=7)
    dot(180 + 1225 * phase, 506, 11, GREEN)


def graph(seq, t, limit, lo, hi, desc):
    x0, y0, w, h = 343, 677, 1415, 154

    def y(v):
        return y0 + h - (v - lo) * h / (hi - lo)

    text(78, y0 + 25, desc, 28, INK, "b")
    text(78, y0 + 70, f"Limit: {limit:g} m", 28, RED, "b")
    text(78, y0 + 115, "Fleet minimum", 24, GRAY)
    rect(x0, y(limit), w, y0 + h - y(limit), PINK)
    line(x0, y(limit), x0 + w, y(limit), color=RED, width=2)
    for j, ys in enumerate(seq):
        c = GREEN if j == 1 or len(seq) == 1 else BLUE
        ps = [(x0 + i * w / 111, y(v)) for i, v in enumerate(ys[: t + 1])]
        if t:
            line(*ps, color=c, width=5)
        dot(*ps[-1], 8, c)
    xt = x0 + t * w / 111
    line(xt, y0 - 3, xt, y0 + h, color=INK, width=2)
    for i in (0, 55, 111):
        text(x0 + i * w / 111, y0 + h + 30, f"{(i + 1) / 10:g} s", 24, GRAY, "c", "mm")


def closeup(t, triple):
    name = "groups" if triple else "episodes"
    log, local, ids = (clips[name + "_" + k] for k in ("log", "local", "ids"))
    head(
        "04    /    GROUP REPLAY" if triple else "02    /    PAIR REPLAY",
        "The pair limit misses a crowd" if triple else "Same drones, same disturbance",
        f"SEED {clips[name + '_seed']}    /    {'2x' if triple else '1x'} FORCING    /    {(t + 1) / 10:04.1f} s",
    )
    text(
        78,
        252,
        "0.4 s delay    /    Unwrapped section of ring    /    Positions in metres relative to the first highlighted slot",
        28,
        GRAY,
    )
    for a in [1] if triple else [0, 1]:
        green = a == 1
        color = GREEN if green else BLUE
        y = 392 if triple else 354 + a * 191
        text(78, y - 28, "Queue-aware" if green else "Current state", 35, color, "b")
        text(
            78,
            y + 24,
            ("BACKUP" if log[t, a, 1] else "PRIMARY") + " SENT",
            24,
            GRAY,
            "c",
        )
        indices = range(2, 7)
        pts = local[t, a]

        def px(z):
            return 698 + 128 * z

        line(377, y, 1510, y, color=RULE, width=4)
        for x in range(-1, 6):
            line(px(x), y - 11, px(x), y + 11, color=RULE, width=3)
        b = 5 if triple else 4
        value = pts[b] - pts[3]
        cc = RED if value < (3.2 if triple else 1) else color
        line(
            px(pts[3]),
            y + 41,
            px(pts[3]),
            y + 51,
            px(pts[b]),
            y + 51,
            px(pts[b]),
            y + 41,
            color=cc,
            width=4,
        )
        for j in indices:
            cx = px(pts[j])
            c = cc if 3 <= j <= b else "#8395a3"
            drone(cx, y, 29 if not triple else 37, c)
            text(cx, y - 58, f"#{ids[j]}", 23, c, "c", "mm")
        text(1835, y - 20, f"{value:.3f} m", 43, cc, "c", "rm")
        text(
            1835,
            y + 26,
            "Three-drone span" if triple else "Highlighted gap",
            25,
            GRAY,
            "b",
            "rm",
        )
        if triple:
            rect(78, 496, 1760, 113, MINT, 8)
            text(
                115,
                553,
                f"Closest pair: {log[t, a, 2]:.3f} m    /    Limit: 1.000 m",
                36,
                GREEN,
                "b",
            )
            text(1798, 553, "No pair violation this run", 32, GREEN, "b", "rm")
    if triple:
        graph([log[:, 1, 5]], t, 3.2, 2.96, 4.03, "Triple span")
    else:
        graph(log[:, :, 2].T, t, 1, 0.68, 2.05, "Pair distance")


def totals(stress, step):
    if stress:
        head(
            "04    /    STRONGER DISTURBANCES",
            "Which limit did the swarm cross?",
            "GROUP GUARD    /    2x FORCING",
        )
        labels = ["Pair under 1 m", "Crowded group"] * 2
        notes = ["0.4 s"] * 2 + ["0.8 s"] * 2
        flags = [
            groups[k][2, 1, j, 2] for j in (2, 3) for k in ("violation", "crowded")
        ]
        colors = [BLUE, BRICK] * 2
    else:
        head(
            "02    /    PAIR GUARD",
            "Runs with a pair closer than one metre",
            "0.4 s DELAY    /    1x FORCING",
        )
        labels = ["Current state", "Queue replay", "Block minimum", "Block average"]
        ids = [0, 1, 2, 4]
        flags = [pairs["violation"][2, 0, 2, j] for j in ids]
        notes = [f"{100 * pairs['backup'][2, 0, 2, j].mean() / 112:.1f}%" for j in ids]
        colors = [BLUE, GREEN, GREEN, RED]
    text(
        77,
        254,
        "16,384 drones    /    32 matched runs per row    /    Each square represents one seed",
        30,
        GRAY,
    )
    text(1826, 280, "Delay" if stress else "Backup time", 27, GRAY, "b", "rm")
    for i, cases in enumerate(flags):
        n = cases.sum()
        y = 357 + 105 * i
        if (i < 2) == (not step):
            rect(65, y - 46, 1782, 92, art.PAPER, 6)
        text(90, y, labels[i], 34, INK, "b")
        text(1510, y, f"{n} / 32", 39, colors[i], "c", "rm")
        text(1818, y, notes[i], 38, GRAY, "c", "rm")
        for j in range(32):
            rect(478 + 27 * j, y - 20, 21, 40, colors[i] if cases[j] else "#dce5ea", 3)
    rect(74, 766, 1772, 95, INK, 6)
    words = (
        "Different questions: minimum distance versus how many fit in a short arc."
        if stress
        else "A block average can hide a single dangerously small gap."
    )
    text(110, 811, words, 36, WHITE, "b")


def border(step):
    head(
        "03    /    BEYOND PAIRS",
        "A group can straddle two blocks",
        "SCHEMATIC    /    32 SLOTS PER BLOCK",
    )
    text(
        77,
        251,
        "For each starting slot, check the next 1, 2, 3 and 7 positions around the ring.",
        32,
        GRAY,
    )
    rect(75, 333, 770, 202, ICE, 5)
    rect(850, 333, 995, 202, MINT, 5)
    for x, c, msg in [
        (105, BLUE, "Last slots of this block"),
        (890, GREEN, "First slots of the next block"),
    ]:
        text(x, 379, msg, 30, c, "b")
    for i in range(14):
        x = 157 + i * 123
        c = BLUE if i <= 5 else GREEN
        drone(x, 466, 31, c)
        text(x, 562, str((i + 26) % 32), 25, c, "c", "mm")
    k = (3, 8, 8)[step]
    line(
        772,
        600,
        772,
        621,
        772 + (k - 1) * 123,
        621,
        772 + (k - 1) * 123,
        600,
        color=BRICK,
        width=5,
    )
    text(772 + (k - 1) * 61.5, 659, f"{k} drones", 30, BRICK, "b", "mm")
    rect(75, 720, 1770, 139, INK, 8)
    h = ["3 / 4 / 8 drones", "7 borrowed positions", "512 minimum margins"][step]
    t = [
        "Score arcs below 3.2 / 4.8 / 11.2 m, respectively.",
        "Missing the boundary changed 183 alarm decisions.",
        "0 mismatches in 86,016 ticks per sweep.",
    ][step]
    text(112, 788, h, 39, aqua, "b")
    text(790, 788, t, 35, WHITE, "b", width=1010)


def reductions(scene, step):
    reading = scene == "grammar"
    witness = study["audit"][0]["witness"]
    head(
        "03    /    REDUCTION ORDER" if reading else "03    /    REGROUPING AUDIT",
        "One category per symbol. Two possible results."
        if reading
        else "Four reports, two different decisions",
        "VISHNIKIN & OKHOTIN    /    EXAMPLE 3"
        if reading
        else "OFFLINE REPLAY    /    0.4 s DELAY",
    )
    if reading:
        text(
            76,
            252,
            "Kanazawa’s k counts possible categories per symbol. Here k = 1, not the number of drones.",
            31,
            GRAY,
        )
        paths = list(study["derivations"].values())
        assert paths[0][-1] == [r"p\p"] and paths[1][-1] == ["p/p"]
    else:
        text(
            76,
            252,
            "Seed 92004    /    Tick 5    /    Block margins A to D, in metres    /    Alarm if below zero",
            30,
            GRAY,
        )
        paths = []
        for side in (0, 1):
            row = witness["margins"][:]

            def fmt(z):
                return [f"{v:+.3f}" for v in z]

            p = [fmt(row)]
            while len(row) > 1:
                j = 0 if not side else len(row) - 2
                two = row[j : j + 2]
                avg = min(two) if 6 <= step < 9 else sum(two) / 2
                row[j : j + 2] = [avg]
                p.append(fmt(row))
            paths.append(p)
    for j, path in enumerate(paths):
        x = 506 + j * 904
        col = BLUE if not j else GREEN
        text(
            x,
            345,
            ["COMBINE FROM THE LEFT", "COMBINE FROM THE RIGHT"][j],
            30,
            col,
            "b",
            "mm",
        )
        rows = (
            min(4, step + 1)
            if reading
            else (1 if step == 0 else min(4, step + 1) if step < 6 else 4)
        )
        for n, row in enumerate(path[:rows]):
            y = 423 + n * 85
            final = n == 3
            c = col
            if final and not reading:
                c = RED if float(row[0]) < 0 else GREEN
            if n == 0 or final:
                rect(x - 400, y - 34, 800, 68, ICE if not j else MINT, 6)
            text(
                x,
                y,
                "    ".join(row),
                46 if final else 39,
                c if final else INK,
                "c",
                "mm",
                770,
            )
        if rows == 4:
            verdict = (
                ["Needs p on the left", "Needs p on the right"][j]
                if reading
                else "ALARM"
                if float(path[3][0]) < 0
                else "NO ALARM"
            )
            text(x, 750, verdict, 31, c, "b", "mm")
    line(957, 335, 957, 759, color=RULE, width=3)
    rect(73, 795, 1770, 77, INK, 5)
    if reading:
        txt = r"A/B  B  →  A      or      B  B\A  →  A             |             arXiv:2505.14559   ·   p. 5"
    elif step < 6:
        txt = "Two-at-a-time averages:   D gets half the weight on the left; A gets half on the right."
    elif step < 9:
        txt = (
            "Minimum of two:   the smallest original margin survives every combination."
        )
    else:
        txt = "7,168 fleet decisions    /    Averaging: 666 flips    /    Minimum: 0 flips"
    text(960, 832, txt, 33, WHITE, "b", "mm", 1680)


def learning(step):
    head(
        "05    /    TRANSFER TEST",
        "One report disappears. The drones do not.",
        "SIMULATED OUTAGE",
    )
    text(
        75,
        257,
        "Block 0 goes silent twice, for eight ticks at a time. All other blocks keep reporting.",
        31,
        GRAY,
    )
    for i in range(21):
        x = 111 + i * 83
        silent = 4 <= i < 12
        rect(x, 333, 73, 95, PINK if silent else MINT, 5)
        text(
            x + 36,
            380,
            "?" if silent else "OK",
            35,
            RED if silent else GREEN,
            "c",
            "mm",
        )
        text(x + 36, 463, str(i + 22), 24, GRAY, "c", "mm")
    text(
        111,
        513,
        "First outage shown    /    Decision ticks 26 to 33    /    Second outage: 46 to 53",
        26,
        GRAY,
    )
    for i in range(2):
        x = 75 + 896 * i
        rect(x, 577, 872, 267, INK if step == i else art.PAPER, 6)
        text(
            x + 41,
            637,
            ("FIT   /   256 drones", "TEST   /   16,384 drones")[i],
            38,
            aqua if step == i else GREEN,
            "b",
        )
        for j, words in enumerate(
            [
                [
                    "Estimate the 99th percentile drop",
                    "in reported margin for each age.",
                ],
                [
                    "Subtract that drop from the last report.",
                    "Use new seeds. Do not refit.",
                ],
            ][i]
        ):
            text(x + 41, 727 + j * 55, words, 34, WHITE if step == i else INK, "b")


def misses(step):
    head(
        "05    /    TRANSFER TEST",
        "Did learning beat a simple fallback?",
        "192 HELD-OUT SCENARIOS",
    )
    text(
        76,
        251,
        "3,072 missing ticks per policy    /    Compare to the full alarm on each policy’s own state.",
        31,
        GRAY,
    )
    for x, txt in zip(
        (490, 911, 1323, 1790),
        ("Missing report policy", "Missed alarms", "Extra alarms", "Backup ticks"),
    ):
        text(x, 336, txt, 30, GRAY, "b", "rm")
    for i, key in enumerate(
        ("Ignore", "Reuse last", "Fit on pairs", "Fit on groups", "Always back up")
    ):
        y = 412 + 78 * i
        focus = i in [[0, 1], [2, 4], [3]][step]
        if focus:
            rect(74, y - 35, 1770, 70, MINT, 4)
        text(490, y, key, 34, INK, "b", "rm")
        for j, m in enumerate(("missed", "unneeded", "backup")):
            val = int(tr[m][:, :, i + 3].sum())
            text(
                (911, 1323, 1790)[j],
                y,
                f"{val:,}",
                39,
                [RED, BRICK, BLUE][j] if val else GREEN,
                "c",
                "rm",
            )
    rect(74, 784, 1770, 83, INK, 7)
    text(
        117,
        824,
        "Every row: 29 runs broke the pair limit. 54 had a crowded group.",
        36,
        WHITE,
        "b",
    )


@lru_cache(maxsize=3)
def draw(scene, step):
    img = art.canvas()
    if scene in ("intro", "end"):
        orbit(step, scene == "end")
    elif scene in ("flight", "triple"):
        closeup(step, scene == "triple")
    elif scene == "queue":
        pipeline(step / 48)
    elif scene in ("counts", "stress"):
        totals(scene == "stress", step)
    elif scene == "blocks":
        border(step)
    elif scene in ("grammar", "fold"):
        reductions(scene, step)
    elif scene == "learn":
        learning(step)
    elif scene == "outage":
        misses(step)
    else:
        raise ValueError(scene)
    return img


def frame(i, t, progress):
    scene, step, words = CUES[i]
    if scene in ("intro", "end"):
        step = min(111, int((step + t) * 56))
    elif scene in ("flight", "triple"):
        start = CUES[i - 1][1] if CUES[i - 1][0] == scene else 0
        step = round(start + (step - start) * min(1, t / 0.76))
    elif scene == "queue":
        step = int((step + t) * 24)
    elif scene == "grammar":
        step = 0 if step == 0 else min(3, 1 + int(t * 4)) if step == 1 else 3
    elif scene == "fold":
        step = [0, min(3, 1 + int(t * 5)), 4 if t < 0.44 else 6, 9][step]
    out = art.canvas(draw(scene, step).copy())
    art.footer(words)
    rect(0, 1072, 1920 * progress, 8, aqua)
    return out


if __name__ == "__main__":
    media.frame = frame
    media.verify = verify
    media.main()
