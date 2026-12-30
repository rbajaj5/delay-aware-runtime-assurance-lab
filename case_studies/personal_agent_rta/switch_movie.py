"""Narrated queue and coefficient replay. See QUEUE_SWITCH.md for the build."""

import json
import sys
from functools import lru_cache

from PIL import Image

from movie import (
    BLUE,
    GOLD,
    GRAY,
    GREEN,
    ICE,
    INK,
    LIGHT,
    MINT,
    NAVY,
    PALE,
    PINK,
    RED,
    ROOT,
    TEAL,
    WHITE,
    agent,
    art,
    dot,
    header,
    label,
    line,
    media,
    note,
    rect,
    text,
)
from workload import KINDS

CUES = [
    (
        "check",
        0,
        "Four workspaces. Four silent agents. You get one live check. | Which agent would you ask first?",
    ),
    (
        "check",
        1,
        "Here, forty eight personal agents share four queues. | When routine reports stop, a finished job can still block a writer.",
    ),
    (
        "check",
        2,
        "The two models agree. Check agent thirty nine. | Its build has been running for three ticks. But it's still busy.",
    ),
    (
        "check",
        3,
        "Oldest first checks agent nine instead. | Its export finished. A fresh reply lets the next writer start.",
    ),
    (
        "timing",
        0,
        "Why did both models miss that? | In training, builds were usually quicker than exports.",
    ),
    (
        "timing",
        1,
        "We flipped those timing patterns without changing arrivals. | The models still expect a quick build. Age ignores the job label.",
    ),
    (
        "timing",
        2,
        "Oldest means the longest held reservation with someone waiting. | It changes which queue we check, not the order inside it.",
    ),
    (
        "yield",
        0,
        "Across a thousand and twenty four matched runs, | each policy spent fifteen checks during the outage.",
    ),
    (
        "yield",
        1,
        "The original tensor model found about eight free owners. | Message passing found nine. Oldest first found nearly eleven.",
    ),
    (
        "yield",
        2,
        "That left less time with an empty workspace and someone waiting. | A useful check doesn't always buy a whole additional job.",
    ),
    (
        "switch",
        0,
        "Can we tell when to switch? Both models predict free or busy. | We score them only when an answer comes back.",
    ),
    (
        "switch",
        1,
        "This replay flips durations after three jobs in each queue. | The blue model starts ahead. Its advantage fades as replies arrive.",
    ),
    (
        "switch",
        2,
        "At tick fifteen the error gap crosses the upper threshold. | The next check goes to the message passing model's pick.",
    ),
    (
        "switch",
        3,
        "A second policy uses that same warning to check the oldest claim. | Watch the two policies start to get different feedback.",
    ),
    (
        "switch",
        4,
        "Between the thresholds, keep the current choice. | Even after a switch, only confirmation can release a claim.",
    ),
    (
        "aggregate",
        0,
        "Most switches take time. Almost nobody starts on the alternate here. | By the last check, about eighty nine percent use it.",
    ),
    (
        "aggregate",
        1,
        "Now reverse the experiment. Restore the original speeds. | More than three quarters still use the alternate at the end.",
    ),
    (
        "jobs",
        0,
        "Look at completed jobs. Under ordinary timing, | the original model beats oldest first. After reversal, it loses.",
    ),
    (
        "jobs",
        1,
        "Give those two settings equal weight. Switching between models | still trails the simple age rule by a little.",
    ),
    (
        "jobs",
        2,
        "But falling back to age finishes about forty point nine jobs. | That's the best of these five on this particular mix.",
    ),
    (
        "cube",
        0,
        "Here's a separate math test. We packed exact polynomial terms | into a cube of a hundred and twenty five bins.",
    ),
    (
        "cube",
        1,
        "Replay the same decisions as quarter turns. | The cube squashes when we switch. Its numbers don't change.",
    ),
    (
        "cube",
        2,
        "Follow the labels, and every required coefficient survives. | Read only the old addresses, and you can miss terms.",
    ),
    (
        "cube",
        3,
        "We checked four levels of a supercongruence. | The leading digit stayed three. That's a finite test, not a proof.",
    ),
    (
        "close",
        0,
        "In the queues, change who gets checked. Keep the release rule fixed. | In the cube, change where a block lives. Keep its identity.",
    ),
]
media.CUES = art.CUES = CUES
media.CACHE = art.CACHE = ROOT / ".film"
media.STEM = ROOT / "switching-queues"
media.MOVIE_TITLE = (
    "Which queue gets checked? Switching models when job durations reverse"
)
if __name__ == "__main__" and "--voice" in sys.argv:
    media.main()
    raise SystemExit

data = json.loads((ROOT / "queue_switch.json").read_bytes())
cases = data["conditions"]
cube = json.loads((ROOT / "cube_replay.json").read_bytes())
snap = cube["reversed_seed_71093"]
track = cube["flip_seed_71001"]
rows = track["switch"]
fixed = ("cp", "amp", "oldest")
purple = "#7648ac"
colors = (BLUE, purple, TEAL, "#33435a", "#036961")
names = (
    "CP   /   tensor",
    "AMP   /   messages",
    "Oldest first",
    "CP or AMP",
    "CP or oldest",
)
orange = "#a6510b"


def verify():
    assert [snap[k]["agent"] for k in fixed] == [39, 39, 9]
    assert [i["alternate"] for i in rows] == [False] * 6 + [True] * 9
    assert [r["agent"] for r in (rows[6], track["fallback"][6])] == [16, 42]
    assert rows[5]["gap"] < 0 and rows[6]["gap"] > 0.02
    assert all(len(s["means"]) == 11 for s in cases.values())
    assert len(data["seeds"]) == 1024
    assert all(
        not (a["violations"] or a["overlap"])
        for s in cases.values()
        for a in s["means"].values()
    )
    assert all((media.CACHE / f"turn{n}.png").exists() for n in range(360))


def check(step, p):
    header(
        "01    /    THE DECISION",
        "Which queue gets the only live check?",
        "Reversed durations    /    seed 71093    /    tick 9    /    one writer per workspace",
    )
    for k, (x, name) in enumerate(
        zip(
            [105, 330, 580, 915, 1150, 1360, 1585],
            ["SPACE", "OWNER", "WAITING", "AGE", "CP", "AMP", "REPLY"],
        )
    ):
        text(x, 310, name, 26, GRAY, "b")
    for i, c in enumerate(snap["cp"]["candidates"]):
        y = 394 + i * 96
        pick = (step == 2 and i == 1) or (step == 3 and i == 3)
        busy = not c["free_audit"]
        hit = RED if busy else TEAL
        col = hit if pick else BLUE if i == 1 else TEAL if i == 3 else GRAY
        rect(70, y - 42, 1780, 84, (PINK if busy else MINT) if pick else WHITE, 8)
        text(143, y, chr(65 + i), 36, INK, "b", "mm")
        agent(244, y, c["agent"] - 1, col, 31)
        text(314, y, KINDS[c["kind"]].title(), 35, INK, "b")
        for j in range(c["waiting"]):
            dot(576 + j * 25, y, 10, col if pick else LIGHT)
        text(865, y, str(c["waiting"]), 30, GRAY, "c", "rm")
        text(
            920,
            y,
            str(c["age"]) + (" tick" if c["age"] == 1 else " ticks"),
            32,
            col,
            "b",
        )
        for x, key in [(1150, "cp"), (1360, "amp")]:
            text(x, y, f"{100 * c[key]:.1f}%", 34, BLUE if i == 1 else GRAY, "c")
        if pick and p > 0.32:
            label(1570, y, "BUSY" if busy else "FREE", WHITE, hit, 209)
        elif step == 3 and i == 1:
            text(1670, y, "Busy in replay", 26, RED, "b", "mm")
        else:
            text(1670, y, "No report", 29, GRAY, "r", "mm")
        if pick:
            rect(70, y - 42, 1780 * min(1, p * 3), 5, hit)
    note(
        [
            "Both models pick the build. The oldest reservation is the export.",
            "48 agents   /   4 workspaces   /   no routine reports from tick 9 through 23",
            "CP and AMP: highest estimated chance of being free. Agent 39 is still working.",
            "Oldest first: check the four-tick export. Only a fresh reply admits the next writer.",
        ][step],
        GREEN if step == 3 else WHITE,
    )


def timing(step, p):
    header(
        "02    /    WHAT CHANGED",
        "The ranking learned yesterday's job speeds",
        "Service duration in ticks   /   possible range for each job type   /   same requests and random draws",
    )
    t = 0 if not step else (art.smooth(p * 2) if step == 1 else 1)
    for j, title in enumerate(("Training pattern", "Test pattern")):
        x = 70 + j * 910
        rect(x, 280, 870, 456, WHITE, 8)
        text(x + 32, 332, title, 38, INK, "b")
        for tick in range(1, 8):
            a = x + 218 + 92 * (tick - 1)
            line(a, 410, a, 700, color=PALE, width=2)
            text(a, 392, str(tick), 26, GRAY, "c", "mm")
        for i, k in enumerate(KINDS):
            y = 449 + i * 76
            text(x + 32, y, k.title(), 31, INK, "b")
            offsets = [0, 1, 3, 4]
            at = offsets[i] + j * t * (offsets[3 - i] - offsets[i])
            a = x + 218 + 92 * at
            col = BLUE if i < 2 else TEAL
            rect(a - 12, y - 12, 208, 24, col, 12)
            for b in range(3):
                dot(a + b * 92, y, 6, WHITE)
    note(
        [
            "In training: format and build tend to finish before export and sync.",
            "After reversal: an old export may be free while a build is still running.",
            "Age ranks the current owners across queues. Waiting writers keep their FIFO order.",
        ][step]
    )


def yields(step, p):
    header(
        "03    /    THE BOTTLENECK",
        "More useful checks, less time blocked",
        "Reversed timing   /   means across 1,024 matched schedules   /   same 15 checks per policy",
    )
    for x, title in [
        (101, "Check priority"),
        (536, "Free replies / 15 checks"),
        (1300, "Idle workspace ticks" if step >= 2 else ""),
    ]:
        text(x, 322, title, 31, GRAY, "b")
    for j, arm in enumerate(fixed):
        m = cases["reversed"]["means"][arm]
        y = 423 + 115 * j
        rect(68, y - 50, 1784, 100, WHITE, 8)
        text(102, y, names[j], 36, colors[j], "b")
        f = art.smooth(p * 1.5) if step == 1 else min(1, step)
        for k in range(15):
            x = 530 + k * 37
            rect(x, y - 22, 30, 44, PALE, 4)
            w = max(0, min(1, m["cleared"] * f - k))
            if w:
                rect(x, y - 22, w * 30, 44, colors[j], 3)
        if step:
            text(1120, y, f"{m['cleared']:.2f}", 40, INK, "c")
        if step >= 2:
            rect(1300, y - 14, 335, 28, PALE, 5)
            rect(
                1300,
                y - 14,
                335 * m["idle_blocked"] / 30 * art.smooth(p * 2),
                28,
                orange,
                5,
            )
            text(1797, y, f"{m['idle_blocked']:.2f}", 40, INK, "c", "rm")
    note(
        [
            "One probe per tick. Each live reply is assumed immediate and accurate.",
            "The fixed age rule finds more free owners here, despite using no job types.",
            "Idle ticks count all workspaces with a free but reserved slot and a waiting writer.",
        ][step]
    )


def switch(step, p):
    a, b = [(0, 0), (0, 5), (6, 6), (6, 9), (9, 14)][step]
    j = round(a + (b - a) * min(1, p * 1.25))
    header(
        "04    /    THE SWITCH",
        f"Tick {j + 9}    /    Which forecast has been closer?",
        "Seed 71001    /    timing flips after job 3 in each queue    /    gap = recent squared error of CP minus AMP",
    )
    rect(68, 285, 1030, 463, WHITE, 8)
    text(112, 325, "Gap before the check", 30, INK, "b")
    text(1050, 325, "Positive favors AMP", 27, purple, "b", "rm")
    x = lambda i: 225 + 58 * i
    y = lambda v: 581 - v * 867
    rect(x(0), y(0.02), 812, y(-0.02) - y(0.02), PALE)
    for val, col in [
        (0.2, GRAY),
        (0.1, GRAY),
        (0.02, purple),
        (-0.02, BLUE),
        (-0.1, GRAY),
    ]:
        line(
            x(0),
            y(val),
            x(14),
            y(val),
            color=col if abs(val) == 0.02 else PALE,
            width=2,
        )
        text(194, y(val), f"{val:+.2f}", 24, col, "c", "rm")
    for i in range(15):
        text(x(i), 709, str(i + 9), 25, INK if i <= j else GRAY, "c", "mm")
    line(x(j), 363, x(j), 672, color=LIGHT, width=3)
    for k, arm in enumerate(("switch", "fallback")):
        row = track[arm][j]
        alt = row["alternate"]
        col = (purple, TEAL)[k] if alt else BLUE
        choice = ("AMP", "Oldest")[k] if alt else "CP"
        if k == 0 or step >= 3:
            for i, r in enumerate(track[arm][: j + 1]):
                c = (purple, TEAL)[k] if r["alternate"] else BLUE
                v = y(r["gap"])
                if i:
                    line(
                        x(i - 1), y(track[arm][i - 1]["gap"]), x(i), v, color=c, width=5
                    )
                dot(x(i), v, 9 if i == j else 5, c)
        h = 284 + k * 243
        rect(1124, h, 728, 222, WHITE, 8)
        text(1160, h + 38, ["MODEL SWITCH", "AGE FALLBACK"][k], 25, GRAY, "b")
        text(1810, h + 38, f"Gap   {row['gap']:+.4f}", 28, INK, "c", "rm")
        label(1160, h + 109, choice, WHITE, col, 165)
        agent(1400, h + 108, row["agent"] - 1, col, 38)
        chosen = next(i for i in row["candidates"] if i["agent"] == row["agent"])
        text(
            1460,
            h + 106,
            f"{KINDS[chosen['kind']].title()}  /  age {chosen['age']}",
            32,
            INK,
            "b",
        )
        ok = chosen["free_audit"]
        text(
            1160,
            h + 178,
            "Free: admit next writer" if ok else "Busy: keep reservation",
            29,
            TEAL if ok else RED,
            "b",
        )
    note(
        [
            "Each tick retains 80% of past evidence. Require discounted weight of at least 2.",
            "Switch above +0.02. Switch back below -0.02. Use only answers already received.",
            "Tick 15: the same warning sends AMP to agent 16 and oldest first to agent 42.",
            "Purple: CP or AMP. Green: CP or oldest. Each sees the reply to its own probe.",
            "The shaded band keeps the previous choice. No prediction authorizes a write.",
        ][step]
    )


def aggregate(step, p):
    header(
        "05    /    ADAPTATION",
        "How quickly does the model switch?",
        "Share using AMP instead of CP   /   1,024 schedules per condition   /   routine reports missing at ticks 9 to 23",
    )
    rect(68, 283, 1784, 466, WHITE, 8)
    x = lambda i: 215 + 86 * i
    y = lambda v: 668 - 322 * v
    for v in [0, 0.25, 0.5, 0.75, 1]:
        text(177, y(v), f"{v:.0%}", 28, GRAY, "c", "rm")
        line(x(0), y(v), x(14), y(v), color=PALE, width=3)
    for i in range(15):
        text(x(i), 708, str(i + 9), 26, GRAY, "c", "mm")
    for k, name in enumerate(["flip_after_3", "restore_after_3"][: 1 + step]):
        col = [purple, orange][k]
        end = 14 if k < step else round(14 * min(1, p * 1.38))
        vals = [a[1] for a in cases[name]["gate_per_tick_9_23"]]
        for i in range(end + 1):
            if i:
                line(x(i - 1), y(vals[i - 1]), x(i), y(vals[i]), color=col, width=6)
            dot(x(i), y(vals[i]), 9, col)
        h = [387, 573][k]
        text(1510, h - 29, ["Flip speeds", "Restore speeds"][k], 31, col, "b")
        text(1510, h + 38, f"{vals[end]:.1%}", 58, col, "c")
        if k == step:
            line(x(end), 332, x(end), 677, color=col, width=2)
    note(
        "After three jobs per workspace, incoming service times change. The controller is not told when."
        if not step
        else "Recovery lags. Only the selected owner returns a new label during the outage."
    )


def jobs(step, p):
    header(
        "06    /    THE TRADEOFF",
        "Which policy finishes more jobs?",
        "Mean completed by tick 48, out of 48   /   1,024 paired seeds   /   equal mix gives each timing pattern half the weight",
    )
    for x, s in [
        (110, "Check priority"),
        (710, "Ordinary"),
        (1120, "Reversed"),
        (1590, "Equal mix"),
    ]:
        text(x, 315, s, 32, GRAY, "b", "lm" if x == 110 else "mm")
    for i, key in enumerate((*fixed, "switch", "fallback")):
        h = 393 + 80 * i
        if i >= step + 3:
            break
        rect(68, h - 35, 1784, 70, WHITE, 6)
        rect(68, h - 35, 10, 70, colors[i], 3)
        text(109, h, names[i], 33, INK, "b")
        for k, x in enumerate((710, 1120, 1590)):
            if k == 2 and not step:
                continue
            v = (
                cases[("outage", "reversed")[k]]["means"][key]["completed"]
                if k < 2
                else data["balanced"]["means"][key]
            )
            if (
                (k == 0 and i == 0 and step < 2)
                or (k == 1 and i == 2)
                or (k == 2 and i == step + 2)
                or (k == 0 and i == 4)
            ):
                rect(x - 146, h - 31, 292, 62, MINT if i != 3 else ICE, 7)
            text(x, h, f"{v:.3f}", 39, colors[i], "c", "mm")
    note(
        [
            "Ordinary: CP leads the three fixed policies. Reversed: age wins.",
            "On this mix, the two-model switch finishes 0.094 fewer jobs than fixed oldest first.",
            "CP or oldest gains 0.347 jobs over fixed age on the equal mix. Timing proportions matter.",
        ][step],
        GREEN,
    )


def puzzle(im, step, p):
    start, end = [(0, 88), (88, 197), (197, 359), (359, 359)][step]
    f = round(start + (end - start) * p)
    j = f // 24
    turn = rows[j]
    done = j if f % 24 >= 19 else j - 1
    missed = rows[done]["missed"] if done >= 0 else 0
    header(
        "07    /    MATH CROSS-CHECK",
        "Turn the blocks. Keep the labels.",
        "Separate exact calculation   /   one five cancels in rational cycles   /   turns replay the CP or AMP decisions",
    )
    rect(1320, 0, 600, 78, NAVY)
    text(1850, 40, "COEFFICIENT CUBE    /    5 x 5 x 5", 25, LIGHT, "c", "rm")
    with Image.open(media.CACHE / f"turn{f}.png") as tile:
        im.paste(
            tile.convert("RGB").resize((578, 578), Image.Resampling.LANCZOS), (105, 235)
        )
    rect(742, 280, 1110, 457, WHITE, 8)
    col = purple if turn["alternate"] else BLUE
    label(781, 333, "AMP" if turn["alternate"] else "CP", WHITE, col, 157)
    text(
        980,
        334,
        f"Tick {j + 9}    /    {turn['axis'].upper()} turn    /    slice {turn['layer']}",
        34,
        col,
        "b",
    )
    if step < 2:
        text(784, 442, "125 bins, 1,221 exact terms", 54, INK, "h")
        text(784, 524, "Address = two exponents and the power, mod 5", 35, GRAY, "r")
        text(784, 594, "Gold blocks carry the 244 terms we need.", 36, INK, "b")
        text(784, 676, "CP turns Z. AMP turns X. The bounce is visual only.", 33, GRAY)
    elif step == 2:
        text(784, 437, "Terms recovered after completed turns", 35, INK, "b")
        for i, (title, v, color) in enumerate(
            [("Read by tag", 244, TEAL), ("Read old slots", 244 - missed, RED)]
        ):
            y = 533 + i * 104
            text(784, y, title, 31, INK, "b")
            rect(1060, y - 15, 497, 30, PALE, 6)
            rect(1060, y - 15, 497 * v / 244, 30, color, 6)
            text(1800, y, f"{v} / 244", 33, color, "c", "rm")
    else:
        for i, title in enumerate(["Level r", "Power of 5", "Next digit"]):
            text(937 + 341 * i, 425, title, 30, GRAY, "b", "mm")
        for k, (r, v, _, _, d) in enumerate(
            cube["levels_r_valuation_extra_repeat_digit"]
        ):
            for i, value in enumerate((r, v, d)):
                text(
                    937 + 341 * i,
                    489 + 57 * k,
                    str(value),
                    39,
                    TEAL if i == 2 else INK,
                    "c",
                    "mm",
                )
    note(
        [
            "The cube stores powers of a polynomial, not simulated agents.",
            "Tick 15 changes the axis. A turn permutes addresses, not the integer coefficients.",
            "2,048 final layouts: labels preserved all terms. Fixed slots missed terms in 2,046.",
            "For r = 1 through 4, the three-level difference has valuation 2r - 1 and leading digit 3.",
        ][step]
    )


def close():
    header(
        "08    /    TAKEAWAY",
        "Change the priority. Keep the rule.",
        "Synthetic CUDA schedules   /   ideal live checks   /   no external writers   /   separate exact arithmetic test",
    )
    for i, (title, big, small) in enumerate(
        [
            (
                "Queue controller",
                "Choose the next check.",
                "Release only after confirmation.",
            ),
            ("Coefficient cube", "Move the blocks.", "Read the original labels."),
        ]
    ):
        x = 68 + i * 913
        rect(x, 311, 871, 372, NAVY, 8)
        text(x + 44, 376, title, 32, GOLD, "b")
        text(x + 44, 480, big, 49, WHITE, "b")
        text(x + 44, 591, small, 37, GREEN, "b")
    note(
        "No conflicting grants in 78,848 guarded schedules. This is a simulation, not a production guarantee."
    )


@lru_cache(maxsize=8)
def still(scene, step, phase):
    im = art.canvas()
    if scene == "cube":
        puzzle(im, step, phase / 180)
    elif scene == "close":
        close()
    else:
        {
            "check": check,
            "timing": timing,
            "yield": yields,
            "switch": switch,
            "aggregate": aggregate,
            "jobs": jobs,
        }[scene](step, phase / 180)
    return im


def frame(idx, t, pos):
    scene, step, caption = CUES[idx]
    ticks = {
        "check": 36 if step > 1 else 0,
        "timing": 45 if step == 1 else 0,
        "yield": 40 if step else 0,
        "switch": 20 if step else 0,
        "aggregate": 25,
        "cube": 180 if step < 3 else 0,
    }.get(scene, 0)
    phase = round(round(t * ticks) * 180 / max(1, ticks))
    im = art.canvas(still(scene, step, phase).copy())
    art.footer(caption)
    rect(0, 1070, 1920 * pos, 10, GREEN)
    return im


if __name__ == "__main__":
    media.frame = frame
    media.verify = verify
    media.main()
