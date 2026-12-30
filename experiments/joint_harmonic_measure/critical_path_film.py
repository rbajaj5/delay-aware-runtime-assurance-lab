"""Render the filmed example from the released trace, data and soundtrack."""

import argparse
import csv
import json
import subprocess
import textwrap
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from passage_replay import ROOT, TRACE, fifo, metrics, rows, verify

W, H, F = 1920, 1080, 24
cache = Path("cache")
out = ROOT / "critical_path.mp4"
durations = [19.5, 20.5, 20.5, 21.5, 20.5, 20, 19, 12, 21.5, 21, 21.5, 22.5]
durations.extend([18.5, 17.5, 15.5, 18.5])
durations.extend([20, 20.5, 21, 21])
starts = np.cumsum([0, *durations])
script = [
    [
        [0.3, 4.7, "The last job finishes almost exactly when we expected."],
        [5, 9.4, "So, would you still trust the old schedule?"],
        [9.8, 14.1, "Watch the two lines. They end at the same job,"],
        [14.1, 18.8, "but they tell very different stories about what held it up."],
    ],
    [
        [0.3, 4.4, "Each square is one job at one server."],
        [4.8, 9.5, "To start, the job must arrive, and the server must be free."],
        [10.9, 14.5, "Whichever happens later determines the wait."],
        [
            14.9,
            19.7,
            "Trace those dependencies back from the finish. That's the critical path.",
        ],
    ],
    [
        [
            0.3,
            5.1,
            "Now give each operation a ten percent chance of a fresh service time.",
        ],
        [5.5, 10.2, "The blue line shows the original path. Orange shows the new one."],
        [10.6, 15.1, "In this run, they share just over a third of their operations."],
        [15.5, 19.7, "The finish moves by less than half a percent."],
    ],
    [
        [
            0.3,
            5.8,
            "Across one thousand and twenty-four matched pairs, sixty-five percent of the critical path changed, on average.",
        ],
        [
            6.2,
            11.4,
            "The average absolute change in finish time was just zero point five three percent.",
        ],
        [11.8, 15.8, "But add up the new times along the old path alone,"],
        [16, 20.7, "and you underestimate the finish by nearly five percent."],
    ],
    [
        [0.3, 4.2, "Here's what that means for runtime assurance."],
        [
            4.5,
            10.2,
            "Back in our example, suppose the deadline is two thousand and twenty time units.",
        ],
        [10.5, 13.4, "The old path says there's time to spare."],
        [
            14.5,
            19.7,
            "Check the whole queue, and the finish is actually eight units late.",
        ],
    ],
    [
        [
            0.3,
            5.1,
            "A queue-aware monitor could hold the next release and ask for a new schedule.",
        ],
        [
            5.5,
            10.3,
            "That assumes we know the updated times. In practice we'd need bounds.",
        ],
        [10.7, 14.9, "We measured the timing error, not the safety of that policy."],
        [15.2, 19.2, "When the queue changes, check what's doing the blocking."],
    ],
]
script.extend(
    [
        [
            [0.3, 4.5, "Can a monitor actually prevent a late finish?"],
            [4.9, 9.2, "We tested that on a thousand and twenty-four fresh queues."],
            [
                9.6,
                14.5,
                "Before release, the monitor sees about half the service time changes.",
            ],
            [14.9, 18.45, "If the batch looks late, it checks a second order."],
        ],
        [
            [
                0.75,
                5.9,
                "We charge one time unit for review, and two more to reconsider.",
            ],
            [
                6.25,
                11.25,
                "Even after that delay, this batch finishes twenty-nine units early.",
            ],
        ],
        [
            [0.6, 3.3, "Every job runs. Nothing gets dropped."],
            [
                4.8,
                10.3,
                "With the original order, three hundred and thirty-seven batches finished late.",
            ],
            [
                10.6,
                15.1,
                "With queue-aware replanning, that fell to two hundred and twenty-seven.",
            ],
            [
                15.5,
                20.6,
                "Throughput barely moved. It rose by about a fifth of one percent.",
            ],
        ],
        [
            [1.05, 4.8, "Look at what changed, one batch at a time."],
            [
                5.2,
                10,
                "We rescued a hundred and forty-four batches, but made thirty-four late.",
            ],
            [10.4, 14.6, "Sometimes just paying for the check cost us the deadline."],
            [
                15,
                20.2,
                "And holding without changing the order did worse than doing nothing.",
            ],
        ],
        [
            [
                0.3,
                5.5,
                "When checks were cheap, comparing both orders every time did even better.",
            ],
            [6.4, 10.4, "Tripling the costs favored the selective check."],
            [10.8, 15.5, "At five times the cost, both lost to the original queue."],
            [
                15.9,
                20.8,
                "The monitor helps only if there's time to act on what it finds.",
            ],
        ],
    ]
)
script.append(
    [
        [0.35, 4.1, "Blackness of the noise is a different question."],
        [
            4.4,
            10.5,
            "For the directed landscape, no nonzero additive component survives every time split.",
        ],
        [
            10.9,
            15.4,
            "Our finite queue still shows a strong additive signal at sixteen blocks.",
        ],
        [17.1, 21.9, "Can adding noise make a weak signal easier to detect?"],
    ]
)
script.extend(
    [
        [
            [0.25, 4.3, "Imagine two forecasts, both just short of the deadline."],
            [4.6, 8.2, "A yes or no alarm treats them alike."],
            [
                8.6,
                14.1,
                "Now add a little independent noise to each of thirty-two copies of that alarm.",
            ],
            [14.4, 17.6, "The closer forecast tends to get more votes."],
        ],
        [
            [
                0.35,
                5.4,
                "We ran four thousand and ninety-six new queues on the graphics processor.",
            ],
            [5.7, 10.1, "Close to the deadline, noisy voting improved the ranking."],
            [
                11.4,
                16.4,
                "The full forecast did just as well without adding any noise.",
            ],
        ],
        [
            [0.5, 3.8, "We aimed for a false alarm rate of ten percent."],
            [
                4,
                8.95,
                "The noisy votes caught more impending misses than a simple on or off alarm.",
            ],
            [9.3, 12.6, "Our existing monitor allowed more false alarms, though."],
            [12.7, 14.9, "It still missed fewer deadlines."],
        ],
        [
            [
                0.25,
                5.15,
                "We checked again on eight thousand one hundred and ninety-two more queues.",
            ],
            [
                5.5,
                10,
                "This time we calculated the exact probability of each vote count.",
            ],
            [10.4, 14.7, "Noisy voting and the full forecast were almost tied."],
            [15, 17.9, "Keep the full forecast when you can."],
        ],
    ]
)
script.extend(
    [
        [
            [0.3, 4.45, "What if all thirty-two alarms see the same stale report?"],
            [4.7, 8.9, "They already did. We changed something else this time."],
            [9.2, 14, "Watch what happens as the noise itself becomes shared."],
            [
                14.3,
                19.1,
                "On the right, every alarm now makes exactly the same decision.",
            ],
        ],
        [
            [0.3, 5.2, "We ran eight thousand one hundred and ninety-two new queues."],
            [
                5.55,
                10.1,
                "Each alarm saw the same forecast, with half the updates missing.",
            ],
            [10.4, 15, "Independent signals made close calls easier to rank."],
            [15.3, 19.55, "With more shared interference, that advantage faded."],
        ],
        [
            [2.55, 5.1, "Now look at how many batches finished late."],
            [
                5.4,
                10.65,
                "With moderate correlation, the voting system still beat a single alarm.",
            ],
            [10.98, 14.65, "With almost perfect correlation, it did worse."],
            [15.4, 20, "Keeping the old settings also caused more false alarms."],
        ],
        [
            [1.6, 4.8, "What helped more was changing the information."],
            [
                5.1,
                10.95,
                "We split the alarms into four groups, each receiving a different partial report.",
            ],
            [11.6, 15.4, "Even without added noise, fewer batches finished late."],
            [15.7, 20.1, "Check what your agents share before they count their votes."],
        ],
    ]
)
ink = (19, 35, 53)
muted = (76, 99, 121)
rule = (206, 216, 222)
paper = (247, 249, 248)
blue = (25, 91, 198)
orange = (201, 75, 15)
teal = (0, 117, 103)
white = (255, 255, 255)
red = (168, 43, 61)
trace = json.loads(TRACE.read_text())
verify(trace)
data = rows()
case = trace["pair"]
base, updated, stale, shared = data[case]
gain = metrics(data)
change, shortfall, displaced = gain.mean(0)
old, new = np.asarray(trace["paths"])
k = np.arange(len(old))
match = old == new
corner = np.array(trace["corner"])
dep = fifo(corner)[0]
deadline = 2020
false_clear = (data[:, 2] <= deadline) & (data[:, 1] > deadline)
assert np.all(data[:, 2] <= deadline) and stale <= deadline < updated
assert abs(displaced - 0.65) < 0.005 and abs(change - 0.0053) < 0.00005
chapters = [
    "Critical path",
    "Two dependencies",
    "Resampling",
    "Across runs",
    "Deadline check",
    "Runtime assurance",
    "Release decision",
    "Changed order",
    "Policy test",
    "Paired outcomes",
    "Cost sensitivity",
    "Mathematical limits",
    "Stochastic resonance",
    "Noise sweep",
    "Alarm budget",
    "Independent check",
    "Shared telemetry",
    "Close calls",
    "Deadline outcomes",
    "Different reports",
]
headings = [
    "Same finish? Look at the path.",
    "Why a job has to wait",
    "The order stays fixed. The waits change.",
    "A small shift in time hides a large shift in the path",
    "Would the queue meet the deadline?",
    "Check the queue before releasing more work",
    "Can a different release order prevent a miss?",
    "Two blocks of jobs trade places",
    "Fewer late batches, almost the same throughput",
    "Who benefits, and who finishes late?",
    "The cost of a check can reverse the result",
    "Blackness of the noise",
    "Two quiet alarms can hide different risks",
    "A little noise helps when 32 alarms vote",
    "More warnings can mean fewer late batches",
    "Keep the full forecast when you can",
    "When 32 votes become one",
    "Shared noise erases the gain on close calls",
    "When does voting beat the single alarm?",
    "Give the alarms different observations",
]
labels = [
    f"REPLAY   /   PAIR {case}",
    "REPLAY   /   FIRST 5 JOBS",
    f"REPLAY   /   PAIR {case}",
    "CUDA   /   1,024 PAIRS",
    f"ILLUSTRATION   /   PAIR {case}",
    "FIRST STUDY   /   NO INTERVENTION",
    "FRESH QUEUES   /   HALF THE UPDATES VISIBLE",
    "FRESH QUEUE 12   /   DEADLINE 2,020",
    "1,024 FRESH QUEUES   /   HALF THE UPDATES VISIBLE",
    "QUEUE-AWARE VS. FIFO   /   SAME 1,024 BATCHES",
    "1,024 FRESH QUEUES   /   HALF THE UPDATES VISIBLE",
    "SEPARATE BLOCK STUDY   /   64 x 64 GRID",
    "TWO TEST QUEUES   /   DEADLINE 2,020",
    "810 OF 4,096 QUEUES   /   WITHIN 5 TIME UNITS",
    "4,096 TEST QUEUES   /   AVERAGE OF 16 TRIALS",
    "8,192 NEW QUEUES   /   EXACT VOTE PROBABILITIES",
    "SAME PARTIAL REPORT   /   32 ALARMS   /   NOISE SD 2",
    "1,659 CLOSE CALLS AMONG 8,192 NEW QUEUES   /   50% UPDATE PROBABILITY",
    "8,192 NEW QUEUES   /   TARGET FALSE ALARM RATE 10%   /   NOISE SD 2",
    "SAME 8,192 QUEUES   /   ONLY THE ALARM INPUTS CHANGE",
]


@lru_cache(maxsize=900)
def label(s, size, bold):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    f = ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / face), size)
    l, t, r, b = f.getbbox(s)
    m = Image.new("L", (r - l + 2, b - t + 2))
    ImageDraw.Draw(m).text((1 - l, 1 - t), s, font=f, fill=255)
    return np.asarray(m)


def txt(x, y, s, sz=32, c=ink, bold=False, align="left"):
    a = label(str(s), sz, bold)
    h, w = a.shape
    x = int(x - {"left": 0, "center": 0.5, "right": 1}[align] * w)
    y = int(y - h / 2)
    assert x >= 0 and x + w <= W and 0 <= y <= H - h, (x, y, s)
    dst = im[y : y + h, x : x + w]
    alpha = cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    cv2.multiply(dst, cv2.bitwise_not(alpha), dst, scale=1 / 255)
    cv2.add(dst, cv2.multiply(alpha, (*c, 0), scale=1 / 255), dst)
    return w


def line(x, y, x2, y2, c=rule, w=2):
    cv2.line(im, (round(x), round(y)), (round(x2), round(y2)), c, w, cv2.LINE_AA)


def dot(x, y, c, r=10):
    cv2.circle(im, (round(x), round(y)), r, c, -1, cv2.LINE_AA)


def box(x, y, x2, y2, c):
    im[round(y) : round(y2), round(x) : round(x2)] = c


def ramp(t, a, b):
    v = max(0, min(1, (t - a) / (b - a)))
    return v * v * (3 - 2 * v)


def legend(x, y, name, c):
    line(x, y, x + 57, y, c, 8)
    txt(x + 76, y, name, 28, c, True)


def base_frame(i):
    im[:] = paper
    box(0, 0, W, 88, ink)
    txt(76, 44, "RAVI BAJAJ    /    QUEUE-AWARE AUTONOMY", 25, white, True)
    txt(
        1840,
        44,
        f"{i + 1:02}    /    {chapters[i].upper()}",
        25,
        (158, 235, 218),
        True,
        "right",
    )
    txt(76, 162, headings[i], 54 if i in (3, 8) else 59, ink, True)
    txt(80, 241, labels[i], 25, teal, True)
    txt(
        1840,
        241,
        "SYNTHETIC   /   FIFO TANDEM QUEUE"
        if i < 6 or i == 11
        else "SYNTHETIC   /   CUDA POLICY TEST",
        24,
        muted,
        True,
        "right",
    )
    line(80, 281, 1840, 281)


def captions(i, t):
    box(0, 925, W, H, ink)
    for a, b, s in script[i]:
        if a - 0.14 <= t <= b + 0.18:
            lines = textwrap.wrap(s, 75)
            for j, row in enumerate(lines):
                txt(
                    W // 2,
                    998 + (j - (len(lines) - 1) / 2) * 47,
                    row,
                    36,
                    white,
                    False,
                    "center",
                )
            break
    box(0, 1073, W, 1080, (68, 82, 98))
    box(0, 1073, W * (starts[i] + t) / starts[-1], 1080, (73, 204, 188))


def route_chart(t, replay):
    # Rotated grid coordinates: (i+j,i-j) retain both lattice indices.
    x = 164 + k * 1582 / 1022

    def y(p):
        return 687 - (2 * p - k) * 3.1

    p = np.column_stack((x, y(old))).round().astype(np.int32)
    q = np.column_stack((x, y(new))).round().astype(np.int32)
    for v in (-40, 0, 40, 80):
        yy = 687 - 3.1 * v
        line(164, yy, 1746, yy, rule if v else (153, 173, 185))
        txt(137, yy, str(v), 23, muted, False, "right")
    for j in (0, 255, 511, 767, 1022):
        line(x[j], 367, x[j], 823, (221, 227, 230))
        txt(x[j], 851, f"{j + 1:,}", 23, muted, False, "center")
    txt(83, 323, "Job index minus server index", 25, muted)
    txt(954, 892, "Operation along the critical path", 25, muted, False, "center")
    legend(935, 324, "Original", blue)
    legend(1210, 324, "Updated", orange)
    legend(1510, 324, "Shared", teal)

    def draw(arr, end, c):
        cv2.polylines(im, [arr[:end]], False, c, 5, cv2.LINE_AA)
        dot(*arr[end - 1], white, 14)
        dot(*arr[end - 1], c, 10)

    if replay:
        a = len(k)
        b = int(1 + 1022 * ramp(t, 4.85, 11.6))
    else:
        a = int(1 + 1022 * ramp(t, -2.2, 7.6))
        b = int(1 + 1022 * ramp(t, 1, 10.8))
    draw(p, a, blue)
    draw(q, b, orange)
    for lo, hi in zip(run_start, run_end, strict=True):
        if lo >= min(a, b):
            break
        cv2.polylines(im, [p[lo : min(a, b, hi)]], False, teal, 6, cv2.LINE_AA)
        dot(*p[lo], teal, 3)
    if a > 1 and b > 1 and b < len(k):
        line(x[b - 1], 373, x[b - 1], 820, (97, 122, 143), 1)
    if replay and t < 5:
        # These are exactly the resampled cells within the visible diagonal band.
        subset = mask_pts[mask_pts[:, 0] < 164 + 1582 * ramp(t, 0, 4)]
        for dx, dy in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            im[subset[:, 1] + dy, subset[:, 0] + dx] = orange
        box(935, 745, 1720, 815, white)
        txt(
            966,
            781,
            f"{trace['changed'].count('1'):,} of 262,144 times redrawn",
            34,
            orange,
            True,
        )
    elif replay and t >= 10:
        box(187, 373, 645, 474, white)
        txt(204, 404, f"{int(match.sum())} / {len(k):,} shared", 36, teal, True)
        txt(204, 449, f"{100 * shared:.1f}% of the path", 28, muted)
        if t >= 15:
            box(1130, 717, 1714, 804, white)
            txt(1157, 758, f"Finish change   {gain[case, 0]:.2%}", 36, ink, True)
    elif not replay:
        box(187, 373, 645, 463, white)
        txt(204, 401, "512 jobs   /   512 servers", 29, ink, True)
        txt(204, 441, "One service time per operation", 24, muted)
        if t >= 3:
            box(1040, 711, 1714, 808, white)
            txt(1063, 758, f"{base:,.1f}", 42, blue, True)
            txt(1270, 758, "to", 26, muted)
            txt(1329, 758, f"{updated:,.1f}", 42, orange, True)
            txt(1530, 758, "time units", 26, muted)


run_start = np.flatnonzero(np.diff(np.r_[False, match].astype(int)) == 1)
run_end = np.flatnonzero(np.diff(np.r_[match, False].astype(int)) == -1) + 1
mi, mj = np.nonzero(
    np.frombuffer(trace["changed"].encode(), dtype="S1").reshape(512, 512) == b"1"
)
mask_pts = (
    np.array([164 + (mi + mj) * 1582 / 1022, 687 - (mi - mj) * 3.1])
    .T.round()
    .astype(int)
)
mask_pts = mask_pts[(mask_pts[:, 1] > 370) & (mask_pts[:, 1] < 821)]


def dependency(t):
    def xy(i, j):
        return 229 + 148 * j, 442 + 88 * i

    txt(525, 328, "Server", 28, muted, True, "center")
    txt(105, 385, "Job", 27, muted, True, "center")
    for i in range(5):
        txt(xy(0, i)[0], 383, i + 1, 25, muted, True, "center")
        txt(105, xy(i, 0)[1], i + 1, 25, muted, True, "center")
        for j in range(5):
            x, y = xy(i, j)
            hot = (i, j) in ((0, 3), (1, 2)) and t > 4.35
            focus = (i, j) == (1, 3)
            c = (222, 232, 247) if hot else (231, 237, 241)
            if focus:
                c = ink
            if t > 10.7 and (i, j) == (0, 3):
                c = blue
            box(x - 70, y - 40, x + 70, y + 40, c)
            if t > (i + j) * 0.27:
                txt(
                    x,
                    y,
                    f"{dep[i, j]:.2f}",
                    30,
                    white if c in (ink, blue) else ink,
                    True,
                    "center",
                )
    txt(510, 887, "Finish times, in simulation units", 25, muted, False, "center")
    line(960, 343, 960, 871)
    txt(1035, 357, "Job 2 at server 4", 42, ink, True)
    a, b = dep[1, 2], dep[0, 3]
    for j, (name, v, c) in enumerate(
        [("Job arrives", a, muted), ("Server is free", b, blue)]
    ):
        y = 449 + j * 108
        txt(1036, y, name, 32, c, True)
        txt(1784, y, f"{v:.2f}", 34, c, True, "right")
        box(1036, y + 36, 1784, y + 51, (224, 231, 237))
        box(
            1036,
            y + 36,
            1036 + 748 * v / dep[1, 3] * ramp(t, 3.8 + 2.7 * j, 6.9 + 2.5 * j),
            y + 51,
            c,
        )
    if t >= 9.9:
        txt(1036, 689, f"Start at {max(a, b):.2f}", 37, blue, True)
        txt(
            1036,
            756,
            f"{b:.2f}  +  {corner[1, 3]:.2f}  =  {dep[1, 3]:.2f}",
            45,
            ink,
            True,
        )
        txt(1036, 823, "Start  +  service time  =  finish", 29, muted)
    if t >= 14.6:
        for z in range(4, 0, -1):
            v = ramp(t, 14.6 + (4 - z) * 0.9, 15.45 + (4 - z) * 0.9)
            start = np.array(xy(old[z], z - old[z]))
            end = np.array(xy(old[z - 1], z - 1 - old[z - 1]))
            if v > 0:
                for pt in (start, end):
                    i, j = pt
                    cv2.rectangle(im, (i - 71, j - 41), (i + 71, j + 41), teal, 5)
                dot(*(start + [0, -33] + v * (end - start)), teal, 9)


def summary(t):
    txt(86, 350, "512 jobs, 512 servers   /   10% redraw probability", 26, muted)
    fields = [
        (
            "Path replaced",
            displaced,
            2,
            orange,
            0.1,
            "Operations absent from the new path",
        ),
        (
            "Finish change",
            change,
            0,
            blue,
            5.9,
            "Absolute difference relative to the original",
        ),
        (
            "Old path shortfall",
            shortfall,
            1,
            red,
            11.4,
            "Updated finish missed by the old path",
        ),
    ]
    for j, (name, m, col, c, st, helptext) in enumerate(fields):
        y = 455 + 167 * j
        txt(86, y, name, 37, c, True)
        txt(86, y + 48, helptext, 24, muted)
        if t < st:
            continue
        txt(952, y, f"{m:.0%}" if j == 0 else f"{m:.2%}", 66, c, True, "right")
        hist, edges = np.histogram(gain[:, col], bins=45, range=(0, [1, 0.025, 0.1][j]))
        assert hist.sum() == len(data)
        for ix, v in enumerate(hist):
            xx = 1050 + ix * 17
            height = (
                85 * v / hist.max() * ramp(t, st + ix * 0.022, st + 0.9 + ix * 0.022)
            )
            box(
                xx,
                y + 42 - height,
                xx + 14,
                y + 42,
                tuple(int(0.56 * k + 0.44 * 255) for k in c),
            )
        xx = 1050 + 765 * m / edges[-1]
        line(xx, y - 61, xx, y + 42, c, 5)
        txt(1050, y + 66, "0%", 22, muted)
        txt(1814, y + 66, ["100%", "2.5%", "10%"][j], 22, muted, False, "right")
    txt(930, 350, "MEAN", 22, muted, True, "right")
    txt(1430, 350, "RUN COUNTS   /   SEPARATE SCALES", 22, muted, True, "center")


def check(t):
    def clock(v):
        return 575 + (v - 1890) / 165 * 1180

    txt(85, 350, "Updated service times   /   simulation units", 31, muted)
    for z in range(1900, 2051, 25):
        x = clock(z)
        line(x, 435, x, 822)
        txt(x, 856, f"{z:,}", 24, muted, False, "center")
    if t >= 4:
        x = clock(deadline)
        line(x, 424, x, 821, red, 4)
        txt(x, 392, f"Deadline  {deadline:,}", 30, red, True, "center")
    for j, (name, val, c, a) in enumerate(
        [
            ("Original finish", base, blue, -1),
            ("Old path, new times", stale, muted, 9.7),
            ("Full queue, new times", updated, orange, 14),
        ]
    ):
        if t < a:
            continue
        y = 493 + j * 135
        txt(81, y - 24, name, 32, c, True)
        txt(81, y + 26, f"{val:,.1f}", 38, c, True)
        u = clock(1890) + (clock(val) - clock(1890)) * ramp(t, a, a + 1.8)
        line(575, y, u, y, c, 9)
        dot(u, y, c, 14)
        if j and t >= a + 1.8:
            txt(
                974,
                y - 31,
                f"{abs(val - deadline):.1f} units "
                + ("early" if val < deadline else "late"),
                32,
                teal if j == 1 else red,
                True,
            )


def rta(t):
    late = int(false_clear.sum())
    txt(84, 350, "Old path clears all 1,024 at deadline 2,020", 31, muted)
    for i, ok in enumerate(~false_clear):
        j, h = divmod(i, 40)
        x, y = 90 + h * 18, 401 + j * 18
        box(x, y, x + 14, y + 14, ((teal if ok else red) if t > i / 240 else rule))
    txt(820, 462, f"{late}", 80, red, True)
    txt(821, 537, "false clears", 27, red, True)
    txt(820, 606, f"of {len(data):,}", 28, ink)
    txt(821, 738, str(len(data) - late), 54, teal, True)
    txt(821, 796, "on time", 26, teal)
    line(1074, 347, 1074, 853)
    txt(1136, 358, "Proposed RTA release rule", 37, ink, True)
    for j, (title, sub, at) in enumerate(
        [
            ("Refresh", "Update remaining service bounds.", 0),
            ("Recompute", "Check both incoming dependencies.", 3.2),
            ("Hold and replan", "If late or uncertain, defer release.", 6.4),
        ]
    ):
        y = 455 + 137 * j
        dot(1150, y, teal if t >= at else rule, 12)
        if j < 2:
            line(1150, y + 18, 1150, y + 118, rule, 3)
        txt(1190, y, title, 35, ink if t >= at else muted, True)
        txt(1190, y + 48, sub, 28, muted)
    if t > 9.5:
        txt(1136, 858, "Deadline chosen after the runs.", 30, red, True)


def read_policy(name):
    with (ROOT / (name + ".csv")).open() as f:
        return [
            {k: float(v) if k not in ("cohort", "arm") else v for k, v in r.items()}
            for r in csv.DictReader(f)
            if r["cohort"] == "fresh" and float(r["visible"]) == 0.5
        ]


table = read_policy("policy_summary")
episodes = read_policy("policy_pairs")


def summary_at(arm, c=1):
    (row,) = [
        r
        for r in table
        if r["deadline"] == deadline
        and r["review"] == c
        and r["hold"] == 2 * c
        and r["arm"] == arm
    ]
    return row


fifo_row = summary_at("fifo")
mon = summary_at("queue")
rescue = next(r for r in episodes if r["actual"] > deadline >= r["queue_finish"])
loss = next(
    r
    for r in episodes
    if r["actual"] <= deadline < r["queue_finish"] and not r["queue_held"]
)
assert rescue["pair"] == 12 and loss["pair"] == 60
assert (fifo_row["misses"], mon["misses"], mon["saved"], mon["harmed"]) == (
    337,
    227,
    144,
    34,
)
assert (
    round(mon["throughput_pct"], 1) == 0.2
    and round(deadline - rescue["queue_finish"]) == 29
)


def blocks(y, t):
    # Only the batch order changes; IDs and all per-server service times move together.
    p = ramp(t, 0.65, 2.35)
    lift = 58 * (ramp(t, 0, 0.65) - ramp(t, 2.35, 3))
    for j, (name, col) in enumerate(
        [("A   /   Jobs 1 to 256", blue), ("B   /   Jobs 257 to 512", teal)]
    ):
        x = 365 + 695 * (p if not j else 1 - p)
        v = y + (-1 if not j else 1) * lift
        box(x, v - 46, x + 663, v + 46, col)
        txt(x + 331, v, name, 32, white, True, "center")


def decision(t):
    txt(80, 343, "Original order", 36, ink, True)
    txt(1810, 342, "512 jobs   /   512 servers", 29, muted, False, "right")
    blocks(439, 0)
    txt(80, 592, "Before release", 32, ink, True)
    line(372, 593, 1828, 593, rule, 3)
    for j, (name, sub, col, start) in enumerate(
        [
            ("Refresh", "Keep old estimates for missing updates.", blue, 4.6),
            ("Predict", "Recompute the full queue finish.", teal, 9.6),
            ("If late", "Compare both orders. Pick the faster forecast.", orange, 14.6),
        ]
    ):
        x = 84 + 610 * j
        dot(x + 14, 675, col if t >= start else rule, 13)
        txt(x + 48, 676, name, 36, col if t >= start else muted, True)
        for n, s in enumerate(textwrap.wrap(sub, 30)):
            txt(x, 756 + 44 * n, s, 30, ink)
    txt(
        82,
        875,
        "10% redraw probability. Unreported changes stay hidden until execution.",
        28,
        muted,
    )


def switched(t):
    r = rescue
    blocks(408, t)
    txt(80, 401, "Release", 34, ink, True)
    txt(80, 448, "order", 34, ink, True)
    for j, (title, key, col) in enumerate(
        [
            ("A first  /  no monitor", "actual", blue),
            ("B first  /  hold and swap", "queue_finish", teal),
        ]
    ):
        x = 80 + 920 * j
        txt(x, 563, title, 38, col, True)
        line(x, 610, x + 820, 610, rule, 3)
        label = "Forecast: " + format(
            r["forecast" if j == 0 else "alternative"], ",.1f"
        )
        txt(
            x,
            660,
            label + "     |     " + ("No overhead" if j == 0 else "1 review + 2 hold"),
            30,
            muted,
        )
        if t >= 5.6:
            val = r[key]
            txt(x, 759, f"{val:,.1f}", 66, col, True)
            txt(
                x + 364,
                762,
                f"{abs(deadline - val):.1f} units "
                + ("late" if val > deadline else "early"),
                36,
                red if not j else teal,
                True,
            )
    txt(
        80,
        865,
        "The monitor uses forecasts. Actual finishes below the forecasts include all costs.",
        28,
        muted,
    )


def policy_plot(t):
    txt(82, 350, "Late batches out of 1,024", 34, ink, True)
    txt(1640, 350, "Jobs per 1,000 time units", 28, muted, True, "center")
    for j, (key, name, c, start) in enumerate(
        [("fifo", "Original FIFO", blue, 3.9), ("queue", "Hold and replan", teal, 10.2)]
    ):
        r = summary_at(key)
        y = 477 + j * 163
        txt(82, y, name, 35, c, True)
        box(480, y - 32, 1320, y + 32, (226, 231, 233))
        if t < start:
            continue
        p = ramp(t, start, start + 1.6)
        box(480, y - 32, 480 + 840 * r["misses"] / 400 * p, y + 32, c)
        if p >= 0.99:
            txt(1355, y, str(int(r["misses"])), 45, c, True)
        if t >= 14.65:
            txt(1640, y, f"{r['jobs_per_1000']:.2f}", 46, c, True, "center")
    for n in range(5):
        txt(480 + 210 * n, 719, str(n * 100), 25, muted, False, "center")
    if t > 13.5:
        txt(
            82,
            817,
            f"Miss rate down {mon['net_pp']:.2f} percentage points",
            40,
            teal,
            True,
        )
        txt(
            82,
            876,
            f"95% paired bootstrap interval: {mon['net_lo']:.2f} to {mon['net_hi']:.2f} points",
            27,
            muted,
        )
    if t >= 15.4:
        txt(
            1830,
            817,
            f"Throughput  +{mon['throughput_pct']:.2f}%",
            40,
            teal,
            True,
            "right",
        )
        txt(
            1830,
            876,
            f"95% interval: +{mon['throughput_lo']:.2f}% to +{mon['throughput_hi']:.2f}%",
            27,
            muted,
            False,
            "right",
        )


def paired(t):
    txt(82, 340, "Each square is one batch", 33, ink, True)
    for i, r in enumerate(episodes):
        y, x = divmod(i, 40)
        after = r["queue_finish"] > deadline
        before = r["actual"] > deadline
        col = rule
        if before != after and t >= 4.5 + i / 246:
            col = red if after else teal
        box(84 + 20 * x, 393 + 19 * y, 100 + 20 * x, 408 + 19 * y, col)
    for j, (title, count, c) in enumerate(
        [
            ("late to on time", mon["saved"], teal),
            ("on time to late", mon["harmed"], red),
            ("unchanged status", len(episodes) - mon["saved"] - mon["harmed"], muted),
        ]
    ):
        x = 939 + 310 * j
        txt(x, 423, str(int(count)), 55, c, True)
        txt(x, 493, title, 26, c, True)
    line(936, 554, 1820, 554)
    if t >= 9.5:
        txt(940, 625, "Batch 60   /   review alone", 34, ink, True)
        txt(
            940,
            693,
            f"{loss['actual']:,.2f}  +  1  =  {loss['queue_finish']:,.2f}    (late)",
            35,
            red,
            True,
        )
    if t >= 14.6:
        txt(940, 800, "Holding without a new order", 32, ink, True)
        txt(
            940,
            856,
            f"{int(summary_at('hold_only')['misses'])} misses vs. {int(fifo_row['misses'])} for FIFO",
            32,
            muted,
        )


def sensitivity(t):
    legend(80, 345, "Hold and replan", teal)
    legend(540, 345, "Always compare both orders", orange)
    legend(1375, 345, "FIFO", blue)
    txt(82, 403, "Late batches", 25, muted, True)

    def yy(v):
        return 756 - (v - 150) * 0.87

    for v in (200, 300, 400, 500):
        line(308, yy(v), 1810, yy(v), rule, 2)
        txt(260, yy(v), v, 25, muted, False, "right")
    y = yy(fifo_row["misses"])
    line(308, y, 1810, y, blue, 4)
    txt(260, y, int(fifo_row["misses"]), 26, blue, True, "right")
    for arm, c in [("always", orange), ("queue", teal)]:
        prev = None
        for j, (cost, at) in enumerate([(1, 0), (3, 5.65), (5, 10.5)]):
            x = 530 + j * 565
            if arm == "queue":
                txt(x, 816, f"{cost}  +  {cost * 2}", 31, ink, True, "center")
            if t < at:
                continue
            v = summary_at(arm, cost)["misses"]
            y = yy(v)
            p = ramp(t, at, at + 1.1)
            if prev:
                line(
                    *prev,
                    prev[0] + (x - prev[0]) * p,
                    prev[1] + (y - prev[1]) * p,
                    c,
                    6,
                )
            if p >= 0.99:
                dot(x, y, c, 11)
                txt(
                    x - 40 if cost == 3 and arm == "always" else x + 28,
                    y - 20
                    if cost == 5
                    else y + (-56 if (arm == "always") == (cost != 1) else 42),
                    int(v),
                    31,
                    c,
                    True,
                )
            prev = x, y
    txt(
        1060,
        880,
        "Cost per review  +  additional hold cost   /   simulation time units",
        27,
        muted,
        False,
        "center",
    )


with (ROOT / "passage_blocks.csv").open() as f:
    shares = [r for r in csv.DictReader(f) if r["statistic"] == "last passage"]


def blackness(t):
    txt(82, 331, "Non-Fock factorizations: Tsirelson & Vershik (1998)", 27, muted)
    txt(82, 376, "Projection: Tsirelson (2004), Corollary 7a3(b, c)", 27, muted)
    txt(82, 453, "Directed landscape", 37, ink, True)
    txt(82, 503, "Himwich & Parekh  /  arXiv:2404.16801", 26, muted)
    for j, s in enumerate(
        [
            "No nonzero square-integrable component",
            "is additive across every time split.",
        ]
    ):
        txt(82, 568 + 44 * j, s, 32, teal if t >= 4 else muted, True)
    txt(82, 683, "This does not require zero correlation.", 28, ink)
    txt(82, 726, "No such claim for this grid or the ReLU meter.", 28, ink)
    line(970, 340, 970, 738, rule, 3)
    txt(1030, 355, "Additive share of finish variance", 36, ink, True)
    for i, row in enumerate(shares):
        y = 433 + i * 64
        value = float(row["additive_share"])
        c = teal if i == 4 else blue
        txt(1030, y, row["blocks"] + (" block" if not i else " blocks"), 26, muted)
        box(1200, y - 14, 1660, y + 14, rule)
        p = ramp(t, 8 + i * 0.85, 9.4 + i * 0.85)
        box(1200, y - 14, 1200 + 460 * value * p, y + 14, c)
        if p >= 0.98:
            txt(1830, y, f"{value:.1%}", 30, c, True, "right")
    if t >= 15.6:
        box(78, 775, 1840, 893, (222, 236, 243))
        txt(108, 835, "Stochastic resonance", 35, ink, True)
        txt(
            597,
            835,
            "Can noise improve weak-signal detection?  Let's test it.",
            33,
            ink,
        )


with (ROOT / "resonance.csv").open() as f:
    noise = [
        {k: float(v) if k != "kind" else v for k, v in row.items()}
        for row in csv.DictReader(f)
    ]
with (ROOT / "resonance_check.csv").open() as f:
    check2 = {
        row["arm"]: {k: float(v) for k, v in row.items() if k != "arm"}
        for row in csv.DictReader(f)
    }
with (ROOT / "resonance_pairs.csv").open() as f:
    examples = list(csv.DictReader(f))
near = [
    min(examples, key=lambda row: abs(float(row["forecast"]) - target))
    for target in (2015, 2018)
]
sweep = [r for r in noise if r["kind"] == "votes"]
opt = max(sweep, key=lambda r: r["dev_weak_auc"])
raw = next(r for r in noise if r["kind"] == "raw")
meta = json.loads((ROOT / "resonance_run.json").read_text())
assert opt["sigma"] == meta["selected_sigma"] == 2 and meta["weak"] == 810
assert meta["queues"] == 4096 and check2["votes"]["n"] == 8192


def votes_scene(t):
    txt(82, 355, "Forecast after review", 34, ink, True)
    txt(1082, 355, "32 threshold readings", 34, ink, True, "center")
    txt(1810, 355, "Votes", 34, ink, True, "right")
    j = min(15, int(max(0, t - 8.3) * 1.6))
    for i, r in enumerate(near):
        v = float(r["forecast"]) + 1
        y = 487 + 187 * i
        hits = int(r["votes"].split()[j]) if t >= 8.3 else 0
        txt(82, y - 22, f"{v:,.2f}", 48, blue, True)
        txt(82, y + 41, f"{2020 - v:.2f} units early", 30, muted)
        for k in range(32):
            x = 598 + (k % 16) * 62
            yy = y - 28 + (k // 16) * 58
            dot(x, yy, orange if k < hits else rule, 21)
        txt(1810, y, f"{hits} / 32", 46, orange if hits else muted, True, "right")
    txt(
        82,
        827,
        "No added noise"
        if t < 8.3
        else f"Noise SD: 2 time units   /   Trial {j + 1} of 16",
        34,
        teal,
        True,
    )
    txt(
        82,
        884,
        "Each orange dot counts a threshold crossing. The service times never change.",
        27,
        muted,
    )


def noise_curve(t):
    txt(81, 345, "Risk ranking near the deadline (AUC)", 32, ink, True)
    for a in (0.50, 0.55, 0.60, 0.65):
        y = 765 - (a - 0.5) * 2300
        line(184, y, 1240, y, rule)
        txt(147, y, f"{a:.2f}", 25, muted, False, "right")
    prev = None
    for i, r in enumerate(sweep):
        x = 211 + 110 * i
        y = 765 - (r["weak_auc"] - 0.5) * 2300
        txt(x, 812, f"{r['sigma']:g}", 24, muted, False, "center")
        p = ramp(t, 1 + 1.0 * i, 2.1 + 1.0 * i)
        if prev:
            line(
                *prev, prev[0] + p * (x - prev[0]), prev[1] + p * (y - prev[1]), blue, 6
            )
        if p >= 0.99:
            dot(x, y, orange if r == opt else blue, 12)
        prev = x, y
    txt(
        715,
        884,
        "Noise SD in time units   /   doubling steps after zero",
        26,
        muted,
        False,
        "center",
    )
    for i, (name, r, c, at) in enumerate(
        [
            ("No noise", sweep[0], blue, 1.8),
            ("32 votes, SD 2", opt, orange, 6.2),
            ("Full forecast", raw, teal, 11.85),
        ]
    ):
        y = 412 + i * 166
        txt(1340, y, name, 32, c, True)
        if t >= at:
            txt(1340, y + 71, f"{r['weak_auc']:.3f}", 52, c, True)
    if t >= 11.85:
        y = 765 - (raw["weak_auc"] - 0.5) * 2300
        line(184, y, 1240, y, teal, 2)
        dot(651, 765 - (opt["weak_auc"] - 0.5) * 2300, orange, 11)


def alarm_scene(t):
    txt(80, 340, "Detection target: late after review if we do not hold", 33, ink, True)
    for x, s in [
        (80, "Alarm"),
        (946, "Misses caught"),
        (1390, "False alarms"),
        (1813, "Late after action"),
    ]:
        txt(x, 442, s, 29, muted, True, "left" if x == 80 else "right")
    for j, (name, r, c, at) in enumerate(
        [
            ("On / off", sweep[0], blue, 1),
            ("Noisy votes", opt, orange, 4.1),
            ("Full forecast", raw, teal, 7),
            ("Original policy", meta["default"], ink, 9.3),
        ]
    ):
        y = 519 + 88 * j
        line(80, y - 44, 1813, y - 44, rule)
        if t >= at:
            txt(80, y, name, 34, c, True)
            for x, v in [
                (946, f"{r['tpr']:.1%}"),
                (1390, f"{r['fpr']:.1%}"),
                (1813, f"{r['miss_pct']:.2f}%"),
            ]:
                txt(x, y, v, 38, c, True, "right")
    txt(
        82,
        875,
        "First three rows: 10% false-alarm target. Original policy: no such constraint.",
        29,
        muted,
    )


def replication_scene(t):
    txt(82, 342, "Late after intervention   /   lower is better", 34, ink, True)
    for j, (name, key, c) in enumerate(
        [
            ("On / off", "bit", blue),
            ("Noisy votes", "votes", orange),
            ("Full forecast", "raw", teal),
            ("Offset thresholds", "staggered", muted),
        ]
    ):
        r = check2[key]
        y = 457 + j * 99
        txt(82, y, name, 33, c, True)
        box(516, y - 22, 1456, y + 22, rule)
        p = ramp(t, j * 1.3, 1.8 + j * 1.3)
        box(516, y - 22, 516 + 940 * p * r["miss_pct"] / 25, y + 22, c)
        if p >= 0.99:
            txt(1790, y, f"{r['miss_pct']:.2f}%", 40, c, True, "right")
    if t >= 8.7:
        txt(
            82,
            856,
            "Noisy votes minus full forecast: 95% interval from -0.07 to +0.05 percentage points.",
            32,
            ink,
            True,
        )


run = json.loads((ROOT / "correlation_run.json").read_text())
ballots = {e["rho"]: e for e in run["examples"]}
with (ROOT / "correlation_sweep.csv").open() as f:
    correlated = {
        (r["scene"], float(r["rho"]), float(r["sd"])): r for r in csv.DictReader(f)
    }
assert len(correlated) == 320 and run["n_test"] == 8192 and run["votes"] == 32


def metric(key, rho, sd=2, name="shared"):
    return float(correlated[name, rho, sd][key])


def shared_votes(t):
    trial = min(15, int(t * 0.85))
    margin = ballots[0]["margin"]
    txt(
        84,
        342,
        f"One batch forecast to finish {abs(margin):.2f} units early",
        33,
        ink,
        True,
    )
    txt(1840, 342, f"Noise draw   {trial + 1:02} / 16", 30, muted, True, "right")
    for x, rho, title in [
        (380, 0, "Independent"),
        (960, 0.5, "Partly shared"),
        (1540, 1, "Identical"),
    ]:
        bits = ballots[rho]["bits"][trial]
        txt(x, 435, title, 38, ink, True, "center")
        txt(x, 488, f"Noise correlation {rho:g}", 28, muted, False, "center")
        for j, bit in enumerate(bits):
            dot(
                x + 56 * (j % 8 - 3.5),
                550 + 56 * (j // 8),
                orange if bit else (177, 197, 211),
                20,
            )
        txt(
            x,
            792,
            f"{sum(bits)} / 32",
            44,
            orange if any(bits) else muted,
            True,
            "center",
        )
    dot(466, 867, orange, 12)
    txt(494, 867, "Warn", 29, ink, True)
    dot(683, 867, (177, 197, 211), 12)
    txt(710, 867, "Quiet", 29, ink, True)
    txt(946, 867, "Each dot is one threshold decision.", 29, muted)


def shared_sweep(t):
    txt(85, 343, "Ranking near the deadline", 32, ink, True)
    txt(85, 392, "AUC   /   0.50 is chance", 27, muted)
    xx = lambda j: 204 + j * 111
    yy = lambda v: 777 - (v - 0.50) * 3850
    for level in [0.5, 0.52, 0.54, 0.56, 0.58]:
        y = yy(level)
        line(171, y, 1240, y)
        txt(149, y, f"{level:.2f}", 25, muted, False, "right")
    for j, sd in enumerate(run["sds"]):
        txt(xx(j), 816, f"{sd:g}", 25, muted, False, "center")
    txt(
        700,
        875,
        "Added noise SD in time units  /  tested levels",
        28,
        muted,
        True,
        "center",
    )
    txt(1320, 343, "Noise correlation", 31, ink, True)
    txt(1320, 397, "AUC at SD 2", 27, muted)
    for j, (rho, color) in enumerate([(0, teal), (0.5, blue), (1, orange)]):
        pts = [
            (xx(i), yy(metric("weak_auc", rho, sd))) for i, sd in enumerate(run["sds"])
        ]
        progress = 9 * ramp(t, 1 + j * 2, 8 + j * 3)
        line(1320, 467 + j * 67, 1373, 467 + j * 67, color, 7)
        txt(1404, 467 + j * 67, f"{rho:g}", 31, color, True)
        txt(
            1803,
            467 + j * 67,
            f"{metric('weak_auc', rho):.4f}",
            32,
            color,
            True,
            "right",
        )
        for i, (x, y) in enumerate(pts):
            if i > progress:
                break
            if i < 9:
                f = min(1, progress - i)
                u, v = pts[i + 1]
                line(x, y, x + f * (u - x), y + f * (v - y), color, 5)
            dot(x, y, color, 10 if i == 4 else 6)
    line(1320, 657, 1830, 657)
    txt(1320, 715, "No noise", 29, ink, True)
    txt(1803, 715, f"{metric('weak_auc', 0, 0):.4f}", 31, ink, True, "right")
    if t > 10:
        txt(1320, 803, "At 0.5 correlation, the gain", 27, muted)
        txt(1320, 846, "at SD 2 is uncertain.", 27, muted)


def shared_late(t):
    base = metric("miss_pct", 0, 0)
    txt(86, 345, "Correlation", 30, muted, True)
    txt(610, 345, "Late batches", 30, muted, True, "right")
    txt(733, 345, "Change vs. no noise  /  percentage points", 30, muted, True)
    txt(1832, 345, f"Baseline   {base:.2f}%", 30, ink, True, "right")
    x0 = 1325
    line(x0, 385, x0, 765, ink, 3)
    for j, rho in enumerate([0, 0.5, 0.9, 0.99, 1]):
        y = 426 + j * 74
        miss = metric("miss_pct", rho)
        delta = miss - base
        c = teal if delta < 0 else orange
        txt(95, y, f"{rho:g}", 35, ink, True)
        txt(605, y, f"{miss:.2f}%", 36, c, True, "right")
        x = x0 + delta * 277 * ramp(t, 1.1 * j, 1.1 * j + 2)
        box(min(x, x0), y - 15, max(x, x0), y + 15, c)
        txt(1825, y, f"{delta:+.2f}", 35, c, True, "right")
    line(80, 788, 1840, 788)
    if t < 14.6:
        txt(
            86,
            852,
            "Each vote threshold was recalibrated on separate batches.",
            32,
            ink,
            True,
        )
    else:
        a, b = [metric("locked_fpr", rho) for rho in [0, 1]]
        txt(
            86,
            852,
            f"Fixed cutoff, correlation 0 to 1: false alarms rise from {a:.2%} to {b:.2%}.",
            32,
            red,
            True,
        )


def shared_reports(t):
    for x, scene, title in [
        (485, "shared", "One shared feed"),
        (1430, "four", "Four partial feeds"),
    ]:
        txt(x, 352, title, 38, ink, True, "center")
        for j in range(4):
            col = [blue, teal, orange, ink][j if scene == "four" else 0]
            source = x - 240 + j * 160 if scene == "four" else x
            target = x - 240 + j * 160
            line(source, 427, target, 510, col, 4)
            box(source - 46, 411, source + 46, 446, col)
            for i in range(8):
                dot(target - 45 + 30 * (i % 4), 529 + 32 * (i // 4), col, 11)
        txt(x, 620, "Late batches", 28, muted, True, "center")
        for j, (label, sd) in enumerate(
            [("No added noise", 0), ("Correlation 0.5, SD 2", 2)]
        ):
            rate = metric("miss_pct", 0.5, sd, scene)
            txt(x - 333, 683 + j * 72, label, 31, muted)
            txt(
                x + 330,
                683 + j * 72,
                f"{rate:.2f}%",
                41,
                teal if scene == "four" else ink,
                True,
                "right",
            )
    line(960, 333, 960, 790)
    line(85, 812, 1840, 812)
    txt(
        960,
        868,
        "Four groups see more updates collectively. Dispatch still uses only the first feed.",
        31,
        ink,
        True,
        "center",
    )


def frame(i, t):
    base_frame(i)
    if i in (0, 2):
        route_chart(t, i == 2)
    else:
        {
            1: dependency,
            3: summary,
            4: check,
            5: rta,
            6: decision,
            7: switched,
            8: policy_plot,
            9: paired,
            10: sensitivity,
            11: blackness,
            12: votes_scene,
            13: noise_curve,
            14: alarm_scene,
            15: replication_scene,
            16: shared_votes,
            17: shared_sweep,
            18: shared_late,
            19: shared_reports,
        }[i](t)
    captions(i, t)
    return im


im = np.empty((H, W, 3), np.uint8)


def extras():
    def stamp(t):
        mins, rem = divmod(round(t * 1000), 60000)
        return f"00:{mins:02}:{rem // 1000:02},{rem % 1000:03}"

    blocks = []
    for i, scene in enumerate(script):
        for a, b, s in scene:
            times = f"{stamp(starts[i] + a)} --> {stamp(starts[i] + b)}"
            blocks.append(f"{len(blocks) + 1}\n{times}\n{textwrap.fill(s, width=54)}\n")
    (ROOT / "critical_path.srt").write_text("\n".join(blocks), encoding="utf-8")
    frame(0, 16)
    box(0, 925, W, H, ink)
    cv2.fillConvexPoly(
        im, np.array([[78, 974], [78, 1022], [117, 998]], np.int32), white, cv2.LINE_AA
    )
    minutes, seconds = divmod(round(starts[-1]), 60)
    txt(140, 997, f"Watch   {minutes:02}:{seconds:02}", 33, white, True)
    txt(
        1830,
        997,
        "At 05:10   /   What if 32 alarms share the same noise?",
        32,
        white,
        True,
        "right",
    )
    Image.fromarray(im).resize((1280, 720), Image.Resampling.LANCZOS).save(
        ROOT / "critical_path_preview.png"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--nvenc", action="store_true")
    args = parser.parse_args()
    cache.mkdir(exist_ok=True)
    if not args.render:
        extras()
        snaps = [
            cv2.resize(frame(i, t), (736, 414), interpolation=cv2.INTER_AREA)
            for i, t in enumerate([14, 17, 16, 18, 19, 15.6, 16, 9, 19, 18, 17])
        ]
        Image.fromarray(
            np.vstack([np.hstack(snaps[i : i + 2]) for i in (0, 2, 4)])
        ).save(cache / "critical_preview.png")
        snaps.append(
            cv2.resize(frame(11, 19), (736, 414), interpolation=cv2.INTER_AREA)
        )
        Image.fromarray(
            np.vstack([np.hstack(snaps[i : i + 2]) for i in (6, 8, 10)])
        ).save(cache / "policy_preview.png")
        last = [
            cv2.resize(frame(i, t), (768, 432), interpolation=cv2.INTER_AREA)
            for i, t in enumerate([16, 15, 13, 16], 12)
        ]
        Image.fromarray(np.vstack([np.hstack(last[:2]), np.hstack(last[2:])])).save(
            cache / "noise_preview.png"
        )
        last = [
            cv2.resize(frame(i, t), (768, 432), interpolation=cv2.INTER_AREA)
            for i, t in enumerate([16, 17, 18, 16], 16)
        ]
        Image.fromarray(np.vstack([np.hstack(last[:2]), np.hstack(last[2:])])).save(
            cache / "shared_preview.png"
        )
        return
    dest = cache / "critical_path.mp4"
    narration = cache / "shared_mix.wav"
    enc = (
        ["h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0"]
        if args.nvenc
        else ["libx264", "-preset", "veryfast", "-crf", "18"]
    )
    source = narration if narration.exists() else out
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(F),
            "-i",
            "pipe:0",
            "-i",
            str(source),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            *enc,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "144k",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for i, d in enumerate(durations):
            for j in range(round(d * F)):
                p.stdin.write(memoryview(frame(i, j / F)).cast("B"))
            print("scene", i + 1, flush=True)
    finally:
        p.stdin.close()
        status = p.wait()
    if status:
        raise RuntimeError("FFmpeg failed")
    if narration.exists():
        dest.replace(out)


if __name__ == "__main__":
    main()
