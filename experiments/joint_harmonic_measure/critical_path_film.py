"""Render the filmed example from the released trace, data and soundtrack."""

import argparse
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
durations = [19.5, 20.5, 20.5, 21.5, 20.5, 20]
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
]
headings = [
    "Same finish? Look at the path.",
    "Why a job has to wait",
    "The order stays fixed. The waits change.",
    "A small shift in time hides a large shift in the path",
    "Would the queue meet the deadline?",
    "Check the queue before releasing more work",
]
labels = [
    f"REPLAY   /   PAIR {case}",
    "REPLAY   /   FIRST 5 JOBS",
    f"REPLAY   /   PAIR {case}",
    "CUDA   /   1,024 PAIRS",
    f"ILLUSTRATION   /   PAIR {case}",
    "PROPOSED MONITOR   /   NOT VALIDATED",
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
    txt(76, 162, headings[i], 54 if i == 3 else 59, ink, True)
    txt(80, 241, labels[i], 25, teal, True)
    txt(1840, 241, "SYNTHETIC   /   FIFO TANDEM QUEUE", 24, muted, True, "right")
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


def frame(i, t):
    base_frame(i)
    if i in (0, 2):
        route_chart(t, i == 2)
    else:
        {1: dependency, 3: summary, 4: check, 5: rta}[i](t)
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
    txt(140, 997, "Watch   02:03", 33, white, True)
    txt(
        1830,
        997,
        f"Batch means:  {displaced:.0%} path change    /    {change:.2%} absolute finish change",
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
            for i, t in enumerate([14, 17, 16, 18, 19, 15.6])
        ]
        Image.fromarray(
            np.vstack([np.hstack(snaps[i : i + 2]) for i in (0, 2, 4)])
        ).save(cache / "critical_preview.png")
        return
    dest = cache / "critical_path.mp4"
    narration = cache / "critical.wav"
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
