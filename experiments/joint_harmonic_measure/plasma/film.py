"""Render the measured phase space, timing, alarm draws and test-set evidence."""

import argparse
import csv
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

OUT = Path("results")
CACHE = Path("../cache")
W, H, F = 1920, 1080, 24
dur = [16, 15.5, 20, 19.5, 16.5, 14.5]
starts = np.cumsum([0, *dur])
script = [
    [
        [0.35, 3.2, "Two beams of electrons are moving in opposite directions."],
        [3.75, 7.05, "Watch the electric field grow as the beams interact."],
        [7.5, 11.65, "The red line marks the event we want to predict."],
        [12.2, 15.2, "Can we get a warning while there is still time to act?"],
    ],
    [
        [0.35, 3.1, "The monitor cannot see the live electric field."],
        [3.42, 6.2, "It sees a noisy measurement that waited in a queue."],
        [6.8, 9.28, "One monitor treats that reading as current."],
        [9.8, 14.7, "The other checks its age and projects the recent trend forward."],
    ],
    [
        [0.35, 4.55, "Now we send one estimate to thirty two alarms."],
        [4.85, 9.45, "We add noise to the alarms, never to the plasma."],
        [
            9.75,
            14.7,
            "Independent draws can turn a weak signal into a handful of votes.",
        ],
        [15.05, 19.8, "When everyone gets the same noise, all agree."],
    ],
    [
        [0.25, 2.48, "Here is the test with partly shared noise."],
        [3.9, 8.8, "The blue bars show how often the warning arrived in time."],
        [
            9.1,
            13.5,
            "Using the age of the report helped, even with fewer false alarms.",
        ],
        [
            13.8,
            18.65,
            "But almost two thirds of the events still lacked a timely warning.",
        ],
    ],
    [
        [0.4, 2.52, "A little noise helped the simple switches."],
        [3.4, 5.86, "Too much noise made the votes less useful."],
        [7.1, 10.6, "We got better results by keeping the full numerical estimate."],
        [
            11.4,
            15.7,
            "That lets us adjust the threshold without throwing information away.",
        ],
    ],
    [
        [0.4, 3, "The biggest surprise was how well a simple forecast worked."],
        [3.39, 7.07, "It always looked four samples ahead, regardless of the delay."],
        [
            8.25,
            13.75,
            "This is an early warning experiment, not a test of reactor control.",
        ],
    ],
]
titles = [
    "When does the electric field take off?",
    "The signal is growing. The packets are late.",
    "Do 32 votes tell us more than one?",
    "Did the warning arrive in time?",
    "How much noise helps?",
    "A simpler forecast won this test",
]
labels = [
    "TWO-STREAM INSTABILITY",
    "TELEMETRY DELAY",
    "NOISE BEFORE THRESHOLDING",
    "HELD-OUT TEST",
    "NOISE SWEEP",
    "FORECAST COMPARISON",
]
navy = (11, 23, 36)
ink = (241, 246, 248)
muted = (165, 188, 205)
grid = (47, 68, 88)
green = (60, 221, 185)
orange = (255, 183, 88)
red = (255, 100, 104)
blue = (98, 173, 255)
lav = (188, 168, 246)
canvas = np.zeros((H, W, 3), np.uint8)
replay = dict(np.load(OUT / "replay.npz"))
meta = json.loads((OUT / "run.json").read_text())
assert meta["example"] == int(replay["index"]) and meta["cross"] == 30
with (OUT / "selected.csv").open() as f:
    sel = {(r["arm"], r["kind"], r["rho"]): r for r in csv.DictReader(f)}
with (OUT / "sweep.csv").open() as f:
    sweep = [
        r
        for r in csv.DictReader(f)
        if r["arm"] == "aware" and (r["rho"] == "0.5" or r["kind"] == "bit")
    ]


def stat(arm, kind="value", rho="", metric="timely"):
    return float(sel[arm, kind, rho]["test_" + metric])


@lru_cache(maxsize=850)
def glyph(s, size, bold):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    font = ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / face), size)
    l, t, r, b = font.getbbox(s)
    mask = Image.new("L", (r - l + 2, b - t + 2))
    ImageDraw.Draw(mask).text((1 - l, 1 - t), s, fill=255, font=font)
    return np.array(mask)


def txt(x, y, s, size=31, c=ink, b=False, align=0):
    g = glyph(str(s), size, b)
    h, w = g.shape
    x, y = round(x - align * w), round(y - h / 2)
    assert x >= 0 and x + w <= W and y >= 0 and y + h <= H, (s, x, y, w, h)
    dst = canvas[y : y + h, x : x + w]
    a = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    cv2.multiply(dst, cv2.bitwise_not(a), dst, scale=1 / 255)
    cv2.add(dst, cv2.multiply(a, (*c, 0), scale=1 / 255), dst)


def line(x, y, u, v, c=grid, w=2):
    cv2.line(canvas, (round(x), round(y)), (round(u), round(v)), c, w, cv2.LINE_AA)


def dot(x, y, c, r=8):
    cv2.circle(canvas, (round(x), round(y)), r, c, -1, cv2.LINE_AA)


def ramp(t, start, end):
    a = min(1, max(0, (t - start) / (end - start)))
    return a * a * (3 - 2 * a)


def phase(i, x0, x1, top, bottom):
    pts = replay["phase"][i]
    x = x0 + pts[:, 0] * (x1 - x0) / (2 * np.pi)
    y = (top + bottom) / 2 - pts[:, 1] * (bottom - top) / 2.9
    for v in [-1, 0, 1]:
        yy = (top + bottom) / 2 - v * (bottom - top) / 2.9
        line(x0, yy, x1, yy)
        txt(x0 - 20, yy, v, 24, muted, False, 1)
    for j, (xx, yy) in enumerate(zip(x, y)):
        dot(xx, yy, green if j < len(pts) // 2 else orange, 4)
    txt(x0, bottom + 12, "0", 24, muted)
    txt(x1, bottom + 12, "2π", 24, muted, False, 1)
    txt(
        (x0 + x1) / 2,
        bottom + 12,
        "Position in the periodic box",
        27,
        muted,
        False,
        0.5,
    )


def plasma(t):
    i = round(min(t / 14, 1) * 440)
    txt(112, 309, "Electron velocity", 32, ink, True)
    txt(938, 309, f"Time  {i * 0.05:05.2f}", 31, green, True, 1)
    phase(i, 137, 942, 372, 775)
    line(1006, 284, 1006, 840)
    txt(1082, 309, "Electric field amplitude", 32, ink, True)
    X = lambda k: 1155 + k * 14.6
    Y = lambda a: 754 - 1310 * a
    for v in [0, 0.12, 0.24]:
        line(X(0), Y(v), X(44), Y(v), red if v == 0.12 else grid, 3)
        txt(1131, Y(v), f"{v:.2f}", 24, red if v == 0.12 else muted, False, 1)
    for k in [0, 10, 20, 30, 40]:
        txt(X(k), 794, k, 25, muted, False, 0.5)
    y = replay["amplitude"]
    k = i / 10
    for j in range(int(k)):
        line(X(j), Y(y[j]), X(j + 1), Y(y[j + 1]), blue, 6)
    line(X(k), 385, X(k), 754, muted)
    dot(X(k), Y(np.interp(k, np.arange(len(y)), y)), ink, 9)
    txt(1470, 856, "Sample tick   /   0.5 normalized time units", 26, muted, False, 0.5)
    txt(
        1083,
        396,
        "Threshold crossing: tick 30" if k >= 30 else "Watch for 0.12",
        28,
        red,
        True,
    )
    txt(108, 860, "Two beams   /   one in four particles shown", 26, muted)


def packets(t):
    k = min(32, 12 + int(t * 1.45))
    arr = replay["arrival"]
    i = np.where(arr <= k)[0][-1]
    x = lambda j: 170 + (j - 8) * 43
    y = lambda v: 728 - 1980 * v
    txt(92, 308, "Live field vs. received estimates", 32, ink, True)
    for v in [0, 0.06, 0.12, 0.18]:
        line(170, y(v), 1202, y(v), red if v == 0.12 else grid)
        txt(150, y(v), f"{v:.2f}", 24, red if v == 0.12 else muted, False, 1)
    for j in range(8, 33, 4):
        txt(x(j), 774, j, 25, muted, False, 0.5)
    a = replay["amplitude"]
    for j in range(8, k):
        line(x(j), y(a[j]), x(j + 1), y(a[j + 1]), ink, 4)
    for j in range(i + 1):
        if 8 <= arr[j] <= k and arr[j + 1] > arr[j]:
            for name, c in [("aware", green), ("blind", orange)]:
                dot(x(arr[j]), y(replay[name][j]), c, 8)
    line(x(k), 345, x(k), 752, blue, 3)
    for j in range(max(8, int(i) + 1), k + 1):
        dot(x(j), 735, lav, 6)
    txt(1300, 314, "Latest packet", 33, ink, True)
    for n, (name, value, c) in enumerate(
        [
            ("Now", k, ink),
            ("Sampled at", i, muted),
            ("Age on arrival", int(arr[i] - i), green),
            ("Still queued", int(k - i), lav),
        ]
    ):
        txt(1300, 410 + 74 * n, name, 31, c)
        txt(1816, 410 + 74 * n, f"{value} ticks", 31, c, True, 1)
    txt(1300, 732, "No repeat votes while waiting.", 28, muted)
    for j, (name, c) in enumerate(
        [
            ("Live field", ink),
            ("Smoothed", orange),
            ("Age adjusted", green),
            ("Pending", lav),
        ]
    ):
        dot(125 + j * 311, 858, c)
        txt(148 + j * 311, 858, name, 28, c, True)
    txt(1816, 858, "Crossing at tick 30", 27, red, True, 1)


def ballots(t):
    # Raw comparators for all acquired samples, before dropping superseded packets.
    j = min(26, 17 + int(t * 0.5))
    txt(
        87,
        305,
        f"Sample {j}   /   estimate {replay['aware'][j]:.3f}   /   switch at 0.060",
        32,
        ink,
        True,
    )
    txt(1832, 305, "Added noise SD 0.010", 30, muted, False, 1)
    for col, (index, rho) in enumerate([(0, "0"), (1, "0.5"), (3, "1")]):
        x = 366 + col * 590
        bits = replay["votes"][index, j]
        txt(x, 416, "Correlation " + rho, 34, blue, True, 0.5)
        for n, bit in enumerate(bits):
            dot(
                x + 54 * (n % 8 - 3.5), 496 + 54 * (n // 8), orange if bit else grid, 19
            )
        txt(
            x, 746, f"{bits.sum()} / 32", 46, orange if bits.any() else muted, True, 0.5
        )
    status = (
        "Superseded on arrival"
        if replay["arrival"][j + 1] == replay["arrival"][j]
        else "Latest on arrival"
    )
    txt(86, 853, "Orange: warning vote before packet selection", 30, orange, True)
    txt(1830, 853, f"{status}   /   tick {replay['arrival'][j]}", 29, muted, False, 1)


def results(t):
    txt(88, 307, "Timely warnings", 34, ink, True)
    txt(1829, 307, "False alarms", 31, muted, True, 1)
    for i, (arm, rho, name) in enumerate(
        [
            ("blind", "0.5", "Delay blind"),
            ("aware", "0.5", "Queue aware"),
            ("aware", "0.0", "Independent noise"),
            ("aware", "1.0", "Identical noise"),
        ]
    ):
        y = 413 + i * 99
        a = stat(arm, "vote", rho)
        c = blue if i < 2 else muted
        txt(88, y, name, 33, ink, True)
        line(520, y, 1350, y, grid, 30)
        line(520, y, 520 + 830 * a / 0.65 * ramp(t, i * 1.3, i * 1.3 + 2.5), y, c, 30)
        txt(1544, y, f"{a:.1%}", 36, c, True, 1)
        txt(1829, y, f"{stat(arm, 'vote', rho, 'fpr'):.2%}", 32, muted, False, 1)
    line(84, 785, 1830, 785)
    txt(
        90,
        840,
        "Blue: correlation 0.5   /   +4.69 percentage points   /   95% interval +3.54 to +5.87",
        30,
        blue,
        True,
    )
    txt(
        90,
        894,
        "Gray: queue-aware controls. Each voting rule was tuned on separate runs.",
        26,
        muted,
    )


def curve(t):
    txt(90, 314, "Timely warnings   /   correlation 0.5", 32, ink, True)
    xx = lambda i: 198 + 110 * i
    yy = lambda a: 754 - a * 640
    for val in [0, 0.2, 0.4, 0.6]:
        line(181, yy(val), 1230, yy(val))
        txt(156, yy(val), f"{val:.0%}", 26, muted, False, 1)
    raw = stat("aware")
    line(181, yy(raw), 1230, yy(raw), green, 4)
    a = [float(r["test_timely"]) for r in sweep]
    for j, r in enumerate(sweep):
        txt(xx(j), 796, f"{float(r['sd']):g}".lstrip("0") or "0", 23, muted, False, 0.5)
        if j > 0 and t >= j * 0.68:
            line(xx(j - 1), yy(a[j - 1]), xx(j), yy(a[j]), blue, 5)
        if t >= j * 0.68:
            dot(xx(j), yy(a[j]), orange if j == 3 else blue, 10)
    txt(699, 866, "Noise SD   /   tested levels", 29, muted, False, 0.5)
    for j, (label, value, c) in enumerate(
        [
            ("Fixed switch", a[0], blue),
            ("Selected noise", a[3], orange),
            ("Full estimate", raw, green),
        ]
    ):
        txt(1325, 333 + 144 * j, label, 30, c, True)
        txt(1325, 394 + 144 * j, f"{value:.1%}", 43, c, True)
    txt(1325, 775, "No votes pass the alarm", 27, muted)
    txt(1325, 819, "budget at the last two levels.", 27, muted)


def finish(t):
    phase(round(288 + 152 * ramp(t, 0, 13)), 141, 862, 342, 753)
    txt(99, 300, "Velocity", 31, ink, True)
    txt(951, 307, "Numerical forecasts", 32, ink, True)
    txt(1834, 307, "Timely", 28, muted, True, 1)
    for i, (k, name) in enumerate(
        [
            ("pilot", "Initial projection"),
            ("blind", "Smoothed, delay blind"),
            ("aware", "Age adjusted"),
            ("raw", "Latest raw reading"),
            ("fixed", "Fixed four ticks"),
        ]
    ):
        y = 399 + i * 85
        c = green if k == "fixed" else ink
        txt(954, y, name, 31, c, k == "fixed")
        txt(1834, y, f"{stat(k):.1%}", 35, c, True, 1)
    line(947, 792, 1837, 792)
    txt(959, 846, "False alarm rates range from 5.1% to 6.8%.", 28, muted)
    txt(99, 850, "Electrostatic model   /   no active control", 27, muted)


def frame(i, t):
    canvas[:] = navy
    txt(84, 65, "RAVI BAJAJ    /    PLASMA  +  QUEUE-AWARE RTA", 25, green, True)
    txt(1835, 65, f"0{i + 1}   /   {labels[i]}", 25, muted, True, 1)
    txt(82, 153, titles[i], 56, ink, True)
    note = [
        "CUDA   /   SIMULATED ELECTRONS    •    RUN 3333    •    NORMALIZED UNITS",
        "REPLAY   /   RUN 3333    •    TIMESTAMPS IN SAMPLE TICKS",
        "ONE PARTLY STALE FEED    •    TRIAL 1    •    RUN 3333",
        "AT LEAST 4 TICKS EARLY    •    2,077 CROSSINGS    •    2,019 NON-EVENTS",
        "QUEUE-AWARE MONITOR    •    5% FALSE ALARM TARGET IN DEVELOPMENT",
        "4,096 TEST RUNS    •    SAME DELAYED TELEMETRY",
    ][i]
    txt(86, 230, note, 24, muted, True)
    line(85, 263, 1836, 263)
    [plasma, packets, ballots, results, curve, finish][i](t)
    line(85, 931, 1836, 931)
    for a, b, s in script[i]:
        if a - 0.12 <= t <= b + 0.17:
            txt(960, 997, s, 35, ink, False, 0.5)
            break
    line(0, 1075, W * (starts[i] + t) / starts[-1], 1075, green, 9)
    return canvas


def render():
    source = CACHE / "plasma.wav"
    dest = OUT / "plasma.mp4"
    output = CACHE / "plasma.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-s",
        "1920x1080",
        "-pix_fmt",
        "rgb24",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-i",
        str(source if source.exists() else dest),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "h264_nvenc" if args.nvenc else "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "144k",
        "-movflags",
        "+faststart",
        str(output),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i, d in enumerate(dur):
            for j in range(round(d * F)):
                p.stdin.write(memoryview(frame(i, j / F)).cast("B"))
            print("scene", i + 1, flush=True)
    finally:
        p.stdin.close()
        status = p.wait()
    if status:
        raise RuntimeError(status)
    if source.exists():
        output.replace(dest)


def extras():
    def stamp(x):
        m, s = divmod(round(1000 * x), 60000)
        return f"00:{m:02}:{s // 1000:02},{s % 1000:03}"

    subs = []
    for i, section in enumerate(script):
        for a, b, s in section:
            subs.append(
                f"{len(subs) + 1}\n{stamp(starts[i] + a)} --> {stamp(starts[i] + b)}\n{s}\n"
            )
    (OUT / "plasma.srt").write_text("\n".join(subs), encoding="utf-8")
    shots = [
        cv2.resize(frame(i, t), (640, 360), interpolation=cv2.INTER_AREA)
        for i, t in enumerate([12.3, 10, 14.6, 13, 12, 8])
    ]
    Image.fromarray(np.vstack([np.hstack(shots[i : i + 2]) for i in (0, 2, 4)])).save(
        CACHE / "plasma_preview.png"
    )
    frame(0, 11.7)
    canvas[945:] = navy
    txt(85, 1000, "PLAY   /   01:42", 34, green, True)
    txt(1831, 1000, "Can a delayed monitor warn in time?", 36, ink, True, 1)
    Image.fromarray(canvas).resize((1280, 720), Image.Resampling.LANCZOS).save(
        OUT / "poster.png"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvenc", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    extras()
    if args.render:
        render()
