"""Illustrate measured contrasts. Run here; optional rerender using audio from the published movie."""

import csv
import functools
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

base = Path("../../case_studies/harmonic_measure")
sys.path.insert(0, str(base))
import learn
from forecast import predict, series

W, H, F = 1600, 900, 24
video = base / "results/boundary_motion.mp4"
duration = [18, 19, 15, 19, 14, 19, 19, 17]
starts = np.cumsum([0] + duration)
ink = (20, 33, 60)
muted = (89, 105, 132)
blue = (34, 92, 200)
teal = (0, 125, 111)
red = (177, 62, 43)
gold = (255, 185, 68)
white = (255, 255, 255)
pale = (222, 229, 239)
fontroot = Path(get_data_path()) / "fonts/ttf"
titles = [
    "Where does the path land?",
    "A probability you can read from an angle",
    "Two ways to separate two classes",
    "The first forecast moved up on both tasks",
    "The same meter helped one task and hurt the other",
    "Which boundary wins?",
    "A real change can be too small to see",
    "Does joint exit geometry improve the forecast?",
]
chapters = [
    "First contact",
    "Harmonic measure",
    "Representation learning",
    "Updates 10 to 20",
    "Single boundary",
    "Competing boundaries",
    "Resolution test",
    "Held-out results",
]
subtitles = [
    [
        (0, "Watch the dot as it wanders."),
        (3.4, "The blue line is a boundary inside a neural network."),
        (7.6, "On one side, the neuron is active. On the other, it’s off."),
        (13.2, "When the path first touches that line, mark the spot."),
    ],
    [
        (
            0,
            "Repeat that walk, and the landing points spread out in a Cauchy distribution.",
        ),
        (7.4, "Here, three quarters land to the right of zero."),
        (
            11.5,
            "We can get that probability directly from an angle, without simulating a single path.",
        ),
    ],
    [
        (0, "Now compare two learning problems."),
        (3.1, "Separate the rings on the left, and the crescents on the right."),
        (
            8.4,
            "We track how well a straight line can separate the classes inside the network.",
        ),
    ],
    [
        (0, "Look at the first forecast."),
        (2.1, "On circles, the baseline predicted too little improvement."),
        (
            6.6,
            "Adding the boundary measurements raised the forecast, bringing it closer.",
        ),
        (11.4, "On moons, the baseline was already too high."),
        (15.4, "Raising it again made the error worse."),
    ],
    [
        (
            0,
            "Across sixty-four runs per task, average forecast error fell about three percent on circles,",
        ),
        (7.3, "but rose nearly four percent on moons."),
        (10.3, "Motion alone showed the same pattern."),
    ],
    [
        (0, "Now put several boundaries in the way."),
        (3.8, "Follow just one path. Whichever edge it touches first wins."),
        (8.7, "A line hidden behind another edge cannot win."),
        (
            13.2,
            "Drawing an independent landing point for each line would miss that competition.",
        ),
    ],
    [
        (0, "What if we move the starting point just a little?"),
        (5, "In this wedge we know the exact change. It’s small, but it’s real."),
        (10.4, "Even with over sixteen thousand paired samples,"),
        (13.2, "fifty-four out of sixty-four trials registered no change at all."),
    ],
    [
        (0, "Finally, we tested the competing boundaries on fresh runs."),
        (4, "On circles, adding these measurements to a learned geometry model"),
        (8, "actually increased forecast error."),
        (10.1, "On the other two tasks, there was no clear gain."),
        (13.2, "That’s not a signal we’d use to stop training."),
    ],
]


@functools.lru_cache(720)
def sprite(s, size, color, bold):
    f = ImageFont.truetype(
        str(fontroot / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size
    )
    l, t, r, b = f.getbbox(s)
    im = Image.new("L", (r - l + 4, b - t + 4))
    ImageDraw.Draw(im).text((2 - l, 2 - t), s, font=f, fill=255)
    return np.asarray(im)[:, :, None].astype(np.float32) / 255


def txt(x, y, s, size=27, color=ink, bold=False, center=False):
    a = sprite(s, size, color, bold)
    h, w = a.shape[:2]
    x = int(x - w / 2 if center else x)
    y = int(y - h / 2)
    assert x >= 0 and x + w < W and y >= 0 and y + h < H, (s, x, w)
    roi = im[y : y + h, x : x + w]
    roi[:] = roi * (1 - a) + a * np.asarray(color, np.float32)


def line(a, b, col=pale, w=2):
    cv2.line(im, tuple(map(int, a)), tuple(map(int, b)), col, w, cv2.LINE_AA)


def dot(x, y, r, col):
    cv2.circle(im, (int(x), int(y)), int(r), col, -1, cv2.LINE_AA)


def trace(points, col, w=3):
    cv2.polylines(im, [np.int32(points)], False, col, w, cv2.LINE_AA)


def rect(x, y, a, b, col):
    cv2.rectangle(im, (int(x), int(y)), (int(a), int(b)), col, -1)


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def path(start, seed, mode):
    p = np.vstack(
        (
            start,
            start
            + np.cumsum(
                np.random.default_rng(seed).normal(size=(3000, 2)) * 0.05, axis=0
            ),
        )
    )
    idx = (np.abs(p) >= 1).any(1) if mode else p[:, 1] <= 0
    k = np.flatnonzero(idx)[0]
    q = p[: k + 1].copy()
    j = abs(q[-1]).argmax() if mode else 1
    target = np.sign(q[-1, j]) if mode else 0.0
    q[-1] = q[-2] + (q[-1] - q[-2]) * (target - q[-2, j]) / (q[-1, j] - q[-2, j])
    return q


def load_csv(p):
    with p.open() as f:
        return list(csv.DictReader(f))


old = base / "results"
models = json.loads((old / "frozen_2.json").read_text())
test = load_csv(Path("results/errors.csv"))
tasks = ["circles", "moons", "mixture"]
p0 = path(np.array([1.0, 1.0]), 0, False)
p1 = path(np.array([0.4, 0.0]), 9, True)
examples = []
for i, name in enumerate(tasks[:2]):
    f = old / f"test_{name}_2_normal.csv"
    seeds, x, y = series(f)
    pred = predict(models, x)
    a, b = pred["strong"], pred["full"]
    z, l = learn.make(seeds[0], name, 2, "normal")[:2]
    scores = np.genfromtxt(f, delimiter=",", names=True)
    curve = [scores["outcome"][scores["step"] == t].mean() for t in range(0, 121, 10)]
    examples.append(
        (
            z[:256],
            l[:256],
            curve,
            [a[:, 0].mean(), b[:, 0].mean(), y[:, 0].mean()],
            [
                (abs(a - y).mean() - abs(pred[k] - y).mean()) / abs(a - y).mean() * 100
                for k in ("full", "strong_motion")
            ],
        )
    )
checks = json.loads(Path("results/checks.json").read_text())
sens = [q for q in checks["epsilon"] if q["n"] == 16384][:8]
hits = np.random.default_rng(71031).standard_cauchy(120000) + 1
bins = np.linspace(-5, 7, 65)
sides = [0.6, 1.4, 1, 1]
truth = next(q["truth"] for q in checks["controls"] if q["domain"] == "rectangle")


def frame(i, t):
    global im
    im = np.full((H, W, 3), (248, 250, 253), np.uint8)
    txt(68, 54, "RAVI BAJAJ     /     ASSURED AUTONOMY LAB", 21, blue, True)
    txt(1170, 54, f"{i + 1:02}   /   {chapters[i]}", 22, muted, True)
    txt(65, 131, titles[i], 48, ink, True)
    line((68, 197), (1530, 197))
    if i == 0:
        rect(70, 228, 1000, 647, (228, 240, 255))
        txt(90, 255, "Active", 22, blue, True)
        txt(90, 720, "Inactive", 22, muted, True)
        line((70, 648), (1000, 648), blue, 6)
        line((540, 640), (540, 663), ink, 3)
        txt(540, 688, "0", 24, ink, True, True)
        q = p0 * [171, -171] + [540, 648]
        k = 1 + int((len(q) - 1) * min(1, t / 15.6))
        trace(q[:k], teal, 3)
        dot(*q[0], 8, ink)
        dot(*q[k - 1], 16, ink)
        dot(*q[k - 1], 11, gold)
        txt(1060, 285, "ONE ReLU GATE", 23, blue, True)
        txt(1060, 365, "Start  (1, 1)", 38, ink, True)
        txt(1060, 457, "Stop at first contact.", 30)
        txt(1060, 520, "Read the position", 29, muted)
        txt(1060, 565, "along the blue line.", 29, muted)
        if k == len(q):
            txt(1060, 653, f"Hit at  {p0[-1, 0]:+.2f}", 39, teal, True)
        txt(
            70,
            770,
            "Discretized Brownian path   /   first crossing of the sampled segments",
            21,
            muted,
        )
    if i == 1:
        n = 100 + int(119900 * ease(t / 11))
        counts = np.histogram(hits[:n], bins)[0] / (n * np.diff(bins)[0])
        for j, (v, h) in enumerate(zip(bins, counts)):
            rect(
                78 + j * 15,
                688 - min(h, 0.38) * 1100,
                91 + j * 15,
                690,
                teal if v >= 0 else (147, 170, 206),
            )
        x = np.linspace(-5, 7, 400)
        trace(
            np.stack([78 + (x + 5) * 80, 690 - 1100 / (np.pi * (1 + (x - 1) ** 2))], 1),
            ink,
            4,
        )
        line((478, 245), (478, 700), blue, 3)
        for k in [-5, 0, 1, 4, 7]:
            txt(78 + (k + 5) * 80, 718, str(k), 24, ink, False, True)
        txt(
            78,
            773,
            "First-hit location   /   Cauchy(1, 1)   /   tails continue off screen",
            21,
            muted,
        )
        txt(1100, 298, "EXACT PROBABILITY", 23, blue, True)
        txt(1095, 410, "75%", 90, teal, True)
        txt(1100, 514, "P(hit > 0)", 31, ink, True)
        txt(1100, 585, "½ + atan2(1, 1) / π", 29)
        txt(1100, 695, f"{n:,} sampled hits", 24, muted)
    if i in (2, 3, 4):
        for j, (z, l, curve, avg, change) in enumerate(examples):
            x = 405 + 786 * j
            txt(x, 259, ["Concentric circles", "Two moons"][j], 33, ink, True, True)
            if i == 2:
                for (a, b), label in zip(z, l):
                    dot(
                        x + a * 155,
                        485 - b * 135,
                        6 if t > 1 else 4,
                        blue if label < 0 else red,
                    )
                k = min(int(12 * ease((t - 5) / 8)), 12)
                txt(
                    x,
                    741,
                    f"Step {10 * k}    /    probe accuracy  {curve[k] * 100:.1f}%",
                    27,
                    teal,
                    True,
                    True,
                )
            elif i == 3:
                for r, (label, val) in enumerate(
                    zip(["Baseline", "With meter", "Observed gain"], avg)
                ):
                    y = 353 + 115 * r
                    txt(x - 301, y, label, 26, muted)
                    txt(x + 157, y, f"{val:.3f}", 29, ink, True)
                    rect(x - 300, y + 29, x + 300, y + 53, pale)
                    rect(
                        x - 300,
                        y + 29,
                        x - 300 + 600 * val / 0.7 * ease((t - 0.25 - r * 0.95) / 1.9),
                        y + 53,
                        [blue, teal, ink][r],
                    )
                if t > 7 + 5 * j:
                    txt(
                        x,
                        703,
                        [
                            "Closer to the observed gain",
                            "Further above the observed gain",
                        ][j],
                        27,
                        teal if j == 0 else red,
                        True,
                        True,
                    )
            else:
                color = teal if j == 0 else red
                txt(
                    x,
                    406,
                    f"{abs(change[0]) * ease(t / 4):.1f}%",
                    100,
                    color,
                    True,
                    True,
                )
                txt(x, 525, ["lower error", "higher error"][j], 36, ink, True, True)
                txt(x, 640, "Motion alone", 26, muted, False, True)
                txt(
                    x,
                    697,
                    f"{abs(change[1]):.1f}%  " + ["lower", "higher"][j],
                    33,
                    color,
                    True,
                    True,
                )
        line((800, 234), (800, 732))
        txt(
            800,
            780,
            [
                "Fixed input examples   /   accuracy averaged over 64 test seeds",
                "Mean gain in accuracy, percentage points per update   /   64 seeds",
                "Relative change in forecast MAE   /   2D bottleneck   /   12 gates",
            ][i - 2],
            21,
            muted,
            False,
            True,
        )
    if i == 5:
        rect(246, 258, 746, 758, (230, 242, 254))
        for x in [246, 746]:
            line((x, 222), (x, 783), blue, 4)
        for y in [258, 758]:
            line((164, y), (842, y), blue, 4)
        for y in range(230, 760, 24):
            line((888, y), (888, y + 13), red, 4)
        q = p1 * [250, -250] + [496, 508]
        k = 1 + int((len(q) - 1) * ease((t - 0.4) / 8))
        trace(q[:k], teal, 4)
        dot(*q[0], 10, ink)
        dot(*q[k - 1], 15, ink)
        dot(*q[k - 1], 10, gold)
        txt(980, 264, "FIRST EXIT  /  SQUARE", 25, blue, True)
        for j, (side, v) in enumerate(
            zip(["Right", "Left", "Top", "Bottom", "Hidden"], truth + [0])
        ):
            y = 354 + 74 * j
            txt(980, y, side, 27, red if j == 4 else ink)
            rect(1130, y - 9, 1130 + 390 * v * ease(t / 5), y + 9, teal)
            txt(1390, y, f"{100 * v:.1f}%", 26, ink, True)
        txt(980, 742, "Exact probabilities at (0.4, 0)", 23, muted)
    if i == 6:
        group = sens[min(7, int(ease(t / 10) * 7))]
        txt(86, 282, "MOVE THE START", 24, blue, True)
        txt(86, 378, "(1, 1)  →  (1, 1 + ε)", 42, ink, True)
        txt(86, 464, f"ε  =  1 / {int(1 / group['epsilon']):,}", 32)
        txt(86, 559, "Exact change in exit probability", 26, muted)
        txt(86, 642, f"+{group['true_delta']:.8f}", 50, teal, True)
        txt(86, 740, "Right-angle wedge   /   paired threshold draws", 21, muted)
        x = 914
        txt(x, 274, "TRIALS WITH ZERO CHANGE", 22, muted, True)
        for j in range(64):
            dot(
                x + 18 + (j % 8) * 48,
                345 + (j // 8) * 48,
                16,
                red if j < group["zero_pairs"] else pale,
            )
        txt(1350, 510, f"{group['zero_pairs']}/64", 46, red, True)
        txt(x, 740, "16,384 paired draws per trial", 24, muted)
    if i == 7:
        txt(88, 265, "FORECAST MAE     /     LOWER IS BETTER", 23, blue, True)
        txt(755, 265, "Geometry", 25, ink, True)
        txt(1000, 265, "+ Joint exits", 25, ink, True)
        txt(1345, 265, "Change", 25, ink, True)
        for j, k in enumerate(tasks):
            a, b = [
                float(
                    next(
                        r["mae"]
                        for r in test
                        if r["group"] == f"test_{k}_2_4_normal"
                        and r["name"] == model
                        and r["h"] == "1"
                    )
                )
                for model in ["learned", "full"]
            ]
            y = 368 + j * 108
            txt(89, y, ["Circles", "Moons", "XOR mixture"][j], 32, ink, True)
            rect(360, y - 16, 360 + 1350 * a * ease(t / 4), y - 3, blue)
            rect(360, y + 3, 360 + 1350 * b * ease(t / 4), y + 16, red)
            txt(754, y, f"{a:.5f}", 30)
            txt(1000, y, f"{b:.5f}", 30)
            txt(1344, y, f"{b - a:+.5f}", 28, red if j == 0 else muted, True)
        txt(87, 680, "No reliable gain on the three primary tasks.", 33, ink, True)
        txt(
            87,
            746,
            "New 4-gate study   /   64 test seeds per task   /   percentage points per update",
            23,
            muted,
        )
    rect(0, 807, W, H, ink)
    txt(800, 852, [s for tt, s in subtitles[i] if tt <= t][-1], 28, white, False, True)
    rect(0, 894, W * (starts[i] + t) / starts[-1], 900, gold)
    return im


if __name__ == "__main__":
    Path("cache").mkdir(exist_ok=True)
    if "preview" in sys.argv:
        sheet = np.vstack(
            [
                np.hstack(
                    [
                        cv2.resize(
                            frame(2 * i + j, duration[2 * i + j] - 0.1), (640, 360)
                        )
                        for j in range(2)
                    ]
                )
                for i in range(4)
            ]
        )
        Image.fromarray(sheet).save("cache/preview.png")
    else:
        audio = Path("cache/audio.wav")
        source = audio if audio.exists() else video
        out = Path("cache/boundary_motion.mp4")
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
                "-",
                "-i",
                str(source),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "libx264",
                "-threads",
                "5",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "144k",
                "-movflags",
                "+faststart",
                str(out),
            ],
            stdin=subprocess.PIPE,
        )
        for i, dur in enumerate(duration):
            for k in range(dur * F):
                buf = frame(i, k / F)
                if i == 0 and k == F * 15:
                    Image.fromarray(buf).resize((1000, 562)).save(
                        base / "results/boundary_preview.png"
                    )
                p.stdin.write(buf.tobytes())
            print(i, flush=True)
        p.stdin.close()
        if p.wait():
            raise RuntimeError("encoding failed")
        if source == audio:
            out.replace(video)
