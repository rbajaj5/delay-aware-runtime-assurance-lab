"""Compute the empirical frontier and paper figures from retained data only."""

import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from forecast import save

ROOT = Path("results")
TEAL, RED, INK, GREY, GOLD = "#006e69", "#ae4423", "#18283a", "#52657a", "#d99b2b"
TASKS = ("moons", "circles", "mixture")
NAMES = ("Moons", "Circles", "Mixture (transfer)")
mpl.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#adbbc4",
        "axes.labelcolor": GREY,
        "axes.titleweight": "bold",
        "xtick.color": GREY,
        "ytick.color": GREY,
        "svg.fonttype": "path",
        "svg.hashsalt": "hm-2026",
    }
)


def read(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


def write(fig, stem):
    for ext in ("svg", "png"):
        path = ROOT / (stem + "." + ext)
        fig.savefig(
            path,
            dpi=210,
            metadata={"Date": None} if ext == "svg" else {},
        )
        if ext == "svg":
            # Matplotlib adds trailing spaces to multiline path coordinates.
            lines = path.read_text(encoding="utf8").splitlines()
            path.write_text(
                "".join(s.rstrip() + "\n" for s in lines), encoding="utf8", newline="\n"
            )
    plt.close(fig)


def calibration():
    data = json.loads((ROOT / "brownian.json").read_text())
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.85), layout="constrained")
    ax = axs[0]
    for row in data["calibration"]:
        ax.plot(
            np.arange(20) / 20 + 0.025,
            np.array(row["pit_counts"]) / data["n_per_start"] * 20,
            lw=1.25,
            label=f"({row['a']:g}, {row['b']:g})",
        )
    ax.axhline(1, color=INK, ls=":")
    ax.legend(ncols=2, fontsize=8, frameon=False, loc="lower left")
    ax.set(
        ylim=(0.94, 1.055), xlabel="Conditional CDF at hit", ylabel="Relative density"
    )
    ax.set_title("A   Four starting points", loc="left")
    ax = axs[1]
    x = np.linspace(0, 10, 500)
    ax.plot(x, 0.5 + np.arctan(x) / np.pi, color=TEAL)
    ax.scatter(
        [r["ratio"] for r in data["sign"]],
        [r["observed"] for r in data["sign"]],
        s=34,
        color=RED,
        zorder=3,
    )
    observed = next(r["observed"] for r in data["sign"] if r["ratio"] == 1)
    ax.text(1.7, 0.69, f"{observed:.2%} at ratio 1", color=RED)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlabel="Signal / scale", ylabel="Correct sign", ylim=(0.44, 1.02))
    ax.set_title("B   Exact law and sampled hits", loc="left")
    ax = axs[2]
    for key, color, label in [
        ("endpoint_censored", RED, "Endpoints"),
        ("bridge_censored", TEAL, "Bridge check"),
    ]:
        ax.plot(
            range(3),
            [r[key] for r in data["walks"]],
            "o-",
            lw=2,
            color=color,
            label=label,
        )
    ax.axhline(data["walks"][0]["analytic_censored"], color=INK, ls=":", label="Theory")
    ax.set_xticks(range(3), ["1/4", "1/16", "1/64"])
    ax.set(xlabel="Walk step size", ylabel="Censored at time 8", ylim=(0.245, 0.37))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("C   Finite-horizon censoring", loc="left")
    ax.legend(frameon=False, fontsize=9)
    write(fig, "calibration")


def forecasts():
    pairs = read("paired.csv")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), layout="constrained")
    for j, (base, extra, title) in enumerate(
        [
            ("strong", "full", "All diagnostics"),
            ("strong", "strong_motion", "Motion only"),
        ]
    ):
        for i, (d, t) in enumerate((d, t) for d in ("2", "8") for t in TASKS):
            (r,) = [
                r
                for r in pairs
                if (r["arm"], r["task"], r["width"], r["reference"], r["added"])
                == ("normal", t, d, base, extra)
            ]
            y = 5 - i + 0.12 - 0.24 * j
            col = [TEAL, RED][j]
            ax.plot([float(r["lo"]), float(r["hi"])], [y, y], color=col, lw=1.7)
            ax.plot(
                float(r["gain"]),
                y,
                "os"[j],
                ms=5,
                color=col,
                label=title if i == 0 else None,
            )
    ax.axvline(0, ls="--", lw=1, color=GREY)
    ax.axhline(2.5, lw=0.8, color="#dadfe3")
    ax.set_yticks(
        range(6),
        [
            f"{t}   /   {d}D"
            for d in (8, 2)
            for t in reversed(("Moons", "Circles", "Mixture"))
        ],
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("A   Does the meter reduce forecast error?", loc="left")
    ax.set_xlabel("MAE reduction vs strong baseline (pp / step)")
    for k, path in enumerate(["paired.csv", "extension/paired.csv"]):
        records = read(path)
        for i, t in enumerate(TASKS):
            (r,) = [
                r
                for r in records
                if (r["arm"], r["task"], r["width"], r["reference"], r["added"])
                == ("normal", t, "2", "full", "full_mc")
            ]
            y = 2 - i + 0.09 - 0.18 * k
            col = [TEAL, RED][k]
            ax2.plot([float(r["lo"]), float(r["hi"])], [y, y], color=col, lw=1.8)
            ax2.plot(
                float(r["gain"]),
                y,
                "os"[k],
                color=col,
                label=["Primary", "Fresh seeds"][k] if i == 0 else None,
            )
    ax2.set_yticks([2, 1, 0], ["Moons", "Circles", "Mixture"])
    ax2.set_ylim(-0.45, 2.42)
    ax2.axvline(0, color=GREY, ls="--", lw=1)
    ax2.legend(loc="upper right", frameon=False, fontsize=9)
    ax2.set_xlabel("MAE reduction vs exact hits (pp / step)")
    ax2.set_title("B   Does sampling help at width 2?", loc="left")
    fig.supxlabel(
        "Positive favors the addition. Lines: paired 95% intervals over 64 test seeds per condition.",
        fontsize=10,
    )
    write(fig, "forecast")


def learning():
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5), layout="constrained", sharex=True)
    for i, task in enumerate(TASKS):
        for j, d in enumerate((2, 8)):
            ax = axs[j, i]
            rows = read(f"test_{task}_{d}_normal.csv")
            for key, col, title in [
                ("outcome", INK, "Held-out linear"),
                ("hit", TEAL, "Hit / angle (cal.)"),
                ("relu", RED, "ReLU (cal.)"),
            ]:
                a = np.array([float(r[key]) for r in rows]).reshape(13, 64)
                x = np.arange(13) * 10
                mu = a.mean(1)
                se = 1.96 * a.std(1, ddof=1) / 8
                ax.fill_between(x, mu - se, mu + se, alpha=0.13, color=col)
                ax.plot(x, mu, color=col, lw=1.9, label=title)
            ax.yaxis.set_major_formatter(PercentFormatter(1, 1))
            ax.set_title(f"{NAMES[i]}   /   {d}D", loc="left")
            ax.grid(axis="y", alpha=0.25)
            ax.set_xticks([0, 30, 60, 90, 120])
            if j == 1:
                ax.set_xlabel("Optimizer updates")
            if i == 0:
                ax.set_ylabel("Probe accuracy")
    axs[0, 0].legend(loc="lower right", fontsize=8, frameon=False)
    write(fig, "curves")


def frontier():
    rows = read("mae.csv")
    timings = read("timings.csv")
    variants = {
        "strong": "Baseline",
        "strong_hit": "Hit",
        "strong_angle": "Angle",
        "strong_mc": "Sampled",
        "strong_motion": "Motion",
        "full": "Full",
        "full_angle": "Full angle",
        "full_mc": "Full sampled",
    }
    table = []
    for d in ("2", "8"):
        for task in TASKS:
            cells = []
            for name in variants:
                (row,) = [
                    r
                    for r in rows
                    if (r["task"], r["width"], r["arm"], r["name"])
                    == (task, d, "normal", name)
                ]
                cost = (
                    0
                    if name == "strong"
                    else float(
                        np.median(
                            [
                                float(t["microseconds_per_seed"])
                                for t in timings
                                if t["width"] == d and t["variant"] == name
                            ]
                        )
                    )
                )
                cells.append(
                    dict(
                        task=task, width=d, variant=name, us=cost, mae=float(row["mae"])
                    )
                )
            best = float("inf")
            for c in sorted(cells, key=lambda c: (c["us"], c["mae"])):
                c["efficient"] = c["mae"] < best
                best = min(best, c["mae"])
                table.append(c)
    save(ROOT / "frontier.csv", table)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    for ax, t, title in zip(axs, TASKS, NAMES, strict=True):
        subset = [r for r in table if r["width"] == "2" and r["task"] == t]
        efficient = [r for r in subset if r["efficient"]]
        ax.plot(
            [r["us"] for r in efficient],
            [r["mae"] for r in efficient],
            color=TEAL,
            lw=1.6,
        )
        for r in subset:
            ax.scatter(
                r["us"],
                r["mae"],
                s=38,
                color=TEAL if r["efficient"] else "#a4adb7",
                zorder=3,
            )
            if r["efficient"]:
                vertical = (
                    -15 if t == "circles" and r["variant"] == "strong_motion" else 9
                )
                ax.annotate(
                    variants[r["variant"]],
                    (r["us"], r["mae"]),
                    xytext=(
                        24 if r["us"] == 0 else (5 if r["us"] < 100 else -4),
                        vertical,
                    ),
                    ha="left" if r["us"] < 100 else "right",
                    textcoords="offset points",
                    color=INK,
                    fontsize=9,
                )
        ax.margins(x=0.12, y=0.24)
        ax.set_title(title + "   /   2D", loc="left")
        ax.grid(axis="y", alpha=0.28)
        ax.set_xlabel("Added µs per seed and checkpoint")
    axs[0].set_ylabel("Forecast MAE (pp / step)")
    fig.supxlabel(
        "Lower and further left is better. Green: empirical frontier, not a significance test.",
        fontsize=10,
    )
    write(fig, "frontier")


if __name__ == "__main__":
    calibration()
    forecasts()
    learning()
    frontier()
