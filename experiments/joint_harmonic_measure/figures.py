"""Generate the printable figures from the measured summaries."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("results")
navy = "#182b45"
teal = "#007d6f"
red = "#af3f30"
blue = "#245cc7"
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": navy,
        "font.size": 10,
        "axes.labelcolor": navy,
        "axes.edgecolor": "#aab5bf",
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "axes.grid": True,
        "grid.color": "#e4e9ef",
        "axes.axisbelow": True,
    }
)


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(
            root / (name + "." + ext),
            dpi=200,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


def values(rows, k):
    return np.array([float(r[k]) for r in rows])


def make():
    tasks = ["circles", "moons", "mixture"]
    groups = ["test_" + t + "_2_4_normal" for t in tasks]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for j, (name, color) in enumerate(
        zip(["Circles", "Moons", "XOR mixture"], [blue, red, teal])
    ):
        rows = [r for r in read("curves") if r["group"] == groups[j]]
        for ax, k in zip(axes, ["outcome", "velocityJ", "cmi"]):
            ax.plot(
                values(rows, "step"),
                values(rows, k),
                color=color,
                lw=2,
                marker=".",
                label=name,
            )
            ax.set_xlabel("Optimizer updates")
        axes[1].scatter(
            [0, 60, 120],
            values(rows, "nullspeed")[[0, 6, 12]],
            color=color,
            marker="x",
            s=60,
        )
    for ax, title, unit in zip(
        axes,
        [
            "Held-out linear probe",
            "Facet motion per update",
            "Conditional label association",
        ],
        [
            "Accuracy",
            "Fisher–Rao speed   (× = independent redraw)",
            "Rotation-null corrected CMI (nats)",
        ],
    ):
        ax.set_title(title, loc="left")
        ax.set_ylabel(unit)
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, "trajectories")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    for i, ax in enumerate(axes):
        rows = [r for r in read("frontier") if r["group"] == groups[i]]
        ax.set_title(["Circles", "Moons", "XOR mixture"][i], loc="left")
        for r, label, col in zip(
            rows, ["Zero", "Core", "Geometry", "Joint"], [navy, blue, red, teal]
        ):
            x, y = float(r["ms"]), float(r["mae"])
            ax.scatter(x, y, color=col, s=48)
            top = label == "Core"
            ax.annotate(
                label,
                (x, y),
                xytext=(0, -17 if top else 9),
                textcoords="offset points",
                ha="center",
                color=col,
            )
        good = [r for r in rows if r["efficient"] == "True"]
        ax.plot(values(good, "ms"), values(good, "mae"), color=blue, lw=1.1)
        ax.margins(x=0.2, y=0.25)
        ax.set_xlabel("Cumulative stage cost (ms / seed / checkpoint)")
    axes[0].set_ylabel("MAE (pp per update)")
    save(fig, "cost")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    data = json.loads((root / "checks.json").read_text())
    a, b = axes
    s = [r for r in data["epsilon"] if r["n"] == 16384]
    for key, label, color in [
        ("true_delta", "Exact change", navy),
        ("paired_sd", "Paired sampling SD", teal),
        ("independent_sd", "Independent SD", red),
    ]:
        a.loglog(
            values(s, "epsilon"), values(s, key), color=color, marker=".", label=label
        )
    a.set_title("Wedge: resolving a small perturbation", loc="left")
    a.set_xlabel("Start displacement ε")
    a.set_ylabel("Probability units")
    a.legend(frameon=False)
    v = data["viscosity"]
    b.loglog(values(v, "epsilon"), values(v, "delta_from_cone"), marker="o", color=blue)
    b.set_title("Annulus: vanishing viscosity", loc="left")
    b.set_xlabel("Coefficient of Δu")
    b.set_ylabel("Midpoint value minus 0.5")
    save(fig, "resolution")


if __name__ == "__main__":
    make()
