"""Render the exploratory results without rerunning any simulations."""

import numpy as np

from figures import blue, navy, plt, read, red, save, teal, values


def main():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.5, 4.8))
    fig.subplots_adjust(left=0.061, right=0.981, bottom=0.23, top=0.73, wspace=0.31)
    fig.text(
        0.025,
        0.895,
        "A stable finish can hide a different critical path",
        size=20,
        weight="bold",
    )
    fig.text(
        0.026,
        0.813,
        "A and B: exponential tandem queues.    C: a separate, post-hoc test of the four-gate learning meter.",
        color=navy,
        fontsize=11,
    )
    rows = [r for r in read("passage") if float(r["p"]) == 0.1]
    for key, title, color in [
        ("overlap", "Path retained", teal),
        ("relative_change", "Finish change", blue),
        ("missed_fraction", "Old path shortfall", red),
    ]:
        y = 100 * values(rows, key)
        err = np.array(
            [y - 100 * values(rows, key + "_lo"), 100 * values(rows, key + "_hi") - y]
        )
        a.errorbar(range(3), y, yerr=err, color=color, marker="o", capsize=3, lw=2)
        a.text(2.11, y[-1], title, va="center", color=color, weight="bold", size=9)
    a.set(yscale="log", xlim=(-0.14, 3.88), ylim=(0.32, 105))
    a.set_yticks([0.5, 1, 5, 10, 50, 100], ["0.5%", "1%", "5%", "10%", "50%", "100%"])
    a.minorticks_off()
    a.set_xticks([0, 1, 2], [r["n"] for r in rows])
    a.set_xlabel("Jobs = servers  /  log percentage axis")
    a.set_title("A   Resample 10% of service times", loc="left")
    for kind, label, color in [
        ("fixed path", "Fixed sum", blue),
        ("last passage", "Last passage", teal),
    ]:
        s = [r for r in read("passage_blocks") if r["statistic"] == kind]
        y, lo, hi = (100 * values(s, key) for key in ("additive_share", "lo", "hi"))
        b.plot(range(5), y, "o-", label=label, lw=2, color=color)
        b.fill_between(range(5), lo, hi, color=color, alpha=0.13)
    b.set_xticks(range(5), [1, 2, 4, 8, 16])
    b.set_yticks([60, 70, 80, 90, 100, 110], [f"{i}%" for i in range(60, 111, 10)])
    b.set_ylim(55, 113)
    b.set_xlabel("Time blocks  /  64 jobs, 64 servers")
    b.legend(loc="lower left", frameon=False, ncol=2, fontsize=9)
    b.set_title("B   Additive share of variance", loc="left")
    c.set_title("C   Largest motion vs. average", loc="left")
    c.axvline(0, color="#83919c", lw=1.3)
    for data, style, offset, title, color in [
        ("conformal", "o", 0.13, "All", teal),
        ("conformal_strata", "s", -0.13, "Near gate", red),
    ]:
        s = [
            r
            for r in read(data)
            if r["reference"] == "average" and r.get("subset", "near") == "near"
        ]
        y, lo, hi = (1000 * values(s, key) for key in ("gain", "lo", "hi"))
        c.errorbar(
            y,
            np.array([2, 1, 0]) + offset,
            xerr=[y - lo, hi - y],
            fmt=style,
            capsize=3,
            label=title,
            color=color,
        )
    c.set_yticks([2, 1, 0], ["Moons", "Circles", "Mixture"])
    c.set_ylim(-0.83, 2.45)
    c.set_xlabel("MAE gain  /  0.001 pp per update")
    c.legend(loc="lower right", frameon=False, ncol=2, fontsize=9)
    fig.text(
        0.025,
        0.034,
        "Intervals: pointwise 95% bootstrap.  A: means across 1,024 pairs per size.  B: summed single-block projections.  C: positive favors the maximum.",
        size=10,
    )
    save(fig, "passage")


if __name__ == "__main__":
    main()
