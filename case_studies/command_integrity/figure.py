"""Render a fixed time window of one recorded pair. Requires Matplotlib."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from audit import HERE, POLICIES, read_trace

INK, NOTE, GRID = "#122d39", "#425e6c", "#d2dee2"
RED, TEAL = "#b23b1d", "#007065"
fig = plt.figure(figsize=(14, 7.5), facecolor="#f7fafb")
fig.text(.052, .914, "When a missing receipt becomes a second landing",
         fontsize=25, color=INK, fontweight="bold")
fig.text(.053, .858, "Pad 0   /   Missing acknowledgements   /   Matched seed 45300   /   GPU simulation",
         fontsize=14, color=NOTE)

for j, policy in enumerate(POLICIES):
    trace = read_trace("lost_ack", policy)
    frames = [f for f in trace["frames"] if f["t"] <= 36]
    t = [f["t"] for f in frames]
    occupancy = [len(f["occupancy"][0]) for f in frames]
    grant = next(e["t"] for e in trace["events"] if e["event"] == "GRANT" and e["drone"] == 4)
    x = .072 + .49*j
    color = [RED, TEAL][j]
    fig.text(x, .754, ["Timeout", "Queue-aware"][j], fontsize=19, fontweight="bold", color=color)
    fig.text(x, .703, f"Drone 4 gets clearance at {grant:.2f} s", fontsize=14, color=INK)
    top = fig.add_axes([x, .421, .398, .225])
    bottom = fig.add_axes([x, .16, .398, .155])
    for ax in (top, bottom):
        ax.set_xlim(0, 36)
        ax.xaxis.set_major_locator(MultipleLocator(6))
        ax.tick_params(colors=NOTE, labelsize=12, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_facecolor("#ffffff")
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=.8)
        ax.axvline(grant, color=color, linestyle=":", linewidth=2)
    top.set_ylim(0, 4)
    top.tick_params(labelbottom=False)
    top.set_ylabel("Height (m)", color=NOTE, fontsize=12)
    for drone, style, line_color in [(0, "-", INK), (4, "--", color)]:
        z = [f["position"][drone][2] for f in frames]
        top.plot(t, z, style, color=line_color, lw=2.6, label=f"Drone {drone}")
    top.legend(loc="upper center", bbox_to_anchor=(.5, -.08), ncol=2, fontsize=12,
               frameon=False,
               labelcolor=INK, borderaxespad=.25, columnspacing=1)
    bottom.fill_between(t, 0, occupancy, step="post", color=color, alpha=.14)
    bottom.step(t, occupancy, where="post", lw=2.5, color=color)
    bottom.set_ylim(0, 4.3)
    bottom.set_yticks([0, 1, 2, 3, 4])
    bottom.set_ylabel("In pad zone", color=NOTE, fontsize=12)
    bottom.set_xlabel("Simulated time (s)", color=NOTE, fontsize=12, labelpad=6)
    bottom.text(.98, .82, f"Peak: {max(occupancy)}", transform=bottom.transAxes,
                color=color, fontsize=13, fontweight="bold", ha="right", va="top")
fig.text(.053, .027, "Dotted line: second clearance.  Lower plots count all drones in the zone, not collisions.  First 36 of 100 seconds.",
         color=NOTE, fontsize=12)
fig.savefig(HERE / "landing.png", dpi=135)
