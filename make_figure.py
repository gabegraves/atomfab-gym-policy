"""Run python make_figure.py to reproduce both paper figures from the archived data."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.visualization.report_html import lattice_projection
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

FIGURES = Path(__file__).resolve().parent / "figures"
INK = "#173340"
TEAL = "#00796a"
RUST = "#993c20"
FVI = "hybrid_afterstate_fvi"
PPO = "old_mf_edge_ppo"
RING = [37, 38, 39, 40, 23, 22]


def trajectory():
    runs = json.loads((FIGURES / "trial79.json").read_text())
    lattice = Lattice(5, 4)
    xy, bonds = lattice_projection(lattice)
    rotation = np.array([[3**0.5 / 2, -0.5], [0.5, 3**0.5 / 2]])
    xy = (xy - xy[RING].mean(0)) @ rotation / lattice.bond
    fig = Figure(figsize=(7, 2.48), dpi=400)
    FigureCanvasAgg(fig)
    for row, (key, label) in enumerate([(FVI, "FVI"), (PPO, "PPO")]):
        frames = runs[key]
        y = 0.53 - row * 0.49
        filled = len(set(frames[-1]["sites"]).intersection(RING))
        for offset, text, color, weight in [
            (0.245, label, INK, "bold"),
            (0.172, f"{filled}/6 sites", TEAL if filled == 6 else RUST, "bold"),
            (0.101, f"{frames[-1]['exposure']} units", INK, "normal"),
        ]:
            fig.text(0.006, y + offset, text, size=8.8, weight=weight, color=color)
        for col, i in enumerate([0, 1, 2, 3, 4, len(frames) - 1]):
            frame = frames[i]
            x = 0.111 + col * 0.149
            ax = fig.add_axes([x, y + 0.07, 0.142, 0.345])
            ax.set(xlim=(-1.48, 2.48), ylim=(2.14, -1.28), aspect="equal")
            ax.axis("off")
            for u, v in bonds:
                ax.plot(*xy[[u, v]].T, color="#c5d4d5", lw=0.7, zorder=0)
            ax.scatter(*xy.T, s=3, color="#96aaae", zorder=1)
            cycle = RING + RING[:1]
            ax.plot(*xy[cycle].T, color=TEAL, lw=1.05, zorder=2)
            for site in RING:
                ax.add_patch(Circle(xy[site], 0.26, fc="white", ec=TEAL, lw=1, zorder=3))
            for site in frame["sites"]:
                ax.add_patch(Circle(xy[site], 0.173, fc="#ffb546", ec=INK, lw=0.65, zorder=4))
            if i:
                a, b = xy[[frame["origin"], frame["landing"]]]
                ax.annotate("", a + 0.76 * (b - a), a + 0.19 * (b - a),
                            arrowprops=dict(arrowstyle="-|>", lw=1.3, color=RUST,
                                            shrinkA=0, shrinkB=0, mutation_scale=8), zorder=5)
            text = f"{frame['origin']} → {frame['landing']}" if i else "Start"
            fig.text(x + 0.071, y + 0.019, text, ha="center", size=8.1, color=INK)
            if row == 0:
                title = ["Initial", "Shot 1", "Shot 2", "Shot 3", "Shot 4", "Last shot"][col]
                fig.text(x + 0.071, 0.958, title, size=8.6, ha="center", weight="bold", color=INK)
    fig.savefig(FIGURES / "trial79.png")


def high_exposure():
    """Count actual level-3 shots conditional on the pre-action matching bound."""
    counts = Counter()
    with (FIGURES / "paired.csv").open() as source:
        for row in csv.DictReader(source):
            spare = row["spare_shots_before_action"].split()
            levels = row["exposure_levels"].split()
            for margin, level in zip(spare, levels, strict=True):
                counts[row["policy"], int(margin), level == "3"] += 1
    fig = Figure(figsize=(7, 1.08), dpi=400)
    FigureCanvasAgg(fig)
    for j, (key, title, color) in enumerate([
        (FVI, "Afterstate FVI", TEAL),
        ("exposure", "Learned exposure", RUST),
        ("planner", "Risk planner", "#455f83"),
    ]):
        ax = fig.add_axes([0.145 + j * 0.29, 0.025, 0.178, 0.69])
        ax.set(xlim=(0, 1), ylim=(-0.5, 2.5))
        ax.axis("off")
        ax.set_title(title, fontsize=8.8, weight="bold", color=INK, pad=4)
        for margin, row_label in enumerate(["None", "One", "Two"]):
            high = counts[key, margin, True]
            total = high + counts[key, margin, False]
            ax.barh(margin, 1, color="#e5edef", height=0.57)
            ax.barh(margin, high / total, color=color, height=0.57)
            ax.text(1.05, margin, f"{high / total:.0%}", va="center", fontsize=8.4, color=INK)
            if j == 0:
                ax.text(-0.08, margin, row_label, va="center", ha="right", fontsize=8.4, color=INK)
    fig.text(0.002, 0.77, "Spare shots", weight="bold", fontsize=8.4, color=INK)
    fig.savefig(FIGURES / "levels.png")


if __name__ == "__main__":
    trajectory()
    high_exposure()
