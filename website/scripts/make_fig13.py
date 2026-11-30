#!/usr/bin/env python3
"""Paper-style replacement for Figure 13 (U-Maze position coverage, 50 rollouts).

Reads the cache written by ``extract_trajectories.py`` (including any ``--override``)
and draws it in the style of the website animation (``render_animation.py``):
solid wall fill, thin semi-transparent rollouts in the animation palette, ROVER
highlighted in red.
Top row: state observations; bottom row: pixel observations, as in the paper.

    MUJOCO_GL=egl conda run -n dist_matching python website/scripts/make_fig13.py --out-dir figures_paper
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
os.environ.setdefault("MUJOCO_GL", "egl")

METHODS = ("random", "rnd", "cic", "smm", "icm_apt", "maxent", "rover")
LABELS = {"random": "Random Policy", "rnd": "RND", "cic": "CIC", "smm": "SMM",
          "icm_apt": "ICM-APT", "maxent": "MAXENT", "rover": "ROVER"}
ROWS = (("states", "States"), ("pixels", "Pixels"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path("~/distribution_matching").expanduser())
    ap.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / "cache/umaze_start_1_1.npz")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", default="umaze_trajectories_fig13")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from render_animation import ROVER_RED, START_RED, VIEW, WALL, traj_color

    rgb = lambda c: tuple(v / 255 for v in c)
    ink, muted = "#30415C", "#748196"

    def draw_panel(ax, trajs, layout, title, cov, rover):
        centre = (np.asarray(layout["maze_lower"]) + np.asarray(layout["maze_upper"])) / 2
        lo, hi = centre - VIEW, centre + VIEW
        ax.add_patch(Rectangle(lo, *(hi - lo), color="white", zorder=0))
        for x, y, w, h in layout["wall_rectangles"]:
            ax.add_patch(Rectangle((x, y), w, h, color=rgb(WALL), lw=0, zorder=1))
        for i, path in enumerate(trajs):  # rollout order: purple first, yellow last
            ax.plot(path[:, 0], path[:, 1], color=rgb(traj_color(i, len(trajs))), lw=1.2,
                    alpha=0.7, zorder=2, solid_capstyle="round", solid_joinstyle="round")
        ax.scatter(*trajs[0, 0], s=9, color=rgb(START_RED), edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        color = ink
        ax.set_title(title, fontsize=9, fontweight="bold", color=color, pad=12)
        ax.text(0.5, 1.015, f"{cov:.1f}%", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8, fontweight="bold", color=muted)

    with np.load(args.cache) as z:
        meta = json.loads(str(z["meta"]))
        data = {k: z[k] for k in z.files if "__" in k}
    layout = {k: np.asarray(v) for k, v in meta["layout"].items()}

    fig, axes = plt.subplots(2, len(METHODS), figsize=(11.0, 3.9))
    for (obs, label), row in zip(ROWS, axes):
        for ax, method in zip(row, METHODS):
            cov = meta["methods"][f"{obs}/{method}"]["coverage_pct_50"]
            draw_panel(ax, data[f"{obs}__{method}"], layout, LABELS[method], cov, method == "rover")
        row[0].text(-0.08, 0.5, label, transform=row[0].transAxes, rotation=90,
                    ha="center", va="center", fontsize=10, fontweight="bold", color=ink)
    fig.subplots_adjust(left=0.03, right=0.99, bottom=0.01, top=0.92, wspace=0.06, hspace=0.32)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"{args.name}.{ext}", bbox_inches="tight", **({"dpi": 300} if ext == "png" else {}))
    print("wrote", *(args.out_dir / f"{args.name}.{e}" for e in ("pdf", "png")))
    print("overrides:", meta.get("overrides"))


if __name__ == "__main__":
    main()
