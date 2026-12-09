import argparse
import json
import glob
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import load  # noqa: E402
import stats  # noqa: E402

RESULTS = HERE.parents[1] / "results"
OUT = HERE.parents[1] / "results/analysis_v2/figures"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
BLUE, ORANGE, AQUA, NEUTRAL = "#257de0", "#f47230", "#00b894", "#8a8a8a"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
FAMILY = {"no guidance": NEUTRAL, "final chunk": ORANGE, "per step": BLUE, "per step, gated": AQUA,
          "inside the model": "#7b4fd6", "inside the model, gated": "#d6336c"}
EXISTING = [
    ("baseline", "no guidance", 26, 500, 494, 500),
    ("mask w1.5", "final chunk", 40, 500, 474, 500),
    ("negative w2", "final chunk", 82, 500, 388, 500),
    ("paraphrase w2", "final chunk", 97, 500, 396, 500),
    ("negative w2", "per step", 76, 500, 456, 500),
    ("negative w3", "per step", 102, 500, 387, 500),
]


def style(ax, xlabel, ylabel, title):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(OUT / f"{name}.pdf")


def rate(records, field):
    k, n = load.count(records, field)
    lo, hi = stats.wilson(k, n)
    return 100 * k / max(n, 1), 100 * lo, 100 * hi


def pareto(args):
    points = list(EXISTING)
    for spec in args.extra or []:
        label, family, cf_root, cf_config, std_root, std_config = spec.split("|")
        k1, n1 = load.count(load.episodes(RESULTS / cf_root, cf_config), "instructed_placed")
        k2, n2 = load.count(load.episodes(RESULTS / std_root, std_config), "success")
        points.append((label, family, k1, n1, k2, n2))
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style(ax, "Success on standard LIBERO-Object (%)", "Instructed object placed on LIBERO-CF-Object (%)",
          "Counterfactual gain against standard-task cost, n=500 per point")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    xy = np.array([[100 * k2 / n2, 100 * k1 / n1] for _, _, k1, n1, k2, n2 in points])
    front = [i for i, p in enumerate(xy) if not any((q[0] >= p[0] and q[1] >= p[1] and (q != p).any()) for q in xy)]
    order = sorted(front, key=lambda i: xy[i][0])
    ax.plot(xy[order, 0], xy[order, 1], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    for (label, family, k1, n1, k2, n2), (x, y) in zip(points, xy):
        ylo, yhi = stats.wilson(k1, n1)
        xlo, xhi = stats.wilson(k2, n2)
        ax.errorbar(x, y, xerr=[[x - 100 * xlo], [100 * xhi - x]], yerr=[[y - 100 * ylo], [100 * yhi - y]],
                    color=FAMILY[family], linewidth=1, zorder=2)
        ax.scatter([x], [y], s=64, color=FAMILY[family], edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.set_ylim(0, None)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    marks = [ax.transData.transform(p) for p in xy]
    boxes = []
    spots = ((8, 6, "left", "bottom"), (8, -6, "left", "top"), (-8, 6, "right", "bottom"), (-8, -6, "right", "top"),
             (0, 12, "center", "bottom"), (0, -12, "center", "top"))
    for (label, *_), (x, y) in zip(points, xy):
        best = None
        for dx, dy, ha, va in spots:
            text = ax.annotate(label, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, color=INK,
                               fontsize=9)
            box = text.get_window_extent(renderer).expanded(1.05, 1.25)
            clash = sum(box.overlaps(b) for b in boxes) + sum(box.contains(*m) for m in marks)
            if best is None or clash < best[0]:
                if best is not None:
                    best[1].remove()
                best = (clash, text, box)
            else:
                text.remove()
            if clash == 0:
                break
        boxes.append(best[2])
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=8, label=f) for f, c in FAMILY.items()
               if any(p[1] == f for p in points)]
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), label="Pareto frontier"))
    ax.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    ax.set_ylim(0, None)
    save(fig, args.name or "pareto")


def group_color(config):
    if "absentsame" in config or "swapsame" in config:
        return BLUE, "names the same trained spot"
    if "absentother" in config or "swapother" in config:
        return ORANGE, "names the other trained spot"
    return NEUTRAL, "reference"


def bars(args):
    configs = args.configs.split(",")
    fields = args.fields.split(",")
    fig, axes = plt.subplots(1, len(fields), figsize=(1.1 * len(configs) * len(fields) + 2, 4.2), squeeze=False)
    seen = {}
    for ax, field in zip(axes[0], fields):
        style(ax, "", "Episodes (%)", field.replace("_", " ").capitalize())
        for i, config in enumerate(configs):
            records = load.episodes(RESULTS / args.root, config)
            value, lo, hi = rate(records, field)
            color, label = group_color(config)
            seen[label] = color
            ax.bar(i, value, width=0.62, color=color, edgecolor=SURFACE, linewidth=2)
            ax.errorbar(i, value, yerr=[[value - lo], [hi - value]], color=INK, linewidth=1, capsize=2)
            ax.annotate(f"{value:.0f}", (i, hi), textcoords="offset points", xytext=(0, 4), ha="center", color=INK,
                        fontsize=9)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels([c.replace("-step", "").replace("_w", " w") for c in configs], rotation=35, ha="right")
        ax.set_ylim(0, None)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c in seen.items()]
    if len(handles) > 1:
        axes[0][0].legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(args.title or args.root, color=INK, fontsize=12, x=0.02, y=1.04, ha="left")
    save(fig, args.name or f"bars_{args.root}")


def heatmap(args):
    configs = args.configs.split(",")
    grid, tasks = [], None
    for config in configs:
        records = load.episodes(RESULTS / args.root, config)
        tasks = tasks or sorted({r["task"] for r in records})
        grid.append([rate([r for r in records if r["task"] == t], args.field)[0] for t in tasks])
    grid = np.array(grid)
    fig, ax = plt.subplots(figsize=(0.62 * len(tasks) + 3, 0.42 * len(configs) + 1.6))
    image = ax.imshow(grid, cmap=SEQUENTIAL, vmin=0, vmax=100, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color=SURFACE if grid[i, j] > 55 else INK)
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([f"{t + 1:02d}" for t in tasks])
    ax.set_yticks(range(len(configs)))
    ax.set_yticklabels(configs)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(tasks)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(configs)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.set_xlabel("Task", color=MUTED, fontsize=10)
    ax.set_title(args.title or f"{args.field.replace('_', ' ')} per task (%)", color=INK, fontsize=11, loc="left")
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0, labelsize=8)
    save(fig, args.name or f"heatmap_{args.root}_{args.field}")


def trajectories(args):
    configs = args.configs.split(",")
    fig, axes = plt.subplots(1, len(configs), figsize=(3.6 * len(configs), 3.9), squeeze=False, sharex=True, sharey=True)
    for ax, config in zip(axes[0], configs):
        style(ax, "y (m)", "x (m)", config)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        paths = sorted(glob.glob(f"{RESULTS / args.root}/{config}/attempt_t{args.task:02d}*/rollouts/*/trajectories/*.json"))
        entry = None
        for path in paths[: args.episodes]:
            data = json.load(open(path))
            record = load.record(path, config, RESULTS / args.root)
            entry = load.TASKS[record["task_key"]]
            eef = np.array([s["eef_pos"] for s in data["steps"]])
            close = next((i for i, s in enumerate(data["steps"]) if s["action"][6] > 0), len(eef))
            hit = record["first_close"]["label"] == "instructed"
            ax.plot(eef[:close + 1, 1], eef[:close + 1, 0], color=BLUE if hit else NEUTRAL, linewidth=1, alpha=0.5)
        for spot, (x, y) in load.V2["spots"].items():
            ax.scatter([y], [x], marker="s", s=150, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=3)
            ax.annotate(f"spot {spot}", (y, x), textcoords="offset points", xytext=(10, -10), color=INK, fontsize=8)
        if entry and "positions" in entry:
            for obj, (x, y) in entry["positions"].items():
                role = obj == entry.get("instructed")
                ax.scatter([y], [x], s=40, color=ORANGE if role else MUTED, edgecolor=SURFACE, linewidth=1.5, zorder=4)
                if role or obj == entry.get("distractor"):
                    ax.annotate(obj, (y, x), textcoords="offset points", xytext=(6, 6), color=INK, fontsize=8)
        ax.set_aspect("equal")
    handles = [plt.Line2D([], [], color=BLUE, linewidth=1.5, label="reach ends at the instructed object"),
               plt.Line2D([], [], color=NEUTRAL, linewidth=1.5, label="reach ends elsewhere"),
               plt.Line2D([], [], marker="o", linestyle="", color=ORANGE, label="instructed object")]
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(args.title or f"End-effector path until the first grasp, task {args.task + 1:02d}", color=INK,
                 fontsize=12, x=0.02, ha="left")
    save(fig, args.name or f"trajectories_{args.root}_t{args.task:02d}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("pareto")
    p.add_argument("--extra", nargs="*", help="label|family|cf_root|cf_config|std_root|std_config")
    p = sub.add_parser("bars")
    p.add_argument("root")
    p.add_argument("configs")
    p.add_argument("--fields", default="reach,grasp_any,instructed_placed")
    p = sub.add_parser("heatmap")
    p.add_argument("root")
    p.add_argument("configs")
    p.add_argument("--field", default="reach")
    p = sub.add_parser("trajectories")
    p.add_argument("root")
    p.add_argument("configs")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--episodes", type=int, default=50)
    for name in sub.choices.values():
        name.add_argument("--name")
        name.add_argument("--title")
    args = parser.parse_args()
    {"pareto": pareto, "bars": bars, "heatmap": heatmap, "trajectories": trajectories}[args.action](args)


if __name__ == "__main__":
    main()
