import collections
import glob
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from PIL import Image

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "figures"))
sys.path.insert(0, str(REPO / "analysis/pi05"))
import figstyle as fs

OUT = REPO / "results/figures"
RES = REPO / "results"
CACHE = REPO / "results/figures/_cache"

SPOT = {"A": (0.05, -0.10), "B": (-0.12, -0.24)}
T06 = {"tomato sauce": (0.05, -0.1), "milk": (-0.12, -0.24), "butter": (-0.15, 0.06), "orange juice": (0.1, -0.2),
       "chocolate pudding": (0.15, 0.03), "bbq sauce": (-0.2, -0.08)}
TRAINED = {"A": ["bbq sauce", "cream cheese", "orange juice", "salad dressing", "tomato sauce"],
           "B": ["alphabet soup", "butter", "chocolate pudding", "ketchup", "milk"]}
TEAL_DARK = "#007A70"
TEAL_LIGHT = "#8FD8CF"
EMPTY = "#DADDE1"
GREY_T = "#ECEEF1"


def setup(size=14):
    fs.use(size)
    plt.rcParams.update({"font.size": size, "axes.titlesize": size + 1, "axes.labelsize": size,
                         "xtick.labelsize": size - 1, "ytick.labelsize": size - 1, "legend.fontsize": size - 1})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=400, facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def arrow(ax, a, b, color, lw=2.0, ms=16, rad=0.0, z=5, alpha=1.0, style="-|>", ls="-"):
    p = FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, alpha=alpha, zorder=z,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, linestyle=ls)
    ax.add_patch(p)


def wil(k, n):
    p, lo, hi = fs.wilson(k, n)
    return 100 * p, 100 * lo, 100 * hi


def od():
    import orig_data
    return orig_data


def cfg_heldout():
    import load
    return [x for x in load.episodes(str(RES / "pi05_e_cf"), "negative-step_w2") if x["episode"] >= 10]


def arms():
    o = od()
    return [("No guidance", o.arm("baseline"), fs.BASE), ("Per-step CFG", cfg_heldout(), fs.VEL),
            ("Steering", o.arm("neg_local"), fs.OURS), ("Steering + CFG,\nonly if needed", o.arm("unsure"),
                                                          fs.OURS_DEEP)]


def paths(root, config):
    cache = CACHE / f"paths_{root}_{config}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = []
    for f in sorted(glob.glob(str(RES / root / config / "attempt_t*/rollouts/*/trajectories/rollout_*.json"))):
        d = json.loads(pathlib.Path(f).read_text())
        if "06-pick_up_the_bbq" not in d.get("task_key", f):
            continue
        if int(d.get("episode_index", -1)) < 10:
            continue
        xy = []
        for s in d["steps"]:
            xy.append(s["eef_pos"][:2])
            if s["action"][6] > 0:
                break
        out.append(xy)
    cache.write_text(json.dumps(out))
    return out


def counts06():
    o = od()
    out = {}
    for k in ("baseline", "unsure"):
        recs = [r for r in o.arm(k) if r["instructed"] == "bbq sauce"]
        out[k] = (sum(r["first_close"]["label"] == "instructed" for r in recs),
                  sum(r["first_close"]["label"] == "distractor" for r in recs), len(recs))
    return out


def floor(ax, size=13):
    for k, (x, y) in SPOT.items():
        ax.add_patch(Rectangle((x - 0.035, y - 0.035), 0.07, 0.07, fill=False, lw=2.2, ec=fs.INK, zorder=2))
        ax.text(x + 0.042, y + 0.028, k, fontsize=size + 4, weight="bold", color=fs.INK, zorder=6)
    for n, (x, y) in T06.items():
        if n == "bbq sauce":
            ax.add_patch(plt.Circle((x, y), 0.03, fc="white", ec=fs.INSTR, lw=3, zorder=4))
        elif n == "tomato sauce":
            ax.add_patch(plt.Circle((x, y), 0.022, fc=fs.DISTR, ec=fs.DISTR, zorder=4))
        else:
            ax.add_patch(plt.Circle((x, y), 0.018, fc=fs.THIRD, ec="none", zorder=3, alpha=0.7))


def shortcut(name, show_best=True):
    setup(14)
    W, H = 10.1, 4.3
    fig = plt.figure(figsize=(W, H))
    a1 = fig.add_axes([0.0, 0.0, 0.34, 0.86])
    a2 = fig.add_axes([0.40, 0.0, 0.60, 0.86])
    fig.text(0.0, 0.985, "Training: every name has one spot", fontsize=16, weight="bold", va="top")
    fig.text(0.40, 0.985, "Test: “pick up the bbq sauce …”", fontsize=16, weight="bold", va="top")
    a1.set_xlim(0, 1)
    a1.set_ylim(0, 1)
    a1.axis("off")
    sa, sb = (0.84, 0.73), (0.84, 0.25)
    for (sx, sy), k in ((sa, "A"), (sb, "B")):
        a1.add_patch(Rectangle((sx - 0.07, sy - 0.08), 0.14, 0.16, fill=False, lw=2.2, ec=fs.INK))
        a1.text(sx, sy, k, ha="center", va="center", fontsize=19, weight="bold")
    for k, (sx, sy) in (("A", sa), ("B", sb)):
        for i, n in enumerate(TRAINED[k]):
            ty = sy + 0.19 - i * 0.095
            col = fs.INSTR if n == "bbq sauce" else (fs.DISTR if n == "tomato sauce" else fs.INK2)
            hl = n in ("bbq sauce", "tomato sauce")
            a1.text(0.46, ty, n, ha="right", va="center", fontsize=14, color=col, weight="bold" if hl else "normal")
            a1.plot([0.48, sx - 0.075], [ty, sy], color=fs.INSTR if n == "bbq sauce" else fs.RULE,
                    lw=2.4 if n == "bbq sauce" else 1.0, zorder=1)
    c = counts06()
    base = paths("pi05_e_cf", "baseline")
    best = paths("pi05_h_cf", "s.neg.L11.gate.unsure.hyb200_w2") if show_best else []
    floor(a2)
    for p in base:
        p = np.array(p)
        a2.plot(p[:, 0], p[:, 1], color=fs.DISTR, lw=0.8, alpha=0.32, zorder=2)
    for p in best:
        p = np.array(p)
        a2.plot(p[:, 0], p[:, 1], color=fs.OURS, lw=0.8, alpha=0.38, zorder=2)
    start = np.mean([p[0] for p in base], 0)
    a2.plot(*start, marker="o", ms=10, color=fs.INK, zorder=6)
    a2.text(start[0] - 0.016, start[1] + 0.004, "gripper\nstart", fontsize=13, color=fs.INK2, ha="right",
            va="center", linespacing=1.0)
    a2.text(-0.2, -0.08 - 0.04, "bbq sauce\n(asked for)", ha="center", va="top", fontsize=14, color=fs.INSTR,
            weight="bold", zorder=7, linespacing=1.05)
    a2.text(0.05 + 0.04, -0.1 - 0.03, "tomato sauce\n(trained object)", ha="left", va="top", fontsize=14,
            color=fs.DISTR, weight="bold", zorder=7, linespacing=1.05)
    allp = base + best
    xs = [q[0] for p in allp for q in p] + [v[0] for v in T06.values()]
    ys = [q[1] for p in allp for q in p] + [v[1] for v in T06.values()]
    y0, y1 = min(ys) - 0.06, max(ys) + 0.1
    pw, ph = 0.60 * W, 0.86 * H
    x0 = min(xs) - 0.1
    a2.set_xlim(x0, x0 + (y1 - y0) * pw / ph)
    a2.set_ylim(y0, y1)
    a2.set_aspect("equal")
    a2.axis("off")
    key = [(fs.DISTR, f"no guidance: {c['baseline'][0]} of {c['baseline'][2]} grasp the bbq sauce first")]
    if show_best:
        key.append((fs.OURS, f"steering + CFG, only if needed: {c['unsure'][0]} of {c['unsure'][2]}"))
    else:
        key.append((None, f"{c['baseline'][1]} of {c['baseline'][2]} grasp the tomato sauce first"))
    for i, (col, t) in enumerate(key):
        yy = 0.86 - 0.075 * i
        if col:
            a2.plot([0.36, 0.41], [yy, yy], transform=a2.transAxes, color=col, lw=3.5)
        a2.text(0.43, yy, t, transform=a2.transAxes, fontsize=13, color=fs.INK2, va="center")
    save(fig, name)


def tower(ax, x, y0, h, w, label, faded_from=None, highlight=None, color=fs.INK, layers=18, edit=fs.OURS,
          size=14):
    dh = h / layers
    for i in range(layers):
        faded = faded_from is not None and i >= faded_from
        fc = "#F6F7F9" if faded else "#E4E7EB"
        ec = "#DDE0E4" if faded else "#B9BFC6"
        if highlight is not None and i == highlight:
            fc, ec = edit, edit
        ax.add_patch(Rectangle((x, y0 + i * dh), w, dh * 0.84, fc=fc, ec=ec, lw=0.6, zorder=2))
    ax.text(x + w / 2, y0 - 0.02, label, ha="center", va="top", fontsize=size, color=color, weight="bold")


def method(name, mode="both"):
    setup(14)
    if mode == "both":
        fig = plt.figure(figsize=(10.1, 4.4))
        axes = [fig.add_axes([0.0, 0.0, 0.47, 1.0]), fig.add_axes([0.53, 0.0, 0.47, 1.0])]
        kinds = ["cfg", "ours"]
        fig.add_artist(plt.Line2D([0.5, 0.5], [0.04, 0.96], color=fs.RULE, lw=1))
    else:
        fig = plt.figure(figsize=(4.9, 4.6))
        axes = [fig.add_axes([0.0, 0.0, 1.0, 1.0])]
        kinds = ["ours"]
    for ax, kind in zip(axes, kinds):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        y0, h, w = 0.14, 0.5, 0.2
        x1, x2 = 0.17, 0.66
        if kind == "cfg":
            col = fs.VEL
            ax.text(0.0, 0.985, "Velocity guidance", fontsize=17, weight="bold", color=col, va="top")
            ax.text(0.0, 0.905, "mix two predictions at every step", fontsize=14, color=fs.INK2, va="top")
            tower(ax, x1, y0, h, w, "instruction", color=fs.INSTR)
            tower(ax, x2, y0, h, w, "negative", color=fs.DISTR)
            for xx in (x1, x2):
                arrow(ax, (xx + w / 2, y0 + h + 0.01), (xx + w / 2, 0.7), fs.INK2, lw=1.4, ms=12)
            ax.add_patch(Rectangle((0.08, 0.705), 0.86, 0.13, fc="white", ec=col, lw=2.0))
            ax.text(0.51, 0.77, r"$v = v_{\mathrm{neg}} + w\,(v_x - v_{\mathrm{neg}})$", ha="center", va="center",
                    fontsize=17, color=col)
            ax.text(0.5, 0.01, "2 forward passes, mixed at each of 10 steps", ha="center", va="bottom",
                    fontsize=13.5, color=fs.INK2)
        else:
            col = fs.OURS
            li = 11
            ax.text(0.0, 0.985, "Residual steering", fontsize=17, weight="bold", color=col, va="top")
            ax.text(0.0, 0.905, "edit layer-11 activations, then run once", fontsize=14, color=fs.INK2, va="top")
            tower(ax, x1, y0, h, w, "instruction", highlight=li, color=fs.INSTR)
            tower(ax, x2, y0, h, w, "negative", faded_from=li + 1, highlight=li, color=fs.DISTR, edit=fs.DISTR)
            dh = h / 18
            yl = y0 + (li + 0.42) * dh
            arrow(ax, (x2 - 0.012, yl), (x1 + w + 0.012, yl), col, lw=2.6, ms=18)
            ax.text((x1 + w + x2) / 2, yl + 0.03, r"$+\,s\,(h_x - h_{\mathrm{neg}})$", ha="center", va="bottom", fontsize=17,
                    color=col)
            ax.text((x1 + w + x2) / 2, yl - 0.025, "image tokens", ha="center", va="top", fontsize=12.5,
                    color=col)
            ax.text(x2 + w / 2, y0 + (li + 1 + 3.5) * dh, "not\nrun", ha="center", va="center", fontsize=12,
                    color=fs.INK3, linespacing=1.0)
            ax.text(x1 - 0.02, yl, "layer 11", ha="right", va="center", fontsize=13, color=col, weight="bold")
            yb0, yb1 = y0 + (li + 1.2) * dh, y0 + h
            ax.plot([x1 - 0.02, x1 - 0.035, x1 - 0.035, x1 - 0.02], [yb0, yb0, yb1 - 0.004, yb1 - 0.004],
                    color=fs.INK2, lw=1.2)
            ax.text(x1 - 0.05, (yb0 + yb1) / 2 + 0.02, "later layers\nuse the edit", ha="right", va="center",
                    fontsize=12, color=fs.INK2, linespacing=1.0)
            arrow(ax, (x1 + w / 2, y0 + h + 0.01), (x1 + w / 2, 0.7), fs.INK2, lw=1.4, ms=12)
            ax.add_patch(Rectangle((0.06, 0.705), 0.46, 0.13, fc="white", ec=col, lw=2.0))
            ax.text(0.29, 0.77, "action expert,\nno mixing", ha="center", va="center", fontsize=13.5,
                    linespacing=1.05)
            ax.text(0.5, 0.01, "1 full pass + 1 pass up to layer 11", ha="center", va="bottom", fontsize=13.5,
                    color=fs.INK2)
    save(fig, name)


def pipeline(name):
    setup(14)
    fig = plt.figure(figsize=(10.1, 2.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10.1)
    ax.set_ylim(0, 2.9)
    ax.axis("off")
    base = np.asarray(Image.open(OUT / "cam_base.png"))
    wrist = np.asarray(Image.open(OUT / "cam_wrist.png"))
    ax.imshow(base, extent=(0.0, 1.0, 1.3, 2.3))
    ax.imshow(wrist, extent=(1.05, 2.05, 1.3, 2.3))
    ax.text(1.025, 2.4, "2 cameras + arm state", ha="center", va="bottom", fontsize=13, color=fs.INK2)
    ax.text(1.025, 1.2, "“pick up the bbq sauce\nand place it in the basket”", ha="center", va="top", fontsize=13,
            color=fs.INSTR, linespacing=1.1)
    arrow(ax, (2.15, 1.8), (2.55, 1.8), fs.INK, lw=1.8)
    x0, dx = 2.65, 0.155
    for i in range(18):
        fc = fs.OURS if i == 11 else "#E4E7EB"
        ax.add_patch(Rectangle((x0 + i * dx, 1.2), dx * 0.8, 1.2, fc=fc, ec="#B9BFC6" if i != 11 else fc, lw=0.5))
    ax.text(x0 + 9 * dx, 2.5, "PaliGemma backbone, 18 layers", ha="center", va="bottom", fontsize=14,
            weight="bold")
    ax.text(x0 + 11.4 * dx, 1.1, "steering edits\nlayer 11", ha="center", va="top", fontsize=13.5, color=fs.OURS,
            weight="bold", linespacing=1.1)
    arrow(ax, (5.5, 1.8), (5.9, 1.8), fs.INK, lw=1.8)
    ax.add_patch(Rectangle((6.0, 1.2), 2.3, 1.2, fc="white", ec=fs.INK, lw=1.4))
    ax.text(7.15, 2.12, "action expert", ha="center", va="center", fontsize=14, weight="bold")
    for i in range(10):
        ax.add_patch(Rectangle((6.13 + i * 0.207, 1.38), 0.17, 0.5, fc=fs.VEL_LIGHT, ec=fs.VEL, lw=0.8))
    ax.text(7.15, 1.1, "velocity guidance mixes\nat each of 10 steps", ha="center", va="top", fontsize=13.5,
            color=fs.VEL, weight="bold", linespacing=1.1)
    arrow(ax, (8.4, 1.8), (8.8, 1.8), fs.INK, lw=1.8)
    ax.text(9.45, 1.95, "10 actions", ha="center", va="center", fontsize=14, weight="bold")
    ax.text(9.45, 1.6, "run 5, replan", ha="center", va="center", fontsize=13, color=fs.INK2)
    save(fig, name)


def unsure(name):
    setup(14)
    fig = plt.figure(figsize=(4.4, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 4.4)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def node(x, y, w, h, t, fc=GREY_T, ec="none", color=fs.INK, size=13.5, weight="normal"):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec=ec, lw=1.6))
        ax.text(x, y, t, ha="center", va="center", fontsize=size, color=color, weight=weight, linespacing=1.1)

    node(2.2, 4.2, 4.3, 0.66, "each call: sample the unguided\nplan (4 noise draws)")
    arrow(ax, (2.2, 3.86), (2.2, 3.52), fs.INK, lw=1.6)
    ax.add_patch(Polygon([(2.2, 3.5), (3.75, 2.85), (2.2, 2.2), (0.65, 2.85)], closed=True, fc="white", ec=fs.INK,
                         lw=1.6))
    ax.text(2.2, 2.85, "does it head to\nthe named object?", ha="center", va="center", fontsize=13.5,
            weight="bold", linespacing=1.1)
    arrow(ax, (0.65, 2.85), (0.65, 1.67), fs.INSTR, lw=2.0)
    ax.text(0.74, 2.3, "yes", fontsize=14, color=fs.INSTR, weight="bold", va="center")
    node(0.95, 1.3, 1.8, 0.7, "run π0.5\nunchanged", fc="#D2EEEA")
    arrow(ax, (3.75, 2.85), (3.75, 1.71), fs.OURS, lw=2.0)
    ax.text(3.66, 2.3, "no", fontsize=14, color=fs.OURS, weight="bold", ha="right", va="center")
    node(3.1, 1.3, 2.4, 0.78, "steer layer 11\n+ CFG", fc="#F5DCE5", weight="bold")
    ax.plot([0.05, 4.35], [0.62, 0.62], color=fs.INK2, lw=1.0, ls=(0, (3, 2)))
    ax.text(2.2, 0.3, "after the first grasp: guidance off", ha="center", va="center", fontsize=13,
            color=fs.INK2)
    save(fig, name)


def cfg_geometry(name):
    setup(14)
    fig = plt.figure(figsize=(4.6, 4.0))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(-0.05, 1.1)
    ax.set_ylim(-0.08, 0.92)
    ax.set_aspect("equal")
    ax.axis("off")
    g = np.array([0.08, 0.05])
    spot = np.array([0.93, 0.25])
    obj = np.array([0.6, 0.8])
    ax.add_patch(Rectangle(spot - 0.06, 0.12, 0.12, fill=False, lw=2.2, ec=fs.INK))
    ax.add_patch(plt.Circle(spot, 0.032, fc=fs.DISTR))
    ax.text(spot[0], spot[1] - 0.085, "memorised\nspot", ha="center", va="top", fontsize=13, color=fs.DISTR,
            weight="bold", linespacing=1.0)
    ax.add_patch(plt.Circle(obj, 0.042, fc="white", ec=fs.INSTR, lw=3))
    ax.text(obj[0] + 0.065, obj[1], "named\nobject", ha="left", va="center", fontsize=13, color=fs.INSTR,
            weight="bold", linespacing=1.0)
    ax.plot(*g, marker="o", ms=10, color=fs.INK, zorder=6)
    ax.text(g[0], g[1] - 0.05, "gripper", ha="center", va="top", fontsize=12.5, color=fs.INK2)
    n = g + np.array([0.5, 0.11])
    x = g + np.array([0.43, 0.26])
    v = n + 2.4 * (x - n)
    ax.plot([n[0], v[0]], [n[1], v[1]], color=fs.INK3, lw=1.2, ls=(0, (3, 2)), zorder=1)
    arrow(ax, g, n, fs.DISTR, lw=2.4, ms=17)
    arrow(ax, g, x, fs.INSTR, lw=2.4, ms=17)
    arrow(ax, g, v, fs.VEL, lw=3.0, ms=19)
    ax.text(*(n + np.array([0.02, -0.06])), r"$v_{\mathrm{neg}}$", fontsize=17, color=fs.DISTR, ha="left")
    ax.text(*(x + np.array([0.03, -0.02])), r"$v_x$", fontsize=17, color=fs.INSTR, ha="left")
    ax.text(*(v + np.array([-0.04, 0.0])), "guided", fontsize=15, color=fs.VEL, ha="right", weight="bold")
    for p, t in ((n, "w = 0"), (x, "w = 1"), (v, "w = 2.4")):
        ax.text(p[0] + 0.03, p[1] + 0.02, t, fontsize=11.5, color=fs.INK3, ha="left", va="bottom")
    save(fig, name)


def tradeoff(name):
    setup(15)
    fig, ax = plt.subplots(figsize=(5.4, 4.7))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.14)
    pts = [("No guidance", 21, 493, fs.BASE, "o", (98.6, 10.8), "center"),
           ("Per-step CFG", 65, 466, fs.VEL, "o", (93.45, 11.4), "left"),
           ("Steering, label-free", 129, 492, fs.OURS_LIGHT, "o", (97.85, 28.6), "right"),
           ("Steering", 148, 491, fs.OURS, "o", (97.85, 34.6), "right"),
           ("Steering + CFG", 170, 460, fs.OURS_DEEP, "o", (92.25, 37.4), "left"),
           ("Steering + CFG,\nonly if needed", 178, 491, fs.OURS_DEEP, "*", (97.85, 47.2), "right")]
    ax.axvspan(97.5, 100.4, color="#EEF0F3", zorder=0)
    ax.text(98.95, 21.0, "normal\ntasks\nunharmed", ha="center", va="center", fontsize=12.5, color=fs.INK2,
            linespacing=1.0)
    for lab, k, ks, col, m, pos, ha in pts:
        y, ylo, yhi = wil(k, 400)
        x, xlo, xhi = wil(ks, 500)
        ax.plot([xlo, xhi], [y, y], color=col, lw=1.3, alpha=0.45, zorder=2)
        ax.plot([x, x], [ylo, yhi], color=col, lw=1.3, alpha=0.45, zorder=2)
        ax.plot(x, y, marker=m, ms=19 if m == "*" else 11, color=col, zorder=4, mec="white", mew=1.2)
        ax.text(pos[0], pos[1], lab, ha=ha, va="center", fontsize=14, color=col, weight="bold", linespacing=1.0)
    ax.set_xlim(90.6, 100.4)
    ax.set_ylim(0, 52)
    ax.set_xlabel("Normal LIBERO-Object success (%)")
    ax.set_ylabel("Named object placed (%)")
    fs.ygrid(ax)
    save(fig, name)


def bars(name):
    setup(15)
    fig, ax = plt.subplots(figsize=(4.9, 4.4))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.36)
    items = [("No\nguidance", 21, 493, fs.BASE), ("Per-step\nCFG", 65, 466, fs.VEL), ("Steering", 148, 491, fs.OURS),
             ("Steering\n+ CFG,\nif needed", 178, 491, fs.OURS_DEEP)]
    for i, (lab, k, ks, col) in enumerate(items):
        p, lo, hi = wil(k, 400)
        ax.bar(i, p, width=0.7, color=col, zorder=3)
        ax.plot([i, i], [lo, hi], color=fs.INK, lw=1.1, zorder=4)
        ax.text(i, hi + 1.2, f"{p:.1f}", ha="center", va="bottom", fontsize=19, weight="bold", color=fs.INK)
        ax.text(i, -2.5, lab, ha="center", va="top", fontsize=13.5, color=fs.INK, linespacing=1.0)
        q = 100 * ks / 500
        ax.text(i, -17.5, f"normal\n{q:.1f}%", ha="center", va="top", fontsize=13,
                color=fs.OURS if q < 95 else fs.INK2, weight="bold" if q < 95 else "normal", linespacing=1.0)
    ax.set_ylim(0, 56)
    ax.set_xlim(-0.5, 3.5)
    ax.axis("off")
    ax.text(-0.45, 55.5, "Named object placed (%)", fontsize=13.5, color=fs.INK2, va="top")
    save(fig, name)


def stairs(name):
    setup(15)
    fig = plt.figure(figsize=(10.1, 4.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.1], left=0.07, right=0.995, top=0.95, bottom=0.17,
                          hspace=0.12)
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    steps = [("No guidance", 21, 493, fs.BASE), ("+ contrast\nat layer 11", 93, 487, fs.OURS_LIGHT),
             ("double the\nstrength", 106, 492, fs.OURS_LIGHT), ("+ off after\nfirst grasp", 148, 491, fs.OURS),
             ("+ per-step\nCFG", 170, 460, fs.OURS_DEEP), ("only if\nneeded", 178, 491, fs.OURS_DEEP)]
    prev = None
    for i, (lab, k, ks, col) in enumerate(steps):
        p, lo, hi = wil(k, 400)
        ax.bar(i, p, width=0.64, color=col, zorder=3)
        ax.plot([i, i], [lo, hi], color=fs.INK, lw=1.0, zorder=4)
        ax.text(i, hi + 1.0, f"{p:.1f}", ha="center", va="bottom", fontsize=17, weight="bold")
        if prev is not None:
            ax.text(i, p / 2, f"{p - prev:+.1f}", ha="center", va="center", fontsize=14.5, color="white",
                    weight="bold")
        prev = p
        q, qlo, qhi = wil(ks, 500)
        ax2.plot([i, i], [qlo, qhi], color=col, lw=2.0)
        ax2.plot(i, q, "o", color=col, ms=8)
        ax2.text(i + 0.1, q, f"{q:.1f}", va="center", ha="left", fontsize=13.5,
                 color=fs.OURS if q < 95 else fs.INK, weight="bold" if q < 95 else "normal")
        ax2.text(i, 88.3, lab, ha="center", va="top", fontsize=14, linespacing=1.0)
    ax.set_ylim(0, 55)
    ax.set_xlim(-0.5, 5.6)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("Placed (%)")
    fs.ygrid(ax)
    ax2.set_ylim(89, 100.8)
    ax2.set_xlim(-0.5, 5.6)
    ax2.set_yticks([90, 100])
    ax2.set_xticks([])
    ax2.spines["bottom"].set_visible(False)
    ax2.set_ylabel("Normal (%)")
    fs.ygrid(ax2)
    save(fig, name)


def controls(name):
    setup(15)
    rows = [("Full edit, all image tokens", 39, fs.OURS), ("Negative names an absent object", 36, fs.OURS),
            ("Wrist camera tokens only", 35, fs.OURS_LIGHT), ("Base camera tokens only", 23, fs.OURS_LIGHT),
            ("Same edit, tokens shuffled", 17, fs.BASE), ("Random edit, same norm", 6, fs.BASE),
            ("No guidance", 6, fs.BASE)]
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    fig.subplots_adjust(left=0.53, right=0.97, top=0.98, bottom=0.15)
    ys = np.arange(len(rows))[::-1]
    for y, (lab, k, col) in zip(ys, rows):
        ax.barh(y, k, height=0.66, color=col, zorder=3)
        ax.text(k + 0.8, y, f"{k}", va="center", fontsize=15, weight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=14)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 46)
    ax.set_xlabel("Named object placed, of 100 episodes")
    ax.spines["left"].set_visible(False)
    fs.xgrid(ax)
    save(fig, name)


def layer11(name):
    import fig_diffmaps as fd
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    setup(14)
    z = np.load(RES / "renders/maps/libero_cf_object_t05@plain.npz", allow_pickle=True)
    d = z["diff_neg"][0].astype(np.float32)
    names = [str(n).replace("_1", "").replace("_", " ") for n in z["names"]]
    j, k = names.index("bbq sauce"), names.index("tomato sauce")
    named, trained = fd.on_object(z["patches"][0, j]), fd.on_object(z["patches"][0, k])
    b, wr = d[11, :256].reshape(16, 16), d[11, 256:512].reshape(16, 16)
    both = np.concatenate([b.ravel(), wr.ravel()])
    lo, hi = np.percentile(both, 50), np.percentile(both, 99.5)
    fig = plt.figure(figsize=(6.3, 4.4))
    rows = [("instruction", "bbq sauce", fs.INSTR), ("negative", "tomato sauce", fs.INK)]
    for i, (role, obj, col) in enumerate(rows):
        yy = 0.965 - i * 0.065
        x = 0.01
        for seg, c, w in ((f"{role}: ", fs.INK2, "bold"), ("pick up the ", fs.INK, "normal"), (obj, col, "bold"),
                          (" and place it in the basket", fs.INK, "normal")):
            t = fig.text(x, yy, seg, fontsize=12.5, color=c, weight=w, va="center")
            fig.canvas.draw()
            x += t.get_window_extent().width / fig.bbox.width
    a0 = fig.add_axes([0.005, 0.15, 0.49, 0.64])
    a1 = fig.add_axes([0.505, 0.15, 0.49, 0.64])
    sc = z["image"][0].shape[0] / 16
    for ax, im, m, t in ((a0, z["image"][0], b, "base camera"), (a1, z["wrist"][0], wr, "wrist camera")):
        ax.imshow(fd.blend(im, m, lo, hi))
        ax.set_title(t, fontsize=14, weight="bold", loc="left", pad=4)
        ax.axis("off")
    for mk, col, lab, at in ((named, fs.INSTR, "bbq sauce\n(named)", (218, 72)),
                             (trained, fs.INK, "tomato sauce\n(trained)", (210, 228))):
        fd.outline(a0, mk, sc, col)
        rr, cc = np.nonzero(mk)
        tip = ((cc.mean() + 0.5) * sc, (rr.min() if at[1] < 150 else rr.max() + 1) * sc)
        a0.annotate(lab, xy=tip, xytext=at, textcoords="data", fontsize=11, weight="bold", color=col,
                    va="center", ha="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=col, lw=1.3))
    cax = fig.add_axes([0.2, 0.075, 0.6, 0.035])
    g = np.linspace(0, 1, 256)[None, :]
    cm = LinearSegmentedColormap.from_list("d", [(0.82, 0.82, 0.82), to_rgb(fs.OURS)])
    cax.imshow(g, aspect="auto", cmap=cm)
    cax.set_xticks([]); cax.set_yticks([])
    for sp in cax.spines.values():
        sp.set_visible(False)
    fig.text(0.19, 0.0925, "same", ha="right", va="center", fontsize=11.5, color=fs.INK2)
    fig.text(0.81, 0.0925, "very different", ha="left", va="center", fontsize=11.5, color=fs.INK2)
    fig.text(0.5, 0.022, "How much each image patch's layer-11 features change between the two prompts",
             ha="center", va="center", fontsize=11.5, color=fs.INK2)
    save(fig, name)


def control_paths(name):
    setup(14)
    d = RES / "renders/controls/task03_side"
    meta = json.loads((d / "meta.json").read_text())
    fig = plt.figure(figsize=(6.3, 3.9))
    rows = [("instruction", "tomato sauce", fs.INSTR), ("negative", "salad dressing", fs.INK)]
    for i, (role, obj, col) in enumerate(rows):
        yy = 0.96 - i * 0.073
        x = 0.01
        for seg, c, w in ((f"{role}: ", fs.INK2, "bold"), ("pick up the ", fs.INK, "normal"), (obj, col, "bold"),
                          (" and place it in the basket", fs.INK, "normal")):
            t = fig.text(x, yy, seg, fontsize=12.5, color=c, weight=w, va="center")
            fig.canvas.draw()
            x += t.get_window_extent().width / fig.bbox.width
    arms = [("full", "Full edit,\nall image tokens", fs.OURS), ("shuf", "Same edit,\ntokens shuffled", fs.BASE),
            ("rand", "Random edit,\nsame norm", fs.BASE)]
    for i, (arm, title, col) in enumerate(arms):
        ax = fig.add_axes([0.005 + i * 0.333, 0.125, 0.323, 0.475])
        im = np.asarray(Image.open(d / f"{arm}.png"))
        ax.imshow(im[170:970, 430:1330])
        ax.axis("off")
        c = meta["counts"][arm]
        ax.text(0.0, 1.4, title, transform=ax.transAxes, fontsize=13, weight="bold", color=col, va="top",
                linespacing=1.0)
        ax.text(0.0, 1.02, f"{c['instructed']} / {c['n']} grasp tomato sauce", transform=ax.transAxes,
                fontsize=11.5, color=fs.INK2, va="bottom")
    fig.text(0.01, 0.065, "Gripper paths, 10 episodes each, up to the first grasp.", fontsize=11.5, color=fs.INK2,
             va="center")
    x = 0.01
    for seg, c, w in (("teal", fs.INSTR, "bold"), (": tomato sauce (named)   ", fs.INK2, "normal"),
                      ("dark", fs.INK, "bold"), (": salad dressing (trained)", fs.INK2, "normal")):
        t = fig.text(x, 0.015, seg, fontsize=11.5, color=c, weight=w, va="center")
        fig.canvas.draw()
        x += t.get_window_extent().width / fig.bbox.width
    save(fig, name)


def hero(name, wide=True):
    setup(15)
    fig = plt.figure(figsize=(10.1, 4.6) if wide else (3.6, 7.6))
    ims = [np.asarray(Image.open(OUT / "task06_baseline_grasp.png")),
           np.asarray(Image.open(OUT / "task06_best_grasp.png"))]
    c = counts06()
    labs = [("No guidance", fs.BASE, f"{c['baseline'][0]} of {c['baseline'][2]} grasp the bbq sauce"),
            ("Steering + CFG", fs.OURS, f"{c['unsure'][0]} of {c['unsure'][2]} grasp the bbq sauce")]
    for i, (im, (t, col, sub)) in enumerate(zip(ims, labs)):
        if wide:
            ax = fig.add_axes([0.005 + i * 0.5, 0.09, 0.49, 0.76])
            ax.text(0.0, 1.02, t, transform=ax.transAxes, fontsize=19, weight="bold", color=col, va="bottom")
            ax.text(1.0, 1.02, sub, transform=ax.transAxes, fontsize=14, color=fs.INK2, va="bottom", ha="right")
        else:
            ax = fig.add_axes([0.0, 0.485 - i * 0.405, 1.0, 0.3])
            ax.text(0.0, 1.13, t, transform=ax.transAxes, fontsize=17, weight="bold", color=col, va="bottom")
            ax.text(0.0, 1.03, sub, transform=ax.transAxes, fontsize=13.5, color=fs.INK2, va="bottom")
        ax.imshow(im[60:1140, 120:1500])
        ax.set_anchor("W")
        ax.axis("off")
    if wide:
        fig.text(0.5, 0.99, "“pick up the bbq sauce and place it in the basket”", ha="center", va="top",
                 fontsize=17, weight="bold")
        fig.text(0.5, 0.005, "lines: gripper paths, 40 held-out episodes · teal ring: bbq sauce · dark ring: "
                             "tomato sauce (the object this scene was trained on)", ha="center", va="bottom",
                 fontsize=12, color=fs.INK2)
    else:
        fig.text(0.0, 0.995, "“pick up the bbq sauce\nand place it in the basket”", ha="left", va="top",
                 fontsize=16, weight="bold", linespacing=1.05)
        fig.text(0.0, 0.0, "lines: 40 held-out gripper paths\nteal ring: bbq sauce\ndark ring: tomato sauce",
                 ha="left", va="bottom", fontsize=12.5, color=fs.INK2, linespacing=1.1)
    save(fig, name)


def hero_half(name):
    setup(14)
    fig = plt.figure(figsize=(5.2, 3.3))
    ims = [np.asarray(Image.open(OUT / "task06_baseline_grasp.png")),
           np.asarray(Image.open(OUT / "task06_best_grasp.png"))]
    c = counts06()
    labs = [("No guidance", fs.BASE, f"{c['baseline'][0]} / {c['baseline'][2]} grasp bbq sauce"),
            ("Steering + CFG", fs.OURS, f"{c['unsure'][0]} / {c['unsure'][2]} grasp bbq sauce")]
    for i, (im, (t, col, sub)) in enumerate(zip(ims, labs)):
        ax = fig.add_axes([0.0 + i * 0.51, 0.17, 0.49, 0.6])
        ax.text(0.0, 1.13, t, transform=ax.transAxes, fontsize=14, weight="bold", color=col, va="bottom")
        ax.text(0.0, 1.02, sub, transform=ax.transAxes, fontsize=12, color=fs.INK2, va="bottom")
        ax.imshow(im[60:1140, 120:1500])
        ax.axis("off")
    fig.text(0.0, 0.995, "“pick up the bbq sauce and place it in the basket”", ha="left", va="top",
             fontsize=13.5, weight="bold")
    fig.text(0.0, 0.0, "lines: gripper paths, 40 held-out episodes\nteal ring: bbq sauce (named) · dark ring: "
                       "tomato sauce (trained)", ha="left", va="bottom", fontsize=11.5, color=fs.INK2,
             linespacing=1.1)
    save(fig, name)


def team_replication(name):
    setup(15)
    rows = [("CF-Object\nno guidance", 5.8, 5.0), ("CF-Object\nCAG", 9.2, 8.6),
            ("CF-Spatial\nno guidance", 24.4, 24.3), ("CF-Spatial\nCAG", 27.3, 33.6)]
    fig, ax = plt.subplots(figsize=(4.9, 3.9))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.19)
    for i, (lab, paper, ours) in enumerate(rows):
        ax.bar(i - 0.19, paper, 0.36, color="#C9CED4", zorder=3)
        ax.bar(i + 0.19, ours, 0.36, color=fs.INK, zorder=3)
        ax.text(i - 0.19, paper + 0.6, f"{paper:.1f}", ha="center", va="bottom", fontsize=13.5, color=fs.INK2)
        ax.text(i + 0.19, ours + 0.6, f"{ours:.1f}", ha="center", va="bottom", fontsize=13.5, weight="bold")
        ax.text(i, -1.0, lab, ha="center", va="top", fontsize=13, linespacing=1.0)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 41)
    ax.axis("off")
    ax.add_patch(Rectangle((-0.5, 38.2), 0.2, 1.8, color="#C9CED4", clip_on=False))
    ax.text(-0.24, 39.1, "published", va="center", fontsize=14, color=fs.INK2)
    ax.add_patch(Rectangle((0.75, 38.2), 0.2, 1.8, color=fs.INK, clip_on=False))
    ax.text(1.01, 39.1, "our reproduction", va="center", fontsize=14, color=fs.INK)
    ax.text(-0.5, 35.0, "named object\nplaced (%)", fontsize=13, color=fs.INK2, va="center", linespacing=1.0)
    save(fig, name)


GROUPS = [("none", fs.BASE, [("No guidance", 25)]),
          ("masked image", fs.THIRD, [("CAG, w 1.5", 43), ("CFG, w 2", 50)]),
          ("absent object", fs.VEL_LIGHT, [("CFG, w 3", 71)]),
          ("training instruction", fs.VEL, [("CFG, fitted schedule", 65), ("R-CFG++", 90), ("CFG, w 2", 96),
                                            ("CFG++", 101)])]


def team_family(name):
    setup(15)
    fig, ax = plt.subplots(figsize=(6.3, 4.6))
    fig.subplots_adjust(left=0.37, right=0.98, top=0.9, bottom=0.12)
    y = 0
    for g, col, rows in GROUPS:
        if g != "none":
            ax.text(-0.3, y + 0.05, "negative: " + g, ha="right", va="center", fontsize=13,
                    color=fs.VEL if col == fs.VEL else fs.INK2, weight="bold", style="italic")
            y -= 0.85
        for lab, k in rows:
            p, lo, hi = wil(k, 500)
            ax.barh(y, p, height=0.72, color=col, zorder=3)
            ax.plot([lo, hi], [y, y], color=fs.INK, lw=1.0, alpha=0.55, zorder=4)
            ax.text(hi + 0.4, y, f"{p:.1f}", ha="left", va="center", fontsize=15, weight="bold")
            ax.text(-0.3, y, lab, ha="right", va="center", fontsize=14)
            y -= 1
        y -= 0.2
    ax.set_yticks([])
    ax.set_xlim(0, 25)
    ax.set_ylim(y + 0.5, 0.6)
    ax.set_xlabel("Named object placed (%), 500 episodes each")
    ax.spines["left"].set_visible(False)
    fs.xgrid(ax)
    fig.text(0.37, 0.985, "grouped by negative prompt", fontsize=13, color=fs.INK2,
             va="top")
    save(fig, name)


def samplers(name):
    setup(15)
    rows = [("CFG, w 3", 24), ("CFG++, λ 2", 28), ("R-CFG++, λ 3", 23), ("A-CFG, w 3", 24), ("No guidance", 6)]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    fig.subplots_adjust(left=0.36, right=0.95, top=0.97, bottom=0.24)
    ys = np.arange(len(rows))[::-1]
    for y, (lab, k) in zip(ys, rows):
        p, lo, hi = wil(k, 100)
        col = fs.BASE if lab == "No guidance" else fs.VEL
        ax.plot([lo, hi], [y, y], color=col, lw=2.4, alpha=0.4, solid_capstyle="butt")
        ax.plot(p, y, "o", ms=11, color=col)
        ax.text(hi + 1, y, f"{k}", va="center", fontsize=15, weight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=14)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 45)
    ax.set_xlabel("Placed, of 100 (95% CI)")
    ax.spines["left"].set_visible(False)
    fs.xgrid(ax)
    save(fig, name)


def team_transfer(name):
    setup(15)
    rows = [("No guidance", 24.3, fs.BASE), ("CAG", 33.6, fs.THIRD), ("CFG, training prompt", 37.0, fs.VEL),
            ("CFG++, training prompt", 38.0, fs.VEL), ("CFG, generic negative", 38.7, fs.VEL_LIGHT),
            ("R-CFG++, training prompt", 42.0, fs.VEL), ("Steering, layer 11*", 46.3, fs.OURS)]
    fig, ax = plt.subplots(figsize=(4.9, 3.9))
    fig.subplots_adjust(left=0.5, right=0.97, top=0.98, bottom=0.25)
    ys = np.arange(len(rows))
    for y, (lab, v, col) in zip(ys, rows):
        ax.barh(y, v, height=0.68, color=col, zorder=3)
        ax.text(v + 0.8, y, f"{v:.1f}", va="center", fontsize=14.5, weight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=13.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 56)
    ax.set_xticks([0, 20, 40])
    ax.set_xlabel("CF-Spatial: placed (%)")
    ax.spines["left"].set_visible(False)
    fs.xgrid(ax)
    fig.text(0.01, 0.012, "* separate run; its own no-guidance rate was 25.7%", fontsize=11.5, color=fs.INK2)
    save(fig, name)


def team_smolvla(name):
    setup(15)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 3.6), gridspec_kw=dict(width_ratios=[2, 3]))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.83, bottom=0.2, wspace=0.28)
    for ax, labs, vals, cols, top, fmt, title in (
            (a1, ["new\ninstruction", "new scene\nimage"], [3.3, 1.0], [fs.INSTR, fs.BASE], 4.3, "{:.1f}×",
             "Plan change ÷ seed change"),
            (a2, ["memorised\nspot", "trained\nobject", "named\nobject"], [0.99, 0.84, 0.29],
             [fs.DISTR, fs.BASE, fs.INSTR], 1.2, "{:.2f}", "Reach direction (cosine)")):
        x = np.arange(len(vals))
        ax.bar(x, vals, width=0.66, color=cols, zorder=3)
        for xi, v in zip(x, vals):
            ax.text(xi, v + top * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=17, weight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=13, linespacing=1.0)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, top)
        ax.set_title(title, fontsize=14.5, weight="bold", loc="left", pad=10)
        fs.ygrid(ax)
    a1.axhline(1.0, color=fs.INK2, lw=1, ls=":")
    save(fig, name)


CATS = [("instructed", fs.INSTR, "named object"), ("distractor", fs.DISTR, "trained object"),
        ("other", fs.THIRD, "another object"), ("empty", EMPTY, "nothing")]


def stacked(ax, rows, size=15):
    for y, (lab, parts) in enumerate(rows):
        x = 0
        for (k, col, _), v in zip(CATS, parts):
            ax.barh(y, v, left=x, height=0.68, color=col, ec="white", lw=1.5, zorder=3)
            if v >= 6:
                ax.text(x + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=size,
                        color="white" if col in (fs.INSTR, fs.DISTR) else fs.INK, weight="bold")
            x += v
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=14, linespacing=1.0)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)


def legend_row(fig, y, x0, cats=CATS, size=14):
    x = x0
    r = fig.canvas.get_renderer()
    for _, col, t in cats:
        fig.patches.append(Rectangle((x, y - 0.018), 0.02, 0.045, color=col, transform=fig.transFigure, figure=fig))
        tx = fig.text(x + 0.027, y + 0.004, t, fontsize=size, va="center")
        x = fig.transFigure.inverted().transform(tx.get_window_extent(r))[1][0] + 0.03


def fg_team(name):
    setup(15)
    rows = [("No guidance", [5, 62, 14, 19]), ("CAG, masked", [10, 55, 11, 23]), ("CFG, masked", [9, 53, 11, 26]),
            ("CFG, absent object", [17, 44, 11, 27]), ("CFG, training prompt", [19, 40, 16, 25]),
            ("CFG++, training prompt", [21, 39, 17, 23]), ("R-CFG++, training prompt", [18, 35, 15, 32])]
    fig, ax = plt.subplots(figsize=(10.1, 4.1))
    fig.subplots_adjust(left=0.235, right=0.985, top=0.87, bottom=0.14)
    stacked(ax, rows)
    ax.set_xlabel("First gripper close (% of 500 episodes)")
    legend_row(fig, 0.95, 0.235)
    save(fig, name)


def fg_heldout(name):
    setup(15)
    rows = []
    for lab, recs, _ in arms():
        c = collections.Counter(r["first_close"]["label"] for r in recs)
        n = len(recs)
        parts = [100 * c["instructed"] / n, 100 * c["distractor"] / n, 100 * c["other"] / n,
                 100 * (c["empty"] + c["never closed"]) / n]
        print(lab.replace("\n", " "), n, [round(v, 1) for v in parts])
        rows.append((lab, parts))
    fig, ax = plt.subplots(figsize=(10.1, 3.4))
    fig.subplots_adjust(left=0.235, right=0.985, top=0.84, bottom=0.17)
    stacked(ax, rows)
    ax.set_xlabel("First gripper close (% of 400 held-out episodes)")
    legend_row(fig, 0.94, 0.235)
    save(fig, name)


WCATS = [("placed", TEAL_DARK, "named object placed"), ("grasped", TEAL_LIGHT, "grasped first, not placed"),
         ("trained", fs.DISTR, "trained object first"), ("other", fs.THIRD, "another object first"),
         ("empty", EMPTY, "nothing")]


SHORT = {"Steering + CFG,\nonly if needed": "Steering + CFG, if needed"}


def waffles(name, which=(0, 1, 3)):
    o = od()
    setup(15)
    sel = [arms()[i] for i in which]
    n = len(sel)
    left, gap = 0.01, 0.035
    w = (0.98 - gap * (n - 1)) / n
    wh = 16 * w * 10.1 / 25
    H = wh + 1.45
    fig = plt.figure(figsize=(10.1, H))
    for i, (lab, recs, col) in enumerate(sel):
        c = collections.Counter(o.outcome(r) for r in recs)
        ax = fig.add_axes([left + i * (w + gap), 0.55 / H, w, wh / H])
        seq = []
        for k, colr, _ in WCATS:
            seq += [colr] * c[k]
        cols, rws = 25, 16
        for j, colr in enumerate(seq):
            r, q = divmod(j, cols)
            ax.add_patch(Rectangle((q, rws - 1 - r), 0.86, 0.86, color=colr, lw=0))
        ax.set_xlim(-0.1, cols)
        ax.set_ylim(-0.1, rws)
        ax.set_aspect("equal")
        ax.axis("off")
        fg = sum(r["first_close"]["label"] == "instructed" for r in recs)
        ax.text(0.0, 1.17, SHORT.get(lab, lab), transform=ax.transAxes, fontsize=16, weight="bold", color=col,
                va="bottom")
        ax.text(0.0, 1.03, f"{c['placed']} placed · {fg} grasped first", transform=ax.transAxes, fontsize=13.5,
                color=fs.INK2, va="bottom")
    legend_row(fig, 0.2 / H, 0.01, cats=WCATS, size=13.5)
    fig.text(0.99, 0.995, "each square: one held-out episode (400 per method)", ha="right", va="top", fontsize=12.5,
             color=fs.INK2)
    save(fig, name)


def per_task(name):
    setup(15)
    sel = arms()
    names = sorted({r["instructed"] for r in sel[0][1]})
    data = {}
    for lab, recs, col in sel:
        for nm in names:
            rr = [r for r in recs if r["instructed"] == nm]
            data[(lab, nm)] = sum(r["first_close"]["label"] == "instructed" for r in rr)
    order = sorted(names, key=lambda nm: data[(sel[3][0], nm)])
    fig, ax = plt.subplots(figsize=(6.3, 5.6))
    fig.subplots_adjust(left=0.29, right=0.97, top=0.9, bottom=0.1)
    for y, nm in enumerate(order):
        vals = [data[(lab, nm)] for lab, _, _ in sel]
        ax.plot([min(vals), max(vals)], [y, y], color="#D6DADF", lw=6, solid_capstyle="round", zorder=1)
        for (lab, _, col), v, m, ms in zip(sel, vals, ["o", "o", "o", "D"], [9, 9, 9, 10]):
            if lab == "Steering":
                continue
            ax.plot(v, y, m, ms=ms, color=col, zorder=3, mec="white", mew=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=14)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-1, 41)
    ax.set_xlabel("First grasps on the named object (of 40)")
    ax.spines["left"].set_visible(False)
    fs.xgrid(ax)
    x = 0.29
    r = fig.canvas.get_renderer()
    for (lab, _, col), m in zip([sel[0], sel[1], sel[3]], ["o", "o", "D"]):
        fig.add_artist(plt.Line2D([x + 0.01], [0.955], marker=m, ms=9, color=col, transform=fig.transFigure))
        t = fig.text(x + 0.03, 0.955, lab.replace("\n", " ").replace(",", ""), fontsize=13, va="center")
        x = fig.transFigure.inverted().transform(t.get_window_extent(r))[1][0] + 0.03
    save(fig, name)


def arc(name):
    setup(15)
    fig = plt.figure(figsize=(10.1, 3.3))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 10.1)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
    step = 10.1 / 6
    bw = step - 0.14
    ms = [(5.0, "No guidance", "π0.5 on CF-Object", fs.BASE, ""),
          (8.6, "CAG", "reproduced", fs.THIRD, ""),
          (19.2, "CFG", "vs. training prompt", fs.VEL, ""),
          (20.2, "CFG++", "vs. training prompt", fs.VEL, ""),
          (37.0, "Steering", "layer 11", fs.OURS, "*"),
          (44.5, "Steering + CFG", "only if needed", fs.OURS_DEEP, "*")]
    sc = 0.03
    for i, (v, t, sub, col, star) in enumerate(ms):
        x = i * step
        ax.add_patch(Rectangle((x, 0.95), bw, v * sc, color=col, lw=0))
        ax.text(x + 0.02, 0.95 + v * sc + 0.05, f"{v:.1f}%{star}", fontsize=20, weight="bold", color=fs.INK,
                va="bottom")
        ax.text(x + 0.02, 0.84, t, fontsize=14.5, weight="bold", color=col if col != fs.THIRD else fs.INK2,
                va="top")
        ax.text(x + 0.02, 0.53, sub, fontsize=12, color=fs.INK2, va="top")
    for a, b, t, col in ((0, 2, "Reproduced baseline", fs.INK2), (2, 4, "Velocity guidance", fs.VEL),
                         (4, 6, "Steering inside the model", fs.OURS)):
        ax.plot([a * step, b * step - 0.14], [2.86, 2.86], color=col, lw=3, solid_capstyle="butt")
        ax.text(a * step, 2.92, t, fontsize=13.5, color=col, weight="bold", va="bottom")
    fig.text(0.0, 0.01, "Named object placed on CF-Object, 500 episodes; * 400 held-out episodes",
             ha="left", va="bottom", fontsize=11.5, color=fs.INK2)
    save(fig, name)


SAME = [("No guidance", None, 6, 99, [9, 67, 23, 1], fs.BASE),
        ("CFG", "Velocity guidance alone", 24, 91, [33, 39, 28, 0], fs.VEL),
        ("CFG++", None, 28, 94, [40, 31, 25, 4], fs.VEL),
        ("R-CFG++", None, 23, 94, [31, 40, 29, 0], fs.VEL),
        ("A-CFG", None, 24, 93, [36, 33, 27, 4], fs.VEL),
        ("Steering", "Steering inside the model", 39, 99, [59, 19, 18, 4], fs.OURS),
        ("+ CFG", "Steering + velocity guidance", 41, 94, [63, 0, 26, 11], fs.OURS_DEEP),
        ("+ R-CFG++", None, 47, 97, [65, 4, 24, 7], fs.OURS_DEEP),
        ("+ A-CFG", None, 48, 94, [65, 0, 27, 8], fs.OURS_DEEP),
        ("+ CFG, only if needed", None, 52, 96, [73, 0, 24, 3], fs.OURS_DEEP)]


def same_layout():
    ys, heads, y = [], [], 0
    for lab, head, *_ in SAME:
        if head:
            y -= 0.25
            heads.append((y, head))
            y -= 0.8
        ys.append(y)
        y -= 1
    return ys, heads, y


def same_placed(name, w=10.1, h=4.6, left=0.25):
    setup(15)
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=left, right=0.86 if w > 8 else 0.8, top=0.9, bottom=0.12)
    ys, heads, yend = same_layout()
    for y, (lab, _, k, std, _, col) in zip(ys, SAME):
        p, lo, hi = wil(k, 100)
        ax.barh(y, k, height=0.72, color=col, zorder=3)
        ax.plot([lo, hi], [y, y], color=fs.INK, lw=1.0, alpha=0.5, zorder=4)
        ax.text(hi + 0.8, y, f"{k}", ha="left", va="center", fontsize=15, weight="bold")
        ax.text(-1.2, y, lab, ha="right", va="center", fontsize=14)
        ax.text(1.0 + (0.1 if w > 8 else 0.14), y, f"{std}", transform=ax.get_yaxis_transform(), ha="center",
                va="center", fontsize=14, color=fs.INK if std >= 95 else fs.OURS,
                weight="normal" if std >= 95 else "bold")
    for y, t in heads:
        col = {"Velocity guidance alone": fs.VEL, "Steering inside the model": fs.OURS}.get(t, fs.OURS_DEEP)
        ax.text(-1.2, y, t, ha="right", va="center", fontsize=13.5, color=col, weight="bold", style="italic")
    ax.text(1.0 + (0.1 if w > 8 else 0.14), 0.75, "normal\ntasks", transform=ax.get_yaxis_transform(),
            ha="center", va="bottom", fontsize=13, color=fs.INK2, linespacing=1.0)
    ax.set_yticks([])
    ax.set_xlim(0, 65 if w > 8 else 74)
    ax.set_ylim(yend + 0.5, 0.75)
    ax.set_xlabel("Named object placed, of 100 episodes (95% CI)")
    ax.spines["left"].set_visible(False)
    fs.xgrid(ax)
    save(fig, name)


def same_fg(name, w=10.1, h=5.0, left=0.27):
    setup(15)
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=left, right=0.985, top=0.86, bottom=0.12)
    ys, heads, yend = same_layout()
    for y, (lab, _, _, _, parts, _) in zip(ys, SAME):
        x = 0
        for (k, col, _), v in zip(CATS, parts):
            ax.barh(y, v, left=x, height=0.72, color=col, ec="white", lw=1.5, zorder=3)
            if v >= 6:
                ax.text(x + v / 2, y, f"{v}", ha="center", va="center", fontsize=14,
                        color="white" if col in (fs.INSTR, fs.DISTR) else fs.INK, weight="bold")
            x += v
        ax.text(-1.5, y, lab, ha="right", va="center", fontsize=14)
    for y, t in heads:
        col = {"Velocity guidance alone": fs.VEL, "Steering inside the model": fs.OURS}.get(t, fs.OURS_DEEP)
        ax.text(-1.5, y, t, ha="right", va="center", fontsize=13.5, color=col, weight="bold", style="italic")
    ax.set_yticks([])
    ax.set_xlim(0, 100)
    ax.set_ylim(yend + 0.5, 0.6)
    ax.set_xticks([0, 25, 50, 75, 100])
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("First object the gripper closes on, of the same 100 episodes")
    legend_row(fig, 0.95, left)
    save(fig, name)


JOBS = {"same": lambda: (same_placed("new_same"), same_placed("new_same_narrow", w=6.3, h=4.9, left=0.4),
                         same_fg("new_same_fg"), same_fg("new_same_fg_short", h=4.3)),"shortcut": lambda: (shortcut("new_shortcut"), shortcut("new_shortcut_problem", show_best=False)),
        "method": lambda: (method("new_method"), method("new_method_ours", mode="ours")),
        "pipeline": lambda: pipeline("new_pipeline"),
        "unsure": lambda: unsure("new_unsure"),
        "cfg": lambda: cfg_geometry("new_cfg_geometry"),
        "tradeoff": lambda: tradeoff("new_tradeoff"),
        "bars": lambda: bars("new_bars"),
        "stairs": lambda: stairs("new_stairs"),
        "controls": lambda: controls("new_controls"),
        "layer11": lambda: layer11("new_layer11"),
        "control_paths": lambda: control_paths("new_control_paths"),
        "hero": lambda: (hero("new_hero"), hero("new_hero_tall", wide=False), hero_half("new_hero_half")),
        "team": lambda: (team_replication("team_replication"), team_family("team_family"),
                         samplers("team_samplers"), team_transfer("team_transfer"), team_smolvla("team_smolvla"),
                         fg_team("team_firstgrasp")),
        "fg": lambda: fg_heldout("new_firstgrasp"),
        "waffle": lambda: (waffles("new_waffles"), waffles("new_waffles4", which=(0, 1, 2, 3))),
        "pertask": lambda: per_task("new_pertask"),
        "arc": lambda: arc("new_arc")}

if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    for k, f in JOBS.items():
        if "all" in which or k in which:
            f()
            print(k, flush=True)
