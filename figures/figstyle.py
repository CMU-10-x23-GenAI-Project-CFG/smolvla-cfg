import math
import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO = pathlib.Path(__file__).resolve().parents[1]
FIG = REPO / "results/figures"

INK = "#16181D"
INK2 = "#565C66"
INK3 = "#8E949C"
GRID = "#E4E7EB"
RULE = "#C9CED4"
SURFACE = "#FFFFFF"
PANEL = "#F4F6F8"

BASE = "#7D838C"
VEL = "#2368BD"
VEL_LIGHT = "#7FA6D6"
OURS = "#A9164A"
OURS_LIGHT = "#D97A99"
OURS_DEEP = "#6E0B30"
BEST = OURS
LABELFREE = OURS_LIGHT

INSTR = "#009C8E"
DISTR = "#2B2F36"
THIRD = "#A7ADB4"
SPOT = "#16181D"

METHOD = {
    "baseline": BASE,
    "velocity": VEL,
    "ours": OURS,
    "labelfree": OURS_LIGHT,
}

CATEGORICAL = [VEL, OURS, OURS_LIGHT]

SEQ_CRIMSON = ["#FBEDF1", "#F4D2DD", "#EBB0C3", "#DE87A3", "#CC5880", "#A9164A", "#86103A", "#5E0A28"]
SEQ_TEAL = ["#E6F6F4", "#C2EAE5", "#8FD8CF", "#55C1B4", "#1FA89A", "#009C8E", "#007A70", "#005750"]
SEQ_BLUE = ["#E8F0FA", "#CFE0F4", "#A9C7EA", "#7FA9DC", "#5288CB", "#2C6BB3", "#22548E", "#183D68"]
DIVERGING = ("#2368BD", "#EEF0F2", "#A9164A")


def _font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Nimbus Sans", "Nimbus Sans L", "TeX Gyre Heros", "Liberation Sans", "DejaVu Sans"):
        if name in names:
            return name
    return "DejaVu Sans"


FONT = _font()


def use(size=8.5):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "font.size": size,
        "axes.titlesize": size + 1,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 6,
        "axes.labelsize": size,
        "axes.labelcolor": INK2,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.6,
        "axes.facecolor": SURFACE,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": size - 0.5,
        "ytick.labelsize": size - 0.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "legend.fontsize": size - 0.5,
        "legend.handlelength": 1.4,
        "figure.facecolor": SURFACE,
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": INK,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "patch.linewidth": 0,
    })


def save(fig, name, folder="paper_inspired", formats=("pdf", "png", "svg")):
    out = FIG / folder
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=400 if ext == "png" else None)
        paths.append(p)
    plt.close(fig)
    return paths


def ygrid(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


_MACHADO = {
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "tritan": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}


def _lin(h):
    h = h.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out


def _oklab(rgb):
    r, g, b = rgb
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _sim(h, kind):
    r, g, b = _lin(h)
    M = _MACHADO[kind]
    return [min(1, max(0, M[i][0] * r + M[i][1] * g + M[i][2] * b)) for i in range(3)]


def delta_e(a, b, kind=None):
    A = _oklab(_sim(a, kind) if kind else _lin(a))
    B = _oklab(_sim(b, kind) if kind else _lin(b))
    return 100 * math.dist(A, B)


def _rel(h):
    r, g, b = _lin(h)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    x, y = sorted([_rel(a), _rel(b)], reverse=True)
    return (x + 0.05) / (y + 0.05)


def validate(palette, pairs="adjacent", surface=SURFACE, band=(0.43, 0.78)):
    rows = []
    ok = True
    for c in palette:
        L, a, b = _oklab(_lin(c))
        C = math.hypot(a, b)
        good = band[0] <= L <= band[1] and C >= 0.10
        ok &= good
        rows.append(f"{c}: L={L:.3f} C={C:.3f} contrast={contrast(c, surface):.2f} {'ok' if good else 'FAIL band/chroma'}")
    n = len(palette)
    pl = [(i, j) for i in range(n) for j in range(i + 1, n)] if pairs == "all" else [(i, i + 1) for i in range(n - 1)]
    worst_cvd = min((delta_e(palette[i], palette[j], k), k, palette[i], palette[j]) for i, j in pl for k in ("protan", "deutan"))
    worst_norm = min((delta_e(palette[i], palette[j]), palette[i], palette[j]) for i, j in pl)
    rows.append(f"CVD worst {pairs}: {worst_cvd[0]:.1f} ({worst_cvd[1]}) {worst_cvd[2]}-{worst_cvd[3]} "
                f"{'pass' if worst_cvd[0] >= 8 else 'floor' if worst_cvd[0] >= 6 else 'FAIL'}")
    rows.append(f"normal worst {pairs}: {worst_norm[0]:.1f} {worst_norm[1]}-{worst_norm[2]} {'pass' if worst_norm[0] >= 15 else 'FAIL'}")
    ok &= worst_cvd[0] >= 6 and worst_norm[0] >= 15
    return ok, rows


if __name__ == "__main__":
    for name, pal, pairs in [
        ("methods", [VEL, OURS, OURS_LIGHT], "all"),
        ("scene", [INSTR, DISTR, VEL, OURS], "all"),
    ]:
        ok, rows = validate(pal, pairs)
        print(name, "OK" if ok else "FAIL")
        for r in rows:
            print("  ", r)
    print("font", FONT)
