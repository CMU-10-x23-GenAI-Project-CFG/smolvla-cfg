"""Collate all evaluation JSONL into result tables (markdown + CSV) and figures.

    uv run --no-project --with matplotlib --with numpy python analysis/collate.py [--root results] [--out results/report]

Tables are keyed by config name (the job's unit name). Rates are % of episodes; CIs are Wilson 95%.
"""

import argparse
import collections
import csv
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from summarize import load, table, wilson  # noqa: E402

COLS = [("n", "n"), ("instructed_%", "instructed"), ("instructed_ci", "95% CI"), ("distractor_%", "distractor"),
        ("other_%", "third obj."), ("grasp_instructed_%", "1st grasp: instr."),
        ("grasp_distractor_%", "1st grasp: distr."), ("grasp_other_%", "1st grasp: other"),
        ("grasp_nothing_%", "1st close: nothing"), ("attempt_instructed_%", "1st attempt: instr."),
        ("gain_vs_base", "paired gain"), ("mcnemar_p", "McNemar p"), ("infer_ms", "ms/chunk")]
# categorical slots of the validated default palette, assigned in fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2 = "#191919", "#666666"


def fmt(v, key):
    if isinstance(v, float):
        return f"{v:.3f}" if key == "mcnemar_p" else ("-" if v != v else f"{v:.1f}")
    return str(v)


def md_table(rows, cols=COLS, first="config"):
    head = "| " + " | ".join([first] + [c[1] for c in cols]) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    body = ["| " + " | ".join([r["config"]] + [fmt(r.get(k, float("nan")), k) for k, _ in cols]) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def touch_rates(rows):
    """Paper-style grounding: % episodes where the gripper touched the instructed / distractor object."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["tag"]].append(r)
    out = {}
    for tag, rs in by.items():
        f = sum(r["touched"].get(r["instructed"], False) for r in rs) / len(rs) * 100
        b = sum(r["touched"].get(r["distractor"], False) for r in rs if r["distractor"] != r["instructed"]) / len(rs) * 100
        out[tag] = (f, b)
    return out


def strength_figure(rows, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = collections.OrderedDict([
        ("CAG (masked, end mix)", r"^cag-mask-w([\d.]+)$"),
        ("per-step CFG, masked", r"^cfg-mask-w([\d.]+)$"),
        ("per-step CFG, train. instr.", r"^cfg-train-w([\d.]+)$"),
        ("CFG++, train. instr. (λ)", r"^cfgpp-train-l([\d.]+)$"),
        ("Rect.-CFG++, train. instr.", r"^rcfgpp-train-w([\d.]+)$"),
    ])
    t = {r["config"]: r for r in table(rows)}
    base = t.get("none")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, (key, label) in zip(axes, [("instructed_%", "instructed placement (%)"),
                                         ("grasp_nothing_%", "first close on nothing (%)")]):
        for i, (name, pat) in enumerate(fams.items()):
            pts = sorted((float(re.match(pat, c).group(1)), r[key]) for c, r in t.items() if re.match(pat, c))
            if base is not None and "cfgpp" not in pat:
                pts = [(1.0, base[key])] + pts
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, "-o", color=SERIES[i], lw=2, ms=6, label=name)
        if base is not None:
            ax.axhline(base[key], color=TEXT2, lw=1, ls=":")
        ax.set_xlabel("guidance strength w (λ for CFG++)", color=TEXT)
        ax.set_ylabel(label, color=TEXT)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def grasp_figure(rows, configs, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = {r["config"]: r for r in table(rows)}
    configs = [c for c in configs if c in t]
    cats = [("grasp_instructed_%", "instructed"), ("grasp_distractor_%", "distractor"), ("grasp_other_%", "other object"),
            ("grasp_nothing_%", "nothing"), ("grasp_never_%", "never closed")]
    fig, ax = plt.subplots(figsize=(max(6, 0.75 * len(configs) + 2), 4))
    bottom = [0.0] * len(configs)
    for i, (k, lab) in enumerate(cats):
        vals = [t[c][k] for c in configs]
        ax.bar(range(len(configs)), vals, bottom=bottom, color=SERIES[i], label=lab, edgecolor="white", linewidth=2,
               width=0.7)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("% of episodes", color=TEXT)
    ax.set_title(title, color=TEXT)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def schedule_figure(fits, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (name, f) in enumerate(fits.items()):
        steps = list(range(1, len(f["w"]) + 1))
        ax.plot(steps, f["w"], "-o", color=SERIES[i], lw=2, ms=6, label=f"{name} (n={f['samples']})")
    ax.axhline(1.0, color=TEXT2, lw=1, ls=":")
    ax.set_xlabel("Euler step (1 = noisiest, tau = 1)", color=TEXT)
    ax.set_ylabel("fitted w*(tau)", color=TEXT)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


XFIT = ("fitted-capture_tasks0-4", "fitted-capture_tasks5-9")


def merge_xfit(rows):
    """The capture fits are cross-fit halves (fit on tasks 0-4, run on 5-9 and vice versa); together they cover every
    task once with a schedule fitted on other tasks, so report them as one config."""
    return [{**r, "tag": "fitted-capture-xfit"} if r["tag"] in XFIT else r for r in rows]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results")
    p.add_argument("--out", default="results/report")
    args = p.parse_args()
    root, out = pathlib.Path(args.root), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads((pathlib.Path(__file__).parent / "paper_reference.json").read_text())
    md = ["# Results (auto-generated by analysis/collate.py)\n"]

    # ---- Part 1 ----
    p1 = root / "part1"
    if p1.exists():
        md.append("## Part 1: pi0.5\n")
        md.append("### Replication of LIBERO-CF Table 3 (pi0.5, 50 trials/task)\n")
        md.append("| suite | method | instructed (ours) | distractor (ours) | instructed (paper) | distractor (paper) |"
                  " grounding F/B (ours) | grounding F/B (paper) | n |\n|---|---|---|---|---|---|---|---|---|")
        for suite in ("libero_cf_object", "libero_cf_spatial"):
            rows = load(p1, suite, (0, 50))
            t = {r["config"]: r for r in table(rows)}
            touch = touch_rates(rows)
            for m in ("none", "cag-mask-w1.5"):
                if m not in t:
                    continue
                r, pr = t[m], ref["pi05"][suite][m]
                md.append(f"| {suite} | {m} | {r['instructed_%']:.1f} {r['instructed_ci']} | {r['distractor_%']:.1f} | "
                          f"{pr['success_F']} | {pr['success_B']} | {touch[m][0]:.1f} / {touch[m][1]:.1f} | "
                          f"{pr['grounding_F']} / {pr['grounding_B']} | {r['n']} |")
        md.append("")
        screen = merge_xfit(load(p1, "libero_cf_object", (0, 10)))
        t = table(screen)
        write_csv(t, out / "p1_screen_cf_object.csv")
        md.append("### Screen: libero_cf_object, trials 0-9 (100 episodes per config)\n")
        md.append(md_table(t) + "\n")
        strength_figure(screen, out / "p1_strength.png", "pi0.5 on libero_cf_object (screen, trials 0-9)")
        md.append("![strength](p1_strength.png)\n")
        grasp_figure(screen, [r["config"] for r in t], out / "p1_first_grasp.png", "pi0.5: first grasp (screen)")
        md.append("![first grasp](p1_first_grasp.png)\n")
        full = merge_xfit(load(p1, "libero_cf_object", (0, 50)))
        counts = collections.Counter(r["tag"] for r in full)
        confirmed = [c for c, n in counts.items() if n >= 450]
        if confirmed:
            t = [r for r in table([r for r in full if r["tag"] in confirmed])]
            write_csv(t, out / "p1_confirm_cf_object.csv")
            md.append("### Confirmation: libero_cf_object, all 50 trials (500 episodes per config)\n")
            md.append(md_table(t) + "\n")
            held = table([r for r in full if r["tag"] in confirmed and r["trial"] >= 10])
            md.append("Held-out trials 10-49 only (selection-free estimate):\n")
            md.append(md_table(held) + "\n")
        for suite in ("libero_cf_spatial", "libero_object"):
            rows = load(p1, suite)
            if rows:
                t = table(rows)
                write_csv(t, out / f"p1_{suite}.csv")
                md.append(f"### Transfer: {suite}\n")
                md.append(md_table(t) + "\n")
        fits = {}
        for f in sorted((root / "schedules").glob("*.json")) if (root / "schedules").exists() else []:
            fits[f.stem] = json.loads(f.read_text())
        if fits:
            schedule_figure(fits, out / "p1_fitted_schedules.png")
            md.append("### Fitted schedules w*(tau) (Eq. 2)\n")
            md.append("| fit | samples | " + " | ".join(f"step {i + 1}" for i in range(10)) + " |\n|---|---|" + "---|" * 10)
            for name, fdat in fits.items():
                md.append(f"| {name} | {fdat['samples']} | " + " | ".join(f"{w:.2f}" for w in fdat["w"]) + " |")
            md.append("\n![fitted schedules](p1_fitted_schedules.png)\n")

    # ---- Part 2 ----
    p2 = root / "part2"
    if p2.exists():
        md.append("## Part 2: SmolVLA (original / fine-tune control / fine-tune on swapped-identity demos)\n")
        for model_dir in sorted(x for x in p2.iterdir() if x.is_dir() and not x.name.startswith("_")):
            for suite in ("libero_cf_object", "libero_object", "libero_cf_spatial"):
                rows = load(model_dir, suite)
                if not rows:
                    continue
                t = table(rows)
                write_csv(t, out / f"p2_{model_dir.name}_{suite}.csv")
                md.append(f"### {model_dir.name}: {suite}\n")
                md.append(md_table(t) + "\n")
        sc = root / "shortcut"
        if sc.exists():
            md.append("### Shortcut diagnostics (first observation of 100 libero_cf_object episodes)\n")
            md.append("| model | instruction/noise | image/noise | cos(reach, memorised spot) | cos(reach, instructed obj.) |"
                      " cos(reach, distractor) | cos(g, instr - distr) | cos(g, memo - distr) |\n|---|---|---|---|---|---|---|---|")
            for f in sorted(sc.glob("*.json")):
                s = json.loads(f.read_text())["summary"]
                md.append(f"| {f.stem} | {s['instruction_over_noise']:.2f} | {s['image_over_noise']:.2f} | "
                          f"{s['cos_reach_memorised']:.2f} | {s['cos_reach_instructed']:.2f} | {s['cos_reach_distractor']:.2f} | "
                          f"{s['cos_g_instr_minus_distractor']:.2f} | {s['cos_g_memo_minus_distractor']:.2f} |")
            md.append("")
    (out / "RESULTS.md").write_text("\n".join(md))
    print(f"wrote {out / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
