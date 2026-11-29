"""Aggregate evaluator JSONL into tables.

    python3 analysis/summarize.py results/part1 [--suite libero_cf_object] [--trials 0 10] [--csv out.csv]

Per configuration: episodes, instructed / distractor / third-object placement (%, Wilson 95% CI), first-grasp breakdown
(instructed / distractor / other / nothing / never), median inference ms per chunk, and a paired comparison of
instructed placement against the baseline ("none") on the same (task, trial) -- every method sees the same initial
noise per chunk, so pairs share the scene, the init state and the noise draws.
"""

import argparse
import collections
import csv
import glob
import json
import math
import pathlib
import statistics


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))  # clamp float round-off (k=0 gave -0.0)


def load(root, suite=None, trials=None, tasks=None):
    rows = []
    for f in glob.glob(f"{root}/**/*.jsonl", recursive=True):
        for line in open(f):
            r = json.loads(line)
            if suite and r["suite"] != suite:
                continue
            if trials and not (trials[0] <= r["trial"] < trials[1]):
                continue
            if tasks is not None and r["task_id"] not in tasks:
                continue
            rows.append(r)
    return rows


def sign_test_p(b, c):
    """Two-sided exact McNemar (binomial) p-value for discordant pairs b (method only) vs c (baseline only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def table(rows, baseline="none"):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["tag"]].append(r)
    base = {(r["task_id"], r["trial"]): r for r in by.get(baseline, [])}
    out = []
    for tag, rs in by.items():
        n = len(rs)
        ins = sum(r["instructed_placed"] for r in rs)
        dis_rows = [r for r in rs if r["distractor_placed"] is not None]
        dis = sum(r["distractor_placed"] for r in dis_rows)
        oth = sum(r["other_placed"] for r in rs)
        fg = collections.Counter(r["first_grasp_cat"] for r in rs)
        att_rows = [r for r in rs if "first_attempt_cat" in r]
        att = collections.Counter(r["first_attempt_cat"] for r in att_rows)
        pairs = [(r["instructed_placed"], base[(r["task_id"], r["trial"])]["instructed_placed"])
                 for r in rs if (r["task_id"], r["trial"]) in base]
        b = sum(1 for m, s in pairs if m and not s)
        c = sum(1 for m, s in pairs if s and not m)
        lat = [r["infer_ms_median"] for r in rs if r.get("infer_ms_median")]
        lo, hi = wilson(ins, n)
        out.append({
            "config": tag, "spec": rs[0].get("spec"), "n": n,
            "instructed_%": 100 * ins / n, "instructed_ci": f"[{lo:.1f}, {hi:.1f}]",
            "distractor_%": 100 * dis / len(dis_rows) if dis_rows else float("nan"),
            "other_%": 100 * oth / n,
            **{f"grasp_{k}_%": 100 * fg.get(k, 0) / n for k in ("instructed", "distractor", "other", "nothing", "never")},
            **{f"attempt_{k}_%": 100 * att.get(k, 0) / len(att_rows) if att_rows else float("nan")
               for k in ("instructed", "distractor", "other")},
            "paired_n": len(pairs), "gain_vs_base": b - c, "mcnemar_p": sign_test_p(b, c),
            "infer_ms": statistics.median(lat) if lat else float("nan"),
            "tasks": len({r["task_id"] for r in rs}),
        })
    return sorted(out, key=lambda r: -r["instructed_%"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--suite", default="libero_cf_object")
    p.add_argument("--trials", type=int, nargs=2)
    p.add_argument("--tasks", type=int, nargs="*")
    p.add_argument("--baseline", default="none")
    p.add_argument("--csv")
    args = p.parse_args()
    rows = load(args.root, args.suite, args.trials, set(args.tasks) if args.tasks else None)
    t = table(rows, args.baseline)
    cols = ["config", "n", "instructed_%", "instructed_ci", "distractor_%", "other_%", "grasp_instructed_%",
            "grasp_distractor_%", "grasp_other_%", "grasp_nothing_%", "grasp_never_%", "attempt_instructed_%",
            "attempt_distractor_%", "gain_vs_base", "mcnemar_p",
            "infer_ms"]
    print(" | ".join(cols))
    for r in t:
        print(" | ".join(f"{r[c]:.1f}" if isinstance(r[c], float) and c != "mcnemar_p" else
                         (f"{r[c]:.3f}" if c == "mcnemar_p" else str(r[c])) for c in cols))
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(t[0].keys()))
            w.writeheader()
            w.writerows(t)


if __name__ == "__main__":
    main()
