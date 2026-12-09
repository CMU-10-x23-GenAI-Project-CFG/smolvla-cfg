import collections
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[2] / "results/paper_pi05")
TASKS = json.loads((pathlib.Path(__file__).resolve().parent / "cf_tasks.json").read_text())
PAPER = {
    ("b0", "object"): (11.4, 68.8, 5.8, 66.8),
    ("tf", "object"): (24.6, 65.2, 9.2, 41.4),
    ("b0", "spatial"): (39.3, 61.3, 24.4, 56.9),
    ("tf", "spatial"): (52.0, 45.3, 27.3, 33.3),
    ("b0", "long"): (51.6, 58.4, 15.8, 50.4),
    ("tf", "long"): (60.7, 56.7, 20.9, 36.7),
    ("b0", "ood"): (20.7, 74.0, 6.9, 69.6),
    ("tf", "ood"): (24.8, 71.9, 9.9, 62.7),
}
NAME = re.compile(r"rollout_(.+)_(\d{3})_(?:success|failure)")


def load(run_dir):
    latest = {}
    for path in sorted(run_dir.glob("attempt_*/rollouts/*/trajectories/*.json"), key=lambda p: int(p.parts[-5].split("_")[1])):
        m = NAME.match(path.stem)
        latest[(m.group(1), m.group(2))] = path
    return {k: json.loads(p.read_text()) for k, p in latest.items()}


def rates(suite, episodes):
    counts = collections.Counter()
    per_task = collections.Counter()
    for (task, _), ep in episodes.items():
        meta = TASKS[f"libero_cf_{suite}/{task}.bddl"]
        flags = {c["condition"]: c for c in ep["per_condition"]}
        per_task[task] += 1
        counts["n"] += 1
        inst = flags.get(meta["instructed"], {})
        biased = [flags[c] for c in ([meta["default"]] if meta["default"] else meta["others"]) if c in flags]
        counts["ft"] += bool(inst.get("touched"))
        counts["fs"] += bool(inst.get("success"))
        counts["bt"] += any(c["touched"] for c in biased)
        counts["bs"] += any(c["success"] for c in biased)
    n = max(counts["n"], 1)
    return counts["n"], len(per_task), [100 * counts[k] / n for k in ("ft", "bt", "fs", "bs")]


print(f"{'run':14s} {'eps':>4s} {'tasks':>5s}   grounding F/B        success F/B        | paper grounding   paper success")
for (variant, suite), paper in PAPER.items():
    run = ROOT / f"{variant}_{suite}"
    if not run.exists():
        continue
    n, tasks, r = rates(suite, load(run))
    print(f"{variant}_{suite:10s} {n:4d} {tasks:5d}   {r[0]:5.1f} / {r[1]:5.1f}      {r[2]:5.1f} / {r[3]:5.1f}     | {paper[0]:5.1f} / {paper[1]:5.1f}   {paper[2]:5.1f} / {paper[3]:5.1f}")
