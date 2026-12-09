"""Experiment plan -> per-box job files for experiments/runners/runner.py.

    python3 experiments/runners/plan.py <phase> [--boxes cfg-a:2 cfg-b:4 cfg-c:2]   (box:servers; weight ~ servers)

Units are 10 trials of one task for one spec; units are ordered (trial block, task, spec) so every spec progresses at
the same pace, then dealt to boxes in proportion to their GPU capacity.
"""

import argparse
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
N_TASKS = {"libero_cf_object": 10, "libero_cf_spatial": 15, "libero_object": 10}

# ---- Part 1: pi0.5 -------------------------------------------------------------------------------------------------
REPLICATION = {  # 50 trials/task on both CF suites (paper: Table III)
    "none": "method=none",
    "cag-mask-w1.5": "method=cag,neg=mask,w=1.5",
}
SCREEN = {  # 10 trials/task (trials 0-9) on libero_cf_object
    "cag-mask-w2": "method=cag,neg=mask,w=2",
    "cag-mask-w3": "method=cag,neg=mask,w=3",
    **{f"cfg-{neg}-w{w:g}": f"method=cfg,neg={neg},w={w:g}" for neg in ("mask", "train") for w in (1.5, 2, 3)},
    **{f"cfg-{neg}-w{w:g}": f"method=cfg,neg={neg},w={w:g}" for neg in ("empty", "generic", "other", "absent")
       for w in (2, 3)},
    **{f"acfg-w{w:g}": f"method=acfg,neg=cond,w={w:g}" for w in (2, 3)},
    **{f"early-train-w3-k{k}": f"method=cfg,neg=train,w=3,sched=early,k={k}" for k in (2, 4, 6)},
    "early-train-w5-k2": "method=cfg,neg=train,w=5,sched=early,k=2",
    **{f"cfgpp-train-l{l:g}": f"method=cfgpp,neg=train,w={l:g}" for l in (0.25, 0.5, 0.75, 1.0)},
    **{f"rcfgpp-train-w{w:g}": f"method=rcfgpp,neg=train,w={w:g}" for w in (1, 2)},
}


# chosen from the screen (results/report: p1_screen_cf_object.csv)
CONFIRM = {
    "cfgpp-train-l1": "method=cfgpp,neg=train,w=1",
    "cfg-train-w2": "method=cfg,neg=train,w=2",
    "cfg-mask-w2": "method=cfg,neg=mask,w=2",
    "cfg-absent-w3": "method=cfg,neg=absent,w=3",
    "rcfgpp-train-w2": "method=rcfgpp,neg=train,w=2",
}
TRANSFER_CF_SPATIAL = {k: SCREEN[k] for k in ("cfg-train-w2", "cfgpp-train-l1", "rcfgpp-train-w2", "cfg-generic-w3")}
TRANSFER_LIBERO_OBJECT = {**REPLICATION, **{k: SCREEN[k] for k in ("cfg-train-w2", "cfgpp-train-l1", "cfg-generic-w3")}}


def fitted_specs():
    """Fitted schedules (Eq. 2) as table specs; cross-fit halves are only evaluated on the other half's tasks."""
    out = {}
    d = REPO / "results/schedules"
    for name, tasks in (("capture_tasks0-4", range(5, 10)), ("capture_tasks5-9", range(0, 5)), ("cf_demos", range(10))):
        f = d / f"{name}.json"
        if f.exists():
            w = json.loads(f.read_text())["w"]
            out[f"fitted-{name}"] = ("method=cfg,neg=train,sched=table,table=" + ":".join(f"{x:.3f}" for x in w), list(tasks))
    return out


# ---- Part 2: SmolVLA (original / fine-tuned control / fine-tuned on swapped-identity demos) ----------------------------
SMOL_SCREEN = {
    "none": "method=none",
    "cag-mask-w2": "method=cag,neg=mask,w=2",
    "cfg-mask-w2": "method=cfg,neg=mask,w=2",
    **{f"cfg-train-w{w:g}": f"method=cfg,neg=train,w={w:g}" for w in (1.5, 2, 3)},
    "cfg-absent-w2": "method=cfg,neg=absent,w=2",
    "cfgpp-train-l1": "method=cfgpp,neg=train,w=1",
    "early-train-w3-k4": "method=cfg,neg=train,w=3,sched=early,k=4",
    "acfg-w3": "method=acfg,neg=cond,w=3",
}


def units(specs, suite, trials, tasks=None, capture="none", video=0, block=10):
    out = []
    for lo in range(trials[0], trials[1], block):
        hi = min(lo + block, trials[1])
        for t in tasks if tasks is not None else range(N_TASKS[suite]):
            for name, spec in specs.items():
                out.append({"name": name, "spec": spec, "suite": suite, "tasks": [t], "trials": [lo, hi],
                            "capture": capture, "video": video})
    return out


def phase_units(phase, args=None):
    if phase == "custom":
        # --specs name=SPEC ... --suite S --trials LO HI [--tasks ...]; several blocks via repeated invocations + --tag
        specs = dict(x.split("=", 1) for x in args.specs)
        return units(specs, args.suite, tuple(args.trials), tasks=args.tasks, capture=args.capture)
    if phase == "p1-screen":
        # replication (50 trials) + screen (10 trials). Successful episodes are captured for the fitted schedule.
        u = units({**REPLICATION, **SCREEN}, "libero_cf_object", (0, 10), capture="success", video=1)
        u += units(REPLICATION, "libero_cf_object", (10, 50), capture="success")
        u += units(REPLICATION, "libero_cf_spatial", (0, 50))
        return u
    if phase == "p1-fitted":  # fitted schedules: screen (0-10) + confirm (10-50) together; own job files because the
        u = []                # fits finished after p1-followup was dealt to boxes
        for name, (spec, tasks) in fitted_specs().items():
            u += units({name: spec}, "libero_cf_object", (0, 50), tasks=tasks)
        return u
    if phase == "p1-followup":
        u = units(CONFIRM, "libero_cf_object", (10, 50))
        u += units(TRANSFER_CF_SPATIAL, "libero_cf_spatial", (0, 20))
        u += units(TRANSFER_LIBERO_OBJECT, "libero_object", (0, 20))
        return u
    if phase == "p2-screen":
        u = units(SMOL_SCREEN, "libero_cf_object", (0, 10), video=1)
        u += units({"none": "method=none"}, "libero_object", (0, 50))
        return u
    raise KeyError(phase)


def split(all_units, boxes, model, out):
    weights = {b: s for b, s in boxes}
    total = sum(weights.values())
    jobs = {b: [] for b in weights}
    credit = {b: 0.0 for b in weights}
    for u in all_units:  # weighted round-robin keeps each box's share of every spec proportional
        for b in credit:
            credit[b] += weights[b] / total
        b = max(credit, key=credit.get)
        credit[b] -= 1
        jobs[b].append(u)
    return {b: {"model": model, "servers": weights[b], "workers": 7, "out": out, "units": us} for b, us in jobs.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase")
    p.add_argument("--boxes", nargs="+", default=["cfg-b:2", "cfg-d:2"])
    p.add_argument("--model", default="pi05")
    p.add_argument("--out", default="results/part1")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--tag", default="", help="suffix for job file names")
    p.add_argument("--specs", nargs="*", default=[], help="custom: name=SPEC")
    p.add_argument("--suite", default="libero_cf_object")
    p.add_argument("--trials", type=int, nargs=2, default=[0, 10])
    p.add_argument("--tasks", type=int, nargs="*", default=None)
    p.add_argument("--capture", default="none")
    args = p.parse_args()
    boxes = [(b.split(":")[0], int(b.split(":")[1])) for b in args.boxes]
    for box, job in split(phase_units(args.phase, args), boxes, args.model, args.out).items():
        if args.checkpoint:
            job["checkpoint"] = args.checkpoint
        path = REPO / "experiments/jobs" / f"{args.phase}{args.tag}_{box}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(job, indent=1))
        print(path.name, len(job["units"]), "units")


if __name__ == "__main__":
    main()
