import argparse
import csv
import io
import json
import os
import pathlib
import re
import shutil
import tarfile

RESULTS = pathlib.Path(__file__).resolve().parents[2] / "results"
PRANEET = pathlib.Path(os.environ.get("PRANEET_RESULTS", RESULTS / "praneet"))

RUNS = [
    ("pi05", "pi05_cf_object_n50", RESULTS / "pi05_cf_object_n50", "libero_cf_object", "Modal, NVIDIA L4"),
    ("pi05", "pi05_cf_object_n50_confirm", RESULTS / "pi05_cf_object_n50_confirm", "libero_cf_object", "Modal, NVIDIA L4"),
    ("pi05", "pi05_cf_object_step_screen", RESULTS / "pi05_cf_object_step_screen", "libero_cf_object", "Modal, NVIDIA L4"),
    ("pi05", "pi05_cf_object_controls_screen", RESULTS / "pi05_cf_object_controls_screen", "libero_cf_object", "Modal, NVIDIA L4"),
    ("pi05", "pi05_cf_object_screen2", RESULTS / "pi05_cf_object_screen2", "libero_cf_object", "Modal, NVIDIA L4"),
    ("pi05", "pi05_cf_object_cfgpp_screen", RESULTS / "pi05_cf_object_cfgpp_screen", "libero_cf_object", "vast.ai, RTX 3090"),
    ("pi05", "pi05_cf_object_cfgpp_controls", RESULTS / "pi05_cf_object_cfgpp_controls", "libero_cf_object", "vast.ai, RTX 3090"),
    ("pi05", "pi05_cf_object", RESULTS / "pi05_cf_object", "libero_cf_object", "local RTX 4090"),
    ("pi05", "pi05_libero_object_guided_n5", RESULTS / "pi05_libero_object_guided_n5", "libero_object", "Modal, NVIDIA L4"),
    ("pi05", "paper_pi05", RESULTS / "paper_pi05", None, "local RTX 4090"),
    ("pi05", "pi05_cf_object_n50_delta", RESULTS / "pi05_cf_object_n50_delta", "libero_cf_object", "NCSA Delta, A40"),
    ("pi05", "pi05_libero_object_n50_delta", RESULTS / "pi05_libero_object_n50_delta", "libero_object", "NCSA Delta, A40"),
    ("pi05", "pi05_cf_spatial_n50_delta", RESULTS / "pi05_cf_spatial_n50_delta", "libero_cf_spatial", "NCSA Delta, A40"),
    ("smolvla", "sweep_cf_object", RESULTS / "sweep_cf_object", "libero_cf_object", "local RTX 4090"),
    ("smolvla", "screen_baselines", RESULTS / "screen_baselines", None, "local RTX 4090"),
    ("smolvla", "early_step_screen", PRANEET, "libero_cf_object", "vast.ai, RTX 3090"),
]

SKIP_CONFIGS = {"analysis", "queue", "slurm", "__pycache__"}
KEEP_NAMES = {"client.log", "server.log", "cell.txt", "run.txt", "run.json", "status.txt"}
ROOT_FILES = {"cells.log", "cells_host1.log", "grasp_targets.txt", "progress.log"}
EPISODE = re.compile(r"rollout_(.+)_(\d{3})_(success|failure)")
NULLS = {
    "negative": "training-instruction negative (names the benchmark distractor; oracle)",
    "mask": "masked language tokens (CAG null)",
    "empty": "empty-string prompt",
    "wrong": "training instruction for a third object in the scene",
    "paraphrase": "paraphrase naming the distractor (oracle)",
    "generic": "generic prompt, no object named",
    "absent": "training instruction for an object not in the scene",
}
SMOLVLA_EARLY = {"base": "final-chunk mix, training-instruction negative, w=2",
                 **{f"early_k{k}": f"per-step CFG on first {k} of 10 steps, training-instruction negative, w=2"
                    for k in (2, 4, 6, 8)}}
PAPER = {"b0": "no guidance, libero-cf reference server", "tf": "training-free CAG, libero-cf reference server"}


def describe(run, config):
    if run == "early_step_screen":
        return SMOLVLA_EARLY.get(config, config)
    if run == "paper_pi05":
        return PAPER.get(config.split("_")[0], config)
    if run == "screen_baselines" or config == "baseline":
        return "no guidance"
    null, _, scale = config.rpartition("_w")
    if null.endswith("-cfgpp"):
        return f"CFG++ at every step, lambda={scale}, {NULLS[null[:-6]]}"
    base, step, k = null.partition("-step")
    if step:
        steps = f"first {k} of 10 steps" if k else "every step"
        return f"per-step CFG on {steps}, w={scale}, {NULLS[base]}"
    return f"final-chunk mix (CAG), w={scale}, {NULLS[base]}"


def suite_of(run, config, default):
    if default:
        return default
    if run == "paper_pi05":
        return "libero_cf_object" if config.endswith("object") else "libero_cf_spatial"
    return config.rsplit("-", 1)[0]


def episodes(config_dir):
    found = {}
    for path in sorted(config_dir.rglob("trajectories/*.json")):
        match = EPISODE.search(path.name)
        if match:
            found[(match.group(1), match.group(2))] = path
    return found


def tally(found, suite):
    row = {"episodes": len(found), "tasks": len({task for task, _ in found}), "success": 0, "unreadable": 0,
           "instructed_touched": "", "instructed_placed": "", "distractor_touched": "", "distractor_placed": ""}
    counts = [0, 0, 0, 0]
    for key, path in list(found.items()):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            del found[key]
            row["episodes"] -= 1
            row["unreadable"] += 1
            continue
        row["success"] += data.get("result") == "success"
        per = data.get("per_condition") or []
        if suite == "libero_cf_object" and len(per) == 2:
            counts[0] += bool(per[0]["touched"])
            counts[1] += bool(per[0]["success"])
            counts[2] += bool(per[1]["touched"])
            counts[3] += bool(per[1]["success"])
    if suite == "libero_cf_object":
        row.update(zip(["instructed_touched", "instructed_placed", "distractor_touched", "distractor_placed"], counts))
        row["success"] = ""
    return row


def tally_logs(config_dir):
    row = {"episodes": 0, "tasks": 0, "success": 0, "unreadable": 0,
           "instructed_touched": "", "instructed_placed": "", "distractor_touched": "", "distractor_placed": ""}
    for log in sorted(config_dir.rglob("client.log")):
        text = log.read_text(errors="ignore")
        done = re.findall(r"# episodes completed so far: (\d+)", text)
        wins = re.findall(r"# successes: (\d+)", text)
        if done and wins:
            row["episodes"] += int(done[-1])
            row["success"] += int(wins[-1])
            row["tasks"] += text.count("Final results for task")
    return row


def started_logs(config_dir):
    stamps = sorted(m.group(1) for log in config_dir.rglob("client.log")
                    for m in [re.search(r"(\d{4}-\d{2}-\d{2}) ", log.read_text(errors="ignore")[:4000])] if m)
    return stamps[0] if stamps else ""


def started(config_dir):
    stamps = sorted(re.search(r"-(\d{8})", p.name).group(1) for p in config_dir.rglob("rollouts/*")
                    if p.is_dir() and re.search(r"-(\d{8})", p.name))
    return f"{stamps[0][:4]}-{stamps[0][4:6]}-{stamps[0][6:]}" if stamps else ""


def export_config(config_dir, out, found):
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(config_dir.rglob("*")):
        if path.is_file() and path.name in KEEP_NAMES:
            target = out / path.relative_to(config_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    if not found:
        return
    with tarfile.open(out / "trajectories.tar.gz", "w:gz") as tar:
        for (task, episode), path in sorted(found.items()):
            data = path.read_bytes()
            info = tarfile.TarInfo(f"trajectories/{path.name}")
            info.size = len(data)
            info.mtime = int(path.stat().st_mtime)
            tar.addfile(info, io.BytesIO(data))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    rows = []
    for model, run, source, default_suite, hardware in RUNS:
        if not source.is_dir():
            continue
        for config_dir in sorted(p for p in source.iterdir() if p.is_dir() and not p.is_symlink()):
            config = config_dir.name
            if config in SKIP_CONFIGS:
                continue
            found = episodes(config_dir)
            suite = suite_of(run, config, default_suite)
            counts = tally(found, suite) if found else tally_logs(config_dir)
            if not counts["episodes"]:
                continue
            rel = pathlib.Path(model) / run / config
            rows.append({"model": model, "run": run, "config": config, "suite": suite,
                         "method": describe(run, config), **counts, "hardware": hardware,
                         "started": started(config_dir) or started_logs(config_dir), "path": str(rel)})
            if not args.index_only:
                export_config(config_dir, out / rel, found)
        if not args.index_only:
            for name in ROOT_FILES:
                if (source / name).is_file():
                    (out / model / run).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source / name, out / model / run / name)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} configs, {sum(r['episodes'] for r in rows)} episodes -> {out}")


if __name__ == "__main__":
    main()
