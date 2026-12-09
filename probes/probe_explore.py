import argparse
import json
import pathlib

import numpy as np

from probe_report import STUCK, body, load, plan, unit

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"


def measures(data, entry, rows, key, steps):
    names = [str(n) for n in data["names"]]
    eef = data["eef"][rows][:, :2]
    instructed = data["positions"][rows][:, names.index(body(entry["instructed"])), :2]
    distractor = data["positions"][rows][:, names.index(body(entry["distractor"])), :2]
    move = plan(data[key][rows], steps)[..., :2]
    axis = unit(instructed - distractor)[:, None, :]
    lateral = (move * axis).sum(-1)
    margin = (unit(move) * unit(instructed - eef)[:, None, :]).sum(-1) - (unit(move) * unit(distractor - eef)[:, None, :]).sum(-1)
    return lateral, margin


def table(tasks, steps, phase):
    out = {}
    for stem, entry, data in tasks:
        if entry["suite"] != "libero_cf_object":
            continue
        rows = data["phase"] == phase
        if not rows.any():
            continue
        base = measures(data, entry, rows, "raw/baseline", steps)
        for key in data.files:
            if key.startswith("raw/") and key.endswith("-step"):
                lateral, margin = measures(data, entry, rows, key, steps)
                per_state = (lateral - base[0]).mean(1)
                out.setdefault(key[4:], {})[stem[-2:]] = {
                    "lateral": float(per_state.mean()),
                    "z": float(per_state.mean() / (per_state.std(ddof=1) / np.sqrt(len(per_state)) + 1e-12)),
                    "margin": float((margin - base[1]).mean()),
                    "toward": float(((lateral - base[0]) > 0).mean()),
                }
        out.setdefault("baseline", {})[stem[-2:]] = {"lateral": float(base[0].mean()), "z": float("nan"),
                                                     "margin": float(base[1].mean()), "toward": float("nan")}
    return out


def show(result, field, title, fmt):
    cells = sorted({t for row in result.values() for t in row})
    print(f"\n**{title}**\n")
    print("| Method | all | responsive | stuck | " + " | ".join(cells) + " |")
    print("|---|---|---|---|" + "---|" * len(cells))
    for name, row in sorted(result.items()):
        stuck = [row[t][field] for t in cells if f"{int(t) + 1:02d}" in STUCK and t in row]
        free = [row[t][field] for t in cells if f"{int(t) + 1:02d}" not in STUCK and t in row]
        values = [row[t][field] for t in cells if t in row]
        print(f"| {name} | {format(np.mean(values), fmt)} | {format(np.mean(free), fmt)} | {format(np.mean(stuck), fmt)} | " +
              " | ".join(format(row[t][field], fmt) if t in row else "-" for t in cells) + " |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default=str(HERE / "chunks"))
    parser.add_argument("--json", default=str(HERE / "explore.json"))
    args = parser.parse_args()
    tasks = load(args.chunks)
    dump = {}
    for phase in (0, 20):
        for steps in (5, 10):
            result = table(tasks, steps, phase)
            if not result:
                continue
            dump[f"phase{phase}_steps{steps}"] = result
            label = f"{steps}-step plan, phase +{phase}"
            show(result, "lateral", f"Lateral shift from the distractor toward the instructed object, {label} "
                 "(planned xy displacement projected on the distractor-to-instructed axis, minus the unguided sample; "
                 "raw action units; the baseline row is the unguided value)", "+.3f")
            show(result, "z", f"Lateral shift over its standard error across states, {label}", "+.1f")
            show(result, "margin", f"Direction margin gain, {label} (cosine to the instructed object minus cosine to the "
                 "distractor, xy, minus the unguided sample)", "+.3f")
            show(result, "toward", f"Share of samples shifted toward the instructed object, {label}", ".2f")
    pathlib.Path(args.json).write_text(json.dumps(dump, indent=1))


if __name__ == "__main__":
    main()
