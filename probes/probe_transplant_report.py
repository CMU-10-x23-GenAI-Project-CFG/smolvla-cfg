import argparse
import json
import pathlib

import numpy as np

from probe_report import STUCK, cosine, plan, unit

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
ROOT = HERE.parents[1]
V2 = json.loads((ROOT / "policy_server/pi05_cf/controls_v2.json").read_text())
FIDELITY = 0.25


def body(obj):
    return obj.replace(" ", "_") + "_1"


def is_stuck(stem):
    return f"{int(stem[-2:]) + 1:02d}" in STUCK


def report_bind(folder, k=8):
    files = sorted(pathlib.Path(folder).glob("*.npz"))
    if not files:
        return
    print(f"\n**T0: binding map precision@{k} on both checkpoints** (difference between the instructed prompt and the "
          "generic prompt at base-camera patches; each cell is instructed / distractor, as multiples of chance)\n")
    ratios, header = {}, None
    for path in files:
        data = np.load(path)
        entry = V2["tasks"][str(data["task_key"])]
        names = [str(n) for n in data["names"]]
        variants = [str(v) for v in data["variants"]]
        columns = [f"{v} {p}" for v in variants for p in ("K", "V")]
        if header is None:
            header = columns
            print("| Task | stuck | " + " | ".join(columns) + " |")
            print("|---|---|" + "---|" * len(columns))
        cells = []
        for v in range(len(variants)):
            for p in range(2):
                top = np.argsort(-data["binding"][:, v, p], axis=-1)[:, :k]
                pair = []
                for obj in (entry["instructed"], entry["distractor"]):
                    cover = data["patches"][:, names.index(body(obj))].reshape(len(top), -1)
                    peak = cover.max(axis=1, keepdims=True)
                    mask = (cover >= np.minimum(0.25, 0.5 * peak)) & (peak > 0)
                    pair.append(np.take_along_axis(mask, top, axis=1).mean() / max(mask.mean(), 1e-9))
                ratios.setdefault(columns[2 * v + p], {})[path.stem] = pair
                cells.append(f"{pair[0]:.1f} / {pair[1]:.1f}")
        print(f"| {path.stem[-2:]} | {'yes' if is_stuck(path.stem) else 'no'} | " + " | ".join(cells) + " |")
    for column, rows in ratios.items():
        stuck = [v[0] for s, v in rows.items() if is_stuck(s)]
        moving = [v[0] for s, v in rows.items() if not is_stuck(s)]
        print(f"- {column}: on the instructed object, stuck tasks {np.mean(stuck):.1f}x chance "
              f"({sum(v >= 2 for v in stuck)}/{len(stuck)} at 2x or more), moving tasks {np.mean(moving):.1f}x")
    for part in ("K", "V"):
        base = [v[0] for s, v in ratios[f"base state {part}"].items() if is_stuck(s)]
        tuned = [v[0] for s, v in ratios[f"libero {part}"].items() if is_stuck(s)]
        passed = np.mean(base) >= 2 and np.mean(base) > np.mean(tuned)
        print(f"- T0 gate, {part}: base {np.mean(base):.1f}x vs libero {np.mean(tuned):.1f}x in the stuck tasks -> "
              f"{'PASS' if passed else 'FAIL'}")


def report_fit(path):
    if not pathlib.Path(path).exists():
        return
    data = np.load(path)
    print("\n**T1: base-to-LIBERO maps at image tokens** (fitted on even episodes; R² on odd episodes for the orthogonal "
          "map with scale and means, for a ridge linear map, and for the base state used as is; K is fitted before RoPE)\n")
    columns = [(style, part) for style in ("state", "plain") for part in ("k", "v")]
    print("| Layer | " + " | ".join(f"{s} format {p.upper()}: orthogonal / linear / direct" for s, p in columns) + " |")
    print("|---|" + "---|" * len(columns))
    layers = data["state/k/errors"].shape[1]
    for layer in range(layers):
        cells = []
        for style, part in columns:
            mapped, direct, total, linear = data[f"{style}/{part}/errors"][:, layer]
            cells.append(f"{1 - mapped / total:.3f} / {1 - linear / total:.3f} / {1 - direct / total:.3f}")
        print(f"| {layer} | " + " | ".join(cells) + " |")


def distance(a, b):
    return float(np.linalg.norm((a - b).reshape(*a.shape[:2], -1), axis=-1).mean())


def fidelity(files, condition):
    rows = {}
    for path in files:
        data = np.load(path)
        if f"norm/{condition}/x" not in data.files:
            continue
        own = data[f"norm/{condition}/x"]
        for key in data.files:
            if key.startswith(f"norm/{condition}/") and not key.endswith("/x"):
                rows.setdefault(key.split("/", 2)[2], []).append(distance(data[key], own))
    return {name: float(np.mean(values)) for name, values in rows.items()}


def report_fidelity(files):
    tables = {c: fidelity(files, c) for c in ("own", "trained")}
    if not all(tables.values()):
        return {}
    print("\n**T2: map fidelity** (distance between the planned chunk with base K/V injected for the scene's own trained "
          "prompt and LIBERO's own chunk, same noise; normalised action units over 10 steps x 7 dims; `self` is the "
          "batch-noise floor, `alt` is a prompt swap to an other-spot object; an arm holds if it stays within "
          f"{int(100 * FIDELITY)}% of the prompt-swap distance in both columns)\n")
    print("| Arm | libero_object, own prompt | fraction of swap | CF scene, trained prompt | fraction of swap | holds |")
    print("|---|---|---|---|---|---|")
    holds = {}
    for name in sorted(tables["own"]):
        if name not in tables["trained"] or name.startswith("cfg:"):
            continue
        parts = [(tables[c][name], tables[c][name] / tables[c]["alt"]) for c in ("own", "trained")]
        holds[name] = all(f <= FIDELITY for _, f in parts)
        print(f"| {name} | {parts[0][0]:.3f} | {parts[0][1]:.2f} | {parts[1][0]:.3f} | {parts[1][1]:.2f} | "
              f"{'yes' if holds[name] else 'no'} |")
    return holds


def report_transplant(files, holds):
    cosines, laterals = {}, {}
    for path in files:
        data = np.load(path)
        if "raw/instr/x" not in data.files:
            continue
        entry = V2["tasks"][str(data["task_key"])]
        names = [str(n) for n in data["names"]]
        eef = data["eef/instr"]
        instructed = data["positions/instr"][:, names.index(body(entry["instructed"]))]
        distractor = data["positions/instr"][:, names.index(body(entry["distractor"]))]
        axis = unit((instructed - distractor)[:, :2])[:, None, :]
        base = data["raw/instr/x"]
        for key in data.files:
            if key.startswith("raw/instr/") and not key.endswith("/x"):
                name = key.split("/", 2)[2]
                gain = cosine(data[key], instructed - eef, 10) - cosine(base, instructed - eef, 10)
                shift = ((plan(data[key], 10)[..., :2] - plan(base, 10)[..., :2]) * axis).sum(-1)
                cosines.setdefault(name, {})[path.stem] = float(gain.mean())
                laterals.setdefault(name, {})[path.stem] = float(shift.mean())
    if not cosines:
        return
    print("\n**T3: transplant probe on CF start states, instructed prompt** (cosine gain toward the instructed object is "
          "the registered measure; lateral shift from the distractor toward the instructed object is exploratory; both "
          "are relative to LIBERO's own sample from the same noise)\n")
    print("| Arm | cosine gain, all | stuck | stuck tasks at 0.3 | lateral shift, moving | stuck | fidelity holds | gate |")
    print("|---|---|---|---|---|---|---|---|")
    passed = []
    for name in sorted(cosines):
        row, side = cosines[name], laterals[name]
        stuck = [v for s, v in row.items() if is_stuck(s)]
        count = sum(v >= 0.3 for v in stuck)
        gate = np.mean(list(row.values())) >= 0.2 or count >= 3
        held = holds.get(name.replace("cfg:", ""))
        if gate and name not in ("alt", "self"):
            passed.append((name, bool(held)))
        print(f"| {name} | {np.mean(list(row.values())):+.3f} | {np.mean(stuck):+.3f} | {count}/{len(stuck)} | "
              f"{np.mean([v for s, v in side.items() if not is_stuck(s)]):+.3f} | "
              f"{np.mean([v for s, v in side.items() if is_stuck(s)]):+.3f} | "
              f"{'-' if held is None else 'yes' if held else 'no'} | {'PASS' if gate else 'fail'} |")
    faithful = [name for name, held in passed if held]
    print(f"- T3 gate (controls `alt` and `self` excluded): {len(passed)} arm(s) pass, {len(faithful)} of them with "
          "fidelity" + (": " + ", ".join(faithful) if faithful else ""))


def report_prompt_dependence(files, arms):
    rows = {}
    for path in files:
        data = np.load(path)
        if "raw/instr/x" not in data.files or "raw/trained/x" not in data.files:
            continue
        entry = V2["tasks"][str(data["task_key"])]
        names = [str(n) for n in data["names"]]
        shared, first, second = np.intersect1d(data["index/instr"], data["index/trained"], return_indices=True)
        if not len(shared):
            continue
        eef = data["eef/instr"][first]
        positions = data["positions/instr"][first]
        targets = {"instructed": positions[:, names.index(body(entry["instructed"]))] - eef,
                   "scene target": positions[:, names.index(body(entry["distractor"]))] - eef}
        for arm in arms:
            keys = [f"raw/instr/{arm}", f"raw/trained/{arm}", f"norm/instr/{arm}", f"norm/trained/{arm}"]
            if not all(key in data.files for key in keys):
                continue
            row = rows.setdefault(arm, {"stuck": [], "moving": []})
            values = [float(cosine(data[keys[i]][[first, second][i]], targets[t], 10).mean())
                      for i in range(2) for t in ("instructed", "scene target")]
            values.append(distance(data[keys[2]][first], data[keys[3]][second]))
            row["stuck" if is_stuck(path.stem) else "moving"].append(values)
    if not rows:
        return
    print("\n**T3 control: does a transplant arm still follow the prompt?** (same CF start states and noise under the "
          "instructed prompt and under the scene's trained prompt; cosine of the 10-step plan to each object; the last "
          "column is the distance between the arm's two chunks, which for `x` is the size of the prompt's effect)\n")
    print("| Arm | Tasks | instructed prompt: cos to instructed | cos to scene target | trained prompt: cos to instructed | "
          "cos to scene target | distance between the two prompts |")
    print("|---|---|---|---|---|---|---|")
    for arm, groups in rows.items():
        for group, values in groups.items():
            if values:
                mean = np.mean(values, axis=0)
                print(f"| {arm} | {group} | {mean[0]:+.2f} | {mean[1]:+.2f} | {mean[2]:+.2f} | {mean[3]:+.2f} | {mean[4]:.2f} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(HERE / "transplant"))
    args = parser.parse_args()
    root = pathlib.Path(args.root)
    report_bind(root / "bind")
    report_fit(root / "maps.npz")
    files = sorted((root / "swap").glob("*.npz"))
    holds = report_fidelity(files)
    report_transplant(files, holds)
    report_prompt_dependence(files, ["x", "state|direct|image|all|KV", "state|direct|image|all|V", "plain|direct|image|all|KV",
                                     "state|mapped|image|all|KV", "state|linear|image|all|KV", "state|direct|image|12-17|KV",
                                     "state|direct|base|all|KV", "state|linear|base|all|KV"])


if __name__ == "__main__":
    main()
