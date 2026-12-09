import argparse
import json
import pathlib

import numpy as np

from probe_report import STUCK, V2, body, plan, unit

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
SPOTS = {k: np.array(v) for k, v in V2["spots"].items()}
STEPS = 10


def is_stuck(stem):
    return f"{int(stem.split('@')[0][-2:]) + 1:02d}" in STUCK


def distance(a, b):
    return float(np.linalg.norm((a - b).reshape(*a.shape[:2], -1), axis=-1).mean())


def models(root):
    print("### S: residual-stream steering and sparse autoencoders\n")
    log = root / "logs" / "verify.log"
    if log.exists():
        lines = [line for line in log.read_text().splitlines() if line.startswith("{")]
        if lines:
            check = json.loads(lines[-1])
            print(f"- **Layer-by-layer pass against the normal prefix pass:** relative error K {check['k']:.4f}, "
                  f"V {check['v']:.4f}; largest chunk difference {check['chunk_gap']:.4f} "
                  f"(largest chunk value {check['chunk_scale']:.2f}); {'passed' if check['passed'] else 'FAILED'}")
    for layer in (5, 11):
        path = root / f"sae_all{layer}.json"
        if path.exists():
            s = json.loads(path.read_text())
            print(f"- **Autoencoder, layer {layer}, token-averaged:** {s['frames']} frames from {s['episodes']} episodes; "
                  f"unexplained variance {s['unexplained']:.3f}; {s['alive']} live features, {s['general']} classed general "
                  f"({s['percent_general']}%; the paper reports 1.57% at layer 5)")
    path = root / "directions.json"
    if path.exists():
        summary = json.loads(path.read_text())
        for layer, s in summary.items():
            n = s["name_sensitive_features"]
            print(f"- **Names and spots, {layer}:** {n} features change with the object name; "
                  f"{s['spot_separating']} of them ({100 * s['spot_separating'] / max(n, 1):.0f}%) separate spot-A names from "
                  f"spot-B names better than 95% of random 5/5 splits (5% expected by chance); "
                  f"{s['sensitive_and_general']} of the {n} are classed general")
            gains = ", ".join(f"{obj} {gain:.3f}" for obj, gain in s["name_feature_gain"].items())
            print(f"  - activation gain of the top name feature per object: {gains}")


def steering(root):
    files = sorted((root / "steer").glob("*.npz"))
    if not files:
        return
    rows = {}
    for path in files:
        data = np.load(path)
        entry = V2["tasks"][str(data["task_key"])]
        names = [str(n) for n in data["names"]]
        eef = data["eef"][:, :2]
        instructed = data["positions"][:, names.index(body(entry["instructed"])), :2]
        distractor = data["positions"][:, names.index(body(entry["distractor"])), :2]
        spot = SPOTS[V2["trained_spot"][entry["instructed"]]][None]
        axis = unit(instructed - distractor)[:, None, :]
        to_object, to_spot = unit(instructed - eef)[:, None, :], unit(spot - eef)[:, None, :]
        swap = distance(data["norm/neg"], data["norm/x"])
        for key in data.files:
            if not key.startswith("raw/") or key[4:] in ("x", "generic", "neg"):
                continue
            name = key[4:]
            ref = "generic" if name.endswith("|generic") else "x"
            move = plan(data[key], STEPS)[..., :2] - plan(data[f"raw/{ref}"], STEPS)[..., :2]
            lateral = (move * axis).sum(-1).mean(1)
            rows.setdefault(name, {})[path.stem] = {
                "lateral": float(lateral.mean()),
                "z": float(lateral.mean() / (lateral.std(ddof=1) / np.sqrt(len(lateral)) + 1e-12)),
                "object": float((move * to_object).sum(-1).mean()), "spot": float((move * to_spot).sum(-1).mean()),
                "size": distance(data[f"norm/{name}"], data[f"norm/{ref}"]) / max(swap, 1e-9)}
    reference = rows["negative-step"]
    bar = np.mean([v["lateral"] for s, v in reference.items() if not is_stuck(s)])
    print(f"\n**Steering arms on CF start states** ({len(files)} tasks; {STEPS}-step plan in raw action units, relative to the "
          "unsteered sample from the same noise and prompt; `|instr` arms use the instructed prompt, `|generic` arms the "
          "generic prompt; size is the chunk change as a fraction of a prompt swap to the scene target)\n")
    print("| Arm | lateral shift, responsive | stuck | stuck tasks with z >= 2 | toward the object | toward its trained spot | "
          "size | gate |")
    print("|---|---|---|---|---|---|---|---|")
    passed = []
    for name in sorted(rows, key=lambda n: (n != "negative-step", n)):
        row = rows[name]
        free = [v for s, v in row.items() if not is_stuck(s)]
        stuck = [v for s, v in row.items() if is_stuck(s)]
        strong = sum(v["z"] >= 2 and v["lateral"] > 0 for v in stuck)
        size = np.mean([v["size"] for v in row.values()])
        lateral = np.mean([v["lateral"] for v in free])
        gate = (lateral >= bar or strong >= 3) and size <= 2 and name != "negative-step"
        if gate:
            passed.append(name)
        print(f"| {name} | {lateral:+.3f} | {np.mean([v['lateral'] for v in stuck]):+.3f} | {strong}/{len(stuck)} | "
              f"{np.mean([v['object'] for v in row.values()]):+.3f} | {np.mean([v['spot'] for v in row.values()]):+.3f} | "
              f"{size:.2f} | {'-' if name == 'negative-step' else 'PASS' if gate else 'fail'} |")
    print(f"\n- gate: {len(passed)} arm(s) qualify for rollouts" + (": " + ", ".join(passed) if passed else ""))
    generic = {n: r for n, r in rows.items() if n.endswith("|generic")}
    if generic:
        toward = sum(np.mean([v["object"] for v in r.values()]) > np.mean([v["spot"] for v in r.values()]) for r in generic.values())
        print(f"- generic-prompt arms that move the plan more toward the object than toward its trained spot: "
              f"{toward}/{len(generic)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(HERE / "resid"))
    args = parser.parse_args()
    root = pathlib.Path(args.root)
    models(root)
    steering(root)


if __name__ == "__main__":
    main()
