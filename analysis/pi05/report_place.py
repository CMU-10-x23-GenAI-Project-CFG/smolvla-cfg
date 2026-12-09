import argparse
import glob
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import load  # noqa: E402
import stats  # noqa: E402

RESULTS = HERE.parents[1] / "results"
SPEC = json.loads((HERE.parents[1] / "policy_server/pi05_cf/place_v1.json").read_text())["cells"]
B3 = {(p["task_id"], p["object"]): p for p in json.loads((HERE / "b3_pairs.json").read_text())["pairs"]}
CELL = re.compile(r"attempt_t(\d+)_(.+)@(.+)$")
CONFIGS = ("baseline", "negative-step_w2")


def episodes(root, config):
    out = {}
    for path in sorted(glob.glob(f"{RESULTS / root}/{config}/attempt_t*@*/rollouts/*/trajectories/rollout_*.json")):
        task, obj, tag = CELL.search(pathlib.Path(path).parents[3].name).groups()
        data = json.loads(pathlib.Path(path).read_text())
        scene = load.TASKS[data["task_key"]]
        role = {"instructed": load.body(obj.replace("_", " ")), "trained": load.body(scene["scene_target"])}
        live = (data.get("first_close") or {}).get("positions") or {}
        close = load.first_close(data["steps"], {name: np.array(xyz) for name, xyz in live.items()}, role)
        spot = load.SPOTS[load.V2["trained_spot"][obj.replace("_", " ")]]
        at_spot = close["eef"] is not None and float(np.linalg.norm(np.array(close["eef"][:2]) - spot)) < 0.06
        start = np.array(data["init_positions"][role["instructed"]][:2])
        out.setdefault((int(task), obj.replace("_", " "), tag), []).append({
            "episode": data["episode_index"], "reach": close["label"] == "instructed", "label": close["label"],
            "placed": bool(data["placements"].get(role["instructed"], False)),
            "empty_at_spot": close["label"] == "empty" and at_spot, "start": start})
    return out


def rate(records, field):
    k = sum(bool(r[field]) for r in records)
    return f"{k}/{len(records)}"


def half_point(distances, reaches, trials):
    for (d0, r0), (d1, r1) in zip(zip(distances, reaches), zip(distances[1:], reaches[1:])):
        if r0 >= trials / 2 > r1:
            return d0 + (d1 - d0) * (r0 - trials / 2) / max(r0 - r1, 1e-9)
    return None


def sweep(data):
    cells = [c for c in SPEC if c["kind"] == "sweep"]
    print("### D1: distance sweep\n")
    print("The instructed object is moved away from its trained spot along a free line; the spot stays empty. "
          "First grasps and placements of 20 trials.\n")
    print("| Object | Scene | Distance | Baseline reach | Guided reach | Guided placed | Guided: closed on nothing at the spot | "
          "Guided: other first grasp | Placement error |")
    print("|---|---|---|---|---|---|---|---|---|")
    curves = {}
    for cell in cells:
        key = (cell["task_id"], cell["object"], cell["tag"])
        base, guided = data["baseline"].get(key, []), data["negative-step_w2"].get(key, [])
        if not guided:
            continue
        target = np.array(next(iter(cell["place"].values())))
        error = max(float(np.linalg.norm(r["start"] - target)) for r in base + guided)
        other = sum(r["label"] in ("distractor", "other") for r in guided)
        curves.setdefault(cell["object"], []).append((cell["distance"], sum(r["reach"] for r in guided),
                                                      sum(r["reach"] for r in base), len(guided)))
        print(f"| {cell['object']} | {cell['task_id'] + 1:02d} | {cell['distance']:.2f} m | {rate(base, 'reach') if base else '-'} | "
              f"{rate(guided, 'reach')} | {rate(guided, 'placed')} | {rate(guided, 'empty_at_spot')} | {other}/{len(guided)} | "
              f"{error:.3f} m |")
    for obj, points in curves.items():
        points.sort()
        distances = [p[0] for p in points]
        for label, column in (("guided", 1), ("baseline", 2)):
            half = half_point(distances, [p[column] for p in points], points[0][3])
            print(f"- {obj}, {label}: reach {' '.join(str(p[column]) for p in points)} of {points[0][3]}; "
                  f"crosses 50% at {'%.2f m' % half if half is not None else 'no crossing in range'}; "
                  f"rho(distance, reach) = {stats.spearman(distances, [p[column] for p in points]):+.2f}")


def swaps(data):
    cells = [c for c in SPEC if c["kind"] == "swap"]
    print("\n### D2: object swaps\n")
    print("Two objects in one scene exchange positions. 'Own value' is the object's guided first-grasp count at its old "
          "position and 'occupant value' is what the other object had at the new position (section 29, of 20). "
          "Reading rule (registered): within 5 of the occupant value = position; within 5 of the own value = object.\n")
    print("| Scene | Object | Swapped with | Distance from own spot | Own value | Occupant value | Baseline now | Guided now | "
          "Guided placed | Reading |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for cell in cells:
        key = (cell["task_id"], cell["object"], cell["tag"])
        base, guided = data["baseline"].get(key, []), data["negative-step_w2"].get(key, [])
        if not guided:
            continue
        own = B3[(cell["task_id"], cell["object"])]["guided"]
        occupant = B3[(cell["task_id"], cell["partner"])]["guided"]
        now = sum(r["reach"] for r in guided) * 20 / len(guided)
        near_position, near_object = abs(now - occupant) <= 5, abs(now - own) <= 5
        reading = ("both" if near_position and near_object else "position" if near_position else
                   "object" if near_object else "neither")
        print(f"| {cell['task_id'] + 1:02d} | {cell['object']} | {cell['partner']} | {cell['distance_before']:.2f} -> "
              f"{cell['distance']:.2f} m | {own} | {occupant} | {rate(base, 'reach') if base else '-'} | {rate(guided, 'reach')} | "
              f"{rate(guided, 'placed')} | {reading} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="pi05_d_place")
    args = parser.parse_args()
    data = {config: episodes(args.root, config) for config in CONFIGS}
    sweep(data)
    swaps(data)


if __name__ == "__main__":
    main()
