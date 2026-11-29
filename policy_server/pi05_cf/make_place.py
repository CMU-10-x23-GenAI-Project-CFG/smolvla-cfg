import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
V2 = json.loads((HERE / "controls_v2.json").read_text())
SPOTS = {k: np.array(v) for k, v in V2["spots"].items()}
BASKET = np.array([0.015, 0.252])
TOWARD = {"A": np.array([-0.07, 0.12]), "B": np.array([-0.03, 0.10])}
DISTANCES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
SWEEP = ("cream cheese", "bbq sauce", "butter", "milk")
SWAPS = ((0, "milk", "butter"), (7, "tomato sauce", "orange juice"), (4, "cream cheese", "salad dressing"),
         (5, "bbq sauce", "orange juice"), (4, "milk", "alphabet soup"), (1, "butter", "orange juice"),
         (2, "tomato sauce", "cream cheese"))
CLEARANCE = 0.09


def body(obj):
    return obj.replace(" ", "_") + "_1"


def scene_of(task_id):
    return next(t for t in V2["tasks"].values() if t["suite"] == "libero_cf_object" and t["task_id"] == task_id)


def home_scene(obj):
    spot = SPOTS[V2["trained_spot"][obj]]
    for entry in V2["matrix"]:
        scene = V2["tasks"][entry["task_key"]]
        if entry["object"] == obj and np.allclose(scene["positions"][obj], spot, atol=0.03):
            return entry["task_id"], scene
    raise KeyError(obj)


def sweep():
    out = []
    for obj in SWEEP:
        group = V2["trained_spot"][obj]
        task_id, scene = home_scene(obj)
        start = np.array(scene["positions"][obj])
        direction = (TOWARD[group] - start) / np.linalg.norm(TOWARD[group] - start)
        others = [np.array(xy) for name, xy in scene["positions"].items() if name != obj] + [BASKET]
        for d in DISTANCES:
            xy = start + d * direction
            gap = min(float(np.linalg.norm(xy - o)) for o in others)
            assert gap >= CLEARANCE, (obj, d, gap)
            out.append({"tag": f"sweep_d{int(round(100 * d)):02d}", "kind": "sweep", "task_id": task_id, "object": obj,
                        "distance": d, "clearance": round(gap, 3), "place": {body(obj): [round(float(v), 4) for v in xy]},
                        "swap": []})
    return out


def swaps():
    out = []
    for task_id, first, second in SWAPS:
        scene = scene_of(task_id)
        assert first in scene["positions"] and second in scene["positions"], (task_id, first, second)
        for obj, other in ((first, second), (second, first)):
            spot = SPOTS[V2["trained_spot"][obj]]
            out.append({"tag": f"swap_{other.replace(' ', '_')}", "kind": "swap", "task_id": task_id, "object": obj,
                        "partner": other, "from": scene["positions"][obj], "to": scene["positions"][other],
                        "distance_before": round(float(np.linalg.norm(np.array(scene["positions"][obj]) - spot)), 3),
                        "distance": round(float(np.linalg.norm(np.array(scene["positions"][other]) - spot)), 3),
                        "place": {}, "swap": [[body(first), body(second)]]})
    return out


def main():
    cells = sweep() + swaps()
    (HERE / "place_v1.json").write_text(json.dumps({"cells": cells}, indent=1) + "\n")
    for cell in cells:
        print(cell["kind"], cell["task_id"] + 1, cell["object"], cell["tag"], cell.get("distance"), cell.get("clearance", ""))


if __name__ == "__main__":
    main()
