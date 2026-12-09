import argparse
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
ROOT = HERE.parents[1]
V2 = json.loads((ROOT / "policy_server/pi05_cf/controls_v2.json").read_text())
B3 = {(p["task_id"], p["object"]): p for p in
      json.loads((ROOT / "analysis/pi05/b3_pairs.json").read_text())["pairs"]}
SPOTS = {k: np.array(v) for k, v in V2["spots"].items()}
SLOTS = {"A": SPOTS["A"], "B": SPOTS["B"], "S1": np.array([0.10, -0.20]), "S2": np.array([-0.20, -0.08]),
         "S3": np.array([0.15, 0.03]), "S4": np.array([-0.15, 0.06])}
TOP = 8


def patches(cover):
    flat = cover.reshape(len(cover), -1)
    peak = flat.max(axis=1, keepdims=True)
    return (flat >= np.minimum(0.25, 0.5 * peak)) & (peak > 0)


def share(maps, cover):
    top = np.argsort(-maps, axis=-1)[:, :TOP]
    mask = patches(cover)
    return float(np.take_along_axis(mask, top, axis=1).mean()), float(mask.mean())


def slot_of(xy):
    name = min(SLOTS, key=lambda s: np.linalg.norm(SLOTS[s] - xy))
    return name if np.linalg.norm(SLOTS[name] - xy) < 0.04 else "free"


def spearman(x, y):
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    a, b = rank(np.asarray(x)), rank(np.asarray(y))
    for values, ranks in ((np.asarray(x), a), (np.asarray(y), b)):
        for value in np.unique(values):
            ranks[values == value] = ranks[values == value].mean()
    return float(np.corrcoef(a, b)[0, 1])


def load(folder):
    rows = []
    for path in sorted(pathlib.Path(folder).glob("*.npz")):
        data = np.load(path)
        columns = [str(c) for c in data["columns"]]
        for o, obj in enumerate(str(n) for n in data["objects"]):
            xy = data["positions"][:, o, :2].mean(0)
            spot = SPOTS[V2["trained_spot"][obj]]
            row = {"task_id": int(data["task_id"]), "tag": str(data["tag"]), "object": obj, "xy": xy, "slot": slot_of(xy),
                   "distance": float(np.linalg.norm(xy - spot)), "group": V2["trained_spot"][obj]}
            for c, column in enumerate(columns):
                row[column], row["chance"] = share(data["binding"][:, o, c], data["patches"][:, o])
            rows.append(row)
    return rows, columns


def two_way(cells):
    objects = sorted({o for o, _ in cells})
    slots = sorted({s for _, s in cells})
    grid = np.array([[cells[(o, s)] for s in slots] for o in objects])
    grand = grid.mean()
    by_object = len(slots) * ((grid.mean(1) - grand) ** 2).sum()
    by_slot = len(objects) * ((grid.mean(0) - grand) ** 2).sum()
    total = ((grid - grand) ** 2).sum()
    return by_object / total, by_slot / total, 1 - (by_object + by_slot) / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(HERE / "bind"))
    parser.add_argument("--column", default="K|all")
    args = parser.parse_args()
    rows, columns = load(args.root)
    plain = [r for r in rows if r["tag"] == "plain"]
    key = args.column
    print(f"### D3: binding of the instructed name to the object's patches ({key}, top-{TOP} patches)\n")
    print("Share of the top patches of the binding map (instructed prompt vs generic) that lie on the named object, "
          "10 start states per scene. Chance is the object's share of the 256 base-camera patches, about 1%.\n")
    order = ["A", "B", "S1", "S2", "S3", "S4"]
    objects = sorted({r["object"] for r in plain}, key=lambda o: -np.mean([r[key] for r in plain if r["object"] == o]))
    print("**Plain CF scenes: object by position (%)**\n")
    print("| Object | trained spot | " + " | ".join(order) + " | mean off-spot |")
    print("|---|---|" + "---|" * (len(order) + 1))
    cells = {}
    for obj in objects:
        line = []
        for slot in order:
            hit = [r[key] for r in plain if r["object"] == obj and r["slot"] == slot]
            line.append(f"{100 * np.mean(hit):.1f}" if hit else "-")
            if hit and slot.startswith("S"):
                cells[(obj, slot)] = float(np.mean(hit))
        off = [cells[(obj, s)] for s in order if (obj, s) in cells]
        print(f"| {obj} | {V2['trained_spot'][obj]} | " + " | ".join(line) + f" | {100 * np.mean(off):.1f} |")
    if len(cells) == 40:
        by_object, by_slot, rest = two_way(cells)
        print(f"\n- variance of the 40 off-spot cells: object {100 * by_object:.0f}%, position {100 * by_slot:.0f}%, "
              f"remainder {100 * rest:.0f}%")
    pairs = [r for r in plain if r["slot"].startswith("S") and (r["task_id"], r["object"]) in B3]
    if pairs:
        reach = [B3[(r["task_id"], r["object"])]["guided"] for r in pairs]
        print(f"- over {len(pairs)} off-spot pairs with rollouts (section 29): " + "; ".join(
            f"rho({c}, guided reach) = {spearman([r[c] for r in pairs], reach):+.2f}" for c in columns))
        print(f"- rho(distance from own spot, binding {key}) = {spearman([r['distance'] for r in pairs], [r[key] for r in pairs]):+.2f}; "
              f"rho(distance, guided reach) = {spearman([r['distance'] for r in pairs], reach):+.2f}")
        for group in "AB":
            part = [r for r in pairs if r["group"] == group]
            print(f"- spot-{group} objects: mean binding {100 * np.mean([r[key] for r in part]):.1f}%, "
                  f"guided reach {sum(B3[(r['task_id'], r['object'])]['guided'] for r in part)}/{20 * len(part)}")
    sweeps = sorted({r["tag"].rsplit("_sweep_", 1)[0] for r in rows if "_sweep_" in r["tag"]})
    if sweeps:
        print("\n**Distance sweep: binding of the moved object (%)**\n")
        distances = sorted({r["tag"].rsplit("_d", 1)[1] for r in rows if "_sweep_" in r["tag"]})
        print("| Object | " + " | ".join(f"{int(d) / 100:.2f} m" for d in distances) + " |")
        print("|---|" + "---|" * len(distances))
        for name in sweeps:
            obj = name.replace("_", " ")
            line = [[r[key] for r in rows if r["tag"] == f"{name}_sweep_d{d}" and r["object"] == obj] for d in distances]
            print(f"| {obj} | " + " | ".join(f"{100 * v[0]:.1f}" if v else "-" for v in line) + " |")
    swaps = sorted({(r["task_id"], r["tag"]) for r in rows if r["tag"].startswith("swap_")})
    if swaps:
        print("\n**Swaps: binding before and after the exchange (%)**\n")
        print("| Scene | Object | position before | binding before | position after | binding after |")
        print("|---|---|---|---|---|---|")
        for task_id, tag in swaps:
            for r in rows:
                if r["task_id"] != task_id or r["tag"] != tag or r["object"].replace(" ", "_") not in tag:
                    continue
                before = next(p for p in plain if p["task_id"] == task_id and p["object"] == r["object"])
                if before["slot"] == r["slot"]:
                    continue
                print(f"| {task_id + 1:02d} | {r['object']} | {before['slot']} ({before['distance']:.2f} m) | "
                      f"{100 * before[key]:.1f} | {r['slot']} ({r['distance']:.2f} m) | {100 * r[key]:.1f} |")


if __name__ == "__main__":
    main()
