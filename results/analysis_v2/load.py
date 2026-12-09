import glob
import json
import pathlib
import re

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V2 = json.loads((ROOT / "policy_server/pi05_cf/controls_v2.json").read_text())
TASKS = V2["tasks"]
SPOTS = {k: np.array(v) for k, v in V2["spots"].items()}
POSITIONS = HERE / "init_positions.json"
EPISODE = re.compile(r"rollout_(.+)_(\d{3})_(success|failure)")
CELL = re.compile(r"attempt_t(\d+)(?:_(.+))?$")
RECEPTACLES = ("basket_1", "plate_1")
ON = 0.04
NEAR = 0.08
_positions = None


def body(obj):
    return obj.replace(" ", "_") + "_1"


def roles(task_key, instruct=None):
    entry = TASKS[task_key]
    if entry["suite"] == "libero_cf_spatial":
        return {"instructed": entry["instructed_body"], "trained": entry["trained_body"]}
    if entry["suite"] == "libero_spatial":
        return {"instructed": "akita_black_bowl_1", "trained": None}
    instructed = instruct or entry["instructed"]
    trained = entry["scene_target"] if entry["suite"] == "libero_cf_object" else None
    return {"instructed": body(instructed), "trained": body(trained) if trained else None}


def init_positions(task_key, episode):
    global _positions
    if _positions is None:
        _positions = json.loads(POSITIONS.read_text()) if POSITIONS.exists() else {}
    per_episode = _positions.get(task_key)
    if per_episode is not None and episode < len(per_episode):
        return {name: np.array(xy[:2]) for name, xy in per_episode[episode].items() if name not in RECEPTACLES}
    return {body(name): np.array(xy) for name, xy in TASKS[task_key].get("positions", {}).items()}


def spot_of(xy, radius=0.06):
    label = min(SPOTS, key=lambda s: np.linalg.norm(np.asarray(xy)[:2] - SPOTS[s]))
    return label if np.linalg.norm(np.asarray(xy)[:2] - SPOTS[label]) < radius else None


def first_close(steps, positions, role):
    closes = [s for s in steps if s["action"][6] > 0]
    if not closes:
        return {"label": "never closed", "object": None, "near": False, "gap": None, "spot": None, "t": None,
                "eef": None}
    eef = np.array(closes[0]["eef_pos"])
    out = {"t": closes[0]["timestep"], "eef": eef.tolist(), "spot": spot_of(eef), "object": None, "near": False,
           "gap": None, "label": "empty"}
    if positions:
        name = min(positions, key=lambda n: np.linalg.norm(positions[n][:2] - eef[:2]))
        gap = float(np.linalg.norm(positions[name][:2] - eef[:2]))
        out["gap"] = gap
        if gap < NEAR:
            out["object"], out["near"] = name, gap >= ON
            out["label"] = ("instructed" if name == role["instructed"] else
                            "distractor" if name == role["trained"] else "other")
    return out


def condition_flags(data, subject):
    for entry in data.get("per_condition", []):
        if entry["condition"].split()[1] == subject:
            return bool(entry["touched"]), bool(entry["success"])
    return None, None


def record(path, config, root):
    path = pathlib.Path(path)
    data = json.loads(path.read_text())
    stem, episode, result = EPISODE.match(path.name).groups()
    cell = CELL.search(path.parents[3].name)
    suite = path.parents[1].name.rsplit("-", 1)[0]
    task_key = data.get("task_key", f"{suite}/{stem}")
    instruct = data.get("instructed") or (cell.group(2).replace("_", " ") if cell.group(2) else None)
    role = roles(task_key, instruct)
    episode = int(data.get("episode_index", episode))
    out = {"root": str(root), "config": config, "suite": suite, "task": int(cell.group(1)), "task_key": task_key,
           "instructed": instruct or TASKS[task_key].get("instructed"), "episode": episode,
           "result": data["result"], "steps": len(data["steps"])}
    touched, placed = condition_flags(data, role["instructed"])
    trained_touched, trained_placed = condition_flags(data, role["trained"]) if role["trained"] else (None, None)
    placements = data.get("placements")
    if placements is not None:
        placed = bool(placements.get(role["instructed"], False))
        if role["trained"]:
            trained_placed = bool(placements.get(role["trained"], False))
    if "per_condition" not in data and placements is None:
        placed = data["result"] == "success"
    out.update(instructed_touched=touched, instructed_placed=placed, distractor_touched=trained_touched,
               distractor_placed=trained_placed, success=data["result"] == "success" if "per_condition" not in data else placed)
    out["first_close"] = first_close(data["steps"], init_positions(task_key, episode), role)
    if "first_close" in data:
        out["first_close_live"] = data["first_close"]
    out["reach"] = out["first_close"]["label"] == "instructed"
    out["grasp_any"] = out["first_close"]["label"] in ("instructed", "distractor", "other")
    out["empty_grasp"] = out["first_close"]["label"] in ("empty", "never closed")
    return out


def episodes(root, config):
    seen, out = set(), []
    pattern = f"{root}/{config}/attempt_t*/rollouts/*/trajectories/rollout_*.json"
    for path in sorted(glob.glob(pattern)):
        item = record(path, config, root)
        key = (item["task_key"], item["instructed"], item["episode"])
        if key not in seen:
            seen.add(key)
            out.append(item)
    return sorted(out, key=lambda r: (r["task"], str(r["instructed"]), r["episode"]))


def count(records, field):
    values = [r[field] for r in records if r[field] is not None]
    return sum(bool(v) for v in values), len(values)


def stratum(r):
    return r["task_key"], str(r["instructed"])


def strata(first, second, field):
    keys = sorted({stratum(r) for r in first} & {stratum(r) for r in second})
    tables = []
    for key in keys:
        a, n1 = count([r for r in first if stratum(r) == key], field)
        c, n2 = count([r for r in second if stratum(r) == key], field)
        tables.append((a, n1, c, n2))
    return tables


def matched(records, field):
    return {(r["task_key"], str(r["instructed"]), r["episode"]): r[field] for r in records if r[field] is not None}


def configs(root):
    return sorted(p.name for p in pathlib.Path(root).iterdir() if (p / "attempt_t00").exists() or
                  list(p.glob("attempt_t*")))
