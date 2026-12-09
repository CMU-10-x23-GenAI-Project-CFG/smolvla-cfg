import hashlib
import json
import pathlib
import re

HERE = pathlib.Path(__file__).parent
BENCH = HERE.parent.parent / "third_party" / "libero-cf" / "libero" / "libero"
SPOTS = {"A": (0.05, -0.10), "B": (-0.12, -0.24)}
OOV = "stapler"
GENERIC = "pick up the object and place it in the basket"
BOWLS = ["akita_black_bowl_1", "akita_black_bowl_2"]
RELATIONS = {"on the cookie box": "cookies_1", "next to the ramekin": "next_to_ramekin",
             "next to the plate": "next_to_plate", "on the wooden cabinet": "top_side"}


def name(token):
    return re.sub(r"_\d+$", "", token).replace("_", " ")


def prompt_of(path):
    return re.sub(r"^\d+-|\.bddl$", "", pathlib.Path(path).name).replace("_", " ")


def instruction(obj):
    return f"pick up the {obj} and place it in the basket"


def negation(instructed, distractor):
    return f"{instruction(instructed)}, do not pick up the {distractor}"


def md5(suite, stem):
    return hashlib.md5((BENCH / "init_files" / suite / f"{stem}.pruned_init").read_bytes()).hexdigest()


def spot_of(xy):
    label = min(SPOTS, key=lambda s: (xy[0] - SPOTS[s][0]) ** 2 + (xy[1] - SPOTS[s][1]) ** 2)
    gap = ((xy[0] - SPOTS[label][0]) ** 2 + (xy[1] - SPOTS[label][1]) ** 2) ** 0.5
    return label if gap < 0.03 else None


def layout(text):
    centre = {}
    for region, ranges in re.findall(r"\((\w+)\s*\(:target floor\)\s*\(:ranges \(\s*\(([^)]*)\)", text):
        x0, y0, x1, y1 = map(float, ranges.split())
        centre[region] = ((x0 + x1) / 2, (y0 + y1) / 2)
    init = re.search(r"\(:init(.*?)\(:goal", text, re.S).group(1)
    return {name(obj): centre[region] for obj, region in re.findall(r"\(On (\w+) floor_(\w+)\)", init)
            if obj != "basket_1"}


def object_tables():
    standard = {}
    for path in sorted((BENCH / "bddl_files" / "libero_object").glob("*.bddl")):
        target = prompt_of(path)[len("pick up the "):-len(" and place it in the basket")]
        standard[target] = (path, layout(path.read_text()))
    objects = sorted(standard)
    spot = {o: spot_of(standard[o][1][o]) for o in objects}
    assert sorted(spot.values()) == ["A"] * 5 + ["B"] * 5, spot
    return standard, objects, spot


def scene_entry(suite, path, target, objects, spot):
    scene = layout(path.read_text())
    assert spot_of(scene[target]) == spot[target], (path.name, target)
    absent = [o for o in objects if o not in scene]
    same = [o for o in absent if spot[o] == spot[target]]
    other = [o for o in absent if spot[o] != spot[target]]
    assert len(same) >= 2 and len(other) >= 2, (path.name, same, other)
    return {
        "suite": suite,
        "scene_target": target,
        "scene_prompt": instruction(target),
        "target_spot": spot[target],
        "objects": {o: spot_of(xy) for o, xy in scene.items()},
        "positions": {o: [round(v, 4) for v in xy] for o, xy in scene.items()},
        "absent_same": same,
        "absent_other": other,
        "spot_mates": [o for o in objects if spot[o] == spot[target]],
    }


def spatial_instructed(prompt, init):
    if "bowl" not in prompt:
        return "cookies_1" if "cookie box" in prompt else "glazed_rim_porcelain_ramekin_1"
    relation = re.search(r"bowl (.*?) and place", prompt).group(1)
    where = {b: re.search(rf"\((?:On|In) {b} (\S+)\)", init).group(1) for b in BOWLS}
    match = [b for b in BOWLS if RELATIONS[relation] in where[b]]
    assert len(match) == 1, (prompt, where)
    return match[0]


def main():
    standard, objects, spot = object_tables()
    tasks, prompts, matrix = {}, {}, []
    by_md5 = {md5("libero_object", path.stem): target for target, (path, _) in standard.items()}

    conditions = json.loads((BENCH / "conditions" / "libero_cf_object.json").read_text())
    for task_id, (key, conds) in enumerate(sorted(conditions.items())):
        path = BENCH / "bddl_files" / key
        prompt = prompt_of(path)
        instructed, distractor = (name(c.split()[1]) for c in conds)
        assert prompt == instruction(instructed)
        assert by_md5[md5("libero_cf_object", path.stem)] == distractor, key
        entry = scene_entry("libero_cf_object", path, distractor, objects, spot)
        entry.update(task_id=task_id, prompt=prompt, instructed=instructed, distractor=distractor)
        entry["nulls"] = {
            "negative": instruction(distractor),
            "generic": GENERIC,
            "absentsame1": instruction(entry["absent_same"][0]),
            "absentsame2": instruction(entry["absent_same"][1]),
            "absentother1": instruction(entry["absent_other"][0]),
            "absentother2": instruction(entry["absent_other"][1]),
            "oov": instruction(OOV),
        }
        tasks[key[:-len(".bddl")]] = entry
        for null, text in entry["nulls"].items():
            if null not in ("negative", "generic"):
                prompts.setdefault(null, {})[prompt] = text
        prompts.setdefault("negation", {})[prompt] = negation(instructed, distractor)
        for obj in entry["objects"]:
            if obj != distractor:
                matrix.append({"task_key": key[:-len(".bddl")], "task_id": task_id, "object": obj,
                               "prompt": instruction(obj), "negative": instruction(distractor),
                               "object_spot": spot[obj], "target_spot": spot[distractor],
                               "existing": obj == instructed})

    for task_id, target in enumerate(_suite_order("libero_object", objects)):
        path = standard[target][0]
        entry = scene_entry("libero_object", path, target, objects, spot)
        entry.update(task_id=task_id, prompt=instruction(target), instructed=target, distractor=None)
        entry["nulls"] = {"generic": GENERIC}
        tasks[f"libero_object/{path.stem}"] = entry
        for kind, pool in (("swapsame", entry["absent_same"]), ("swapother", entry["absent_other"])):
            for i in (1, 2):
                prompts.setdefault(f"{kind}{i}", {})[instruction(target)] = instruction(pool[i - 1])

    spatial_md5 = {md5("libero_spatial", p.stem): prompt_of(p)
                   for p in sorted((BENCH / "bddl_files" / "libero_spatial").glob("*.bddl"))}
    spatial = json.loads((BENCH / "conditions" / "libero_cf_spatial.json").read_text())
    for task_id, key in enumerate(sorted(spatial)):
        path = BENCH / "bddl_files" / key
        text = path.read_text()
        prompt = prompt_of(path)
        init = re.search(r"\(:init(.*?)\(:goal", text, re.S).group(1)
        instructed = spatial_instructed(prompt, init)
        goal = re.search(r"\(:goal\s*\(And \(On (\S+) plate_1\)", text).group(1)
        trained_prompt = spatial_md5[md5("libero_cf_spatial", path.stem)]
        tasks[key[:-len(".bddl")]] = {
            "suite": "libero_cf_spatial", "task_id": task_id, "prompt": prompt,
            "instructed_body": instructed, "trained_body": goal if goal != instructed else None,
            "scene_prompt": trained_prompt,
            "nulls": {"negative": trained_prompt, "generic": "pick up the object and place it on the plate"},
        }
    for task_id, prompt in enumerate(_suite_order("libero_spatial", None)):
        stem = prompt.replace(" ", "_")
        tasks[f"libero_spatial/{stem}"] = {
            "suite": "libero_spatial", "task_id": task_id, "prompt": prompt, "scene_prompt": prompt,
            "nulls": {"generic": "pick up the object and place it on the plate"},
        }

    assert len(matrix) == 50 and sum(m["existing"] for m in matrix) == 10
    out = {
        "spots": SPOTS,
        "trained_spot": spot,
        "oov": OOV,
        "prompts": prompts,
        "tasks": tasks,
        "matrix": matrix,
        "candidates": {
            "libero_object": [instruction(o) for o in objects],
            "libero_spatial": sorted(spatial_md5.values()),
        },
    }
    (HERE / "controls_v2.json").write_text(json.dumps(out, indent=1) + "\n")


def _suite_order(suite, objects):
    text = (BENCH / "benchmark" / "libero_suite_task_map.py").read_text()
    block = re.search(rf'"{suite}": \[(.*?)\]', text, re.S).group(1)
    stems = re.findall(r'"([^"]+)"', block)
    if objects is None:
        return [s.replace("_", " ") for s in stems]
    order = [s[len("pick_up_the_"):-len("_and_place_it_in_the_basket")].replace("_", " ") for s in stems]
    assert sorted(order) == objects, order
    return order


if __name__ == "__main__":
    main()
