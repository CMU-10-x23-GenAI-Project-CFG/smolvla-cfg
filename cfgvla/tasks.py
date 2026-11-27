"""Task metadata for LIBERO / LIBERO-CF: instructed object, distractor, scene objects and negative prompts.

Pure Python (3.8+), no simulator imports, so the evaluator, both policy servers and the analysis scripts share it.

Every LIBERO-CF scene is an exact copy of a LIBERO training scene: its `.pruned_init` file is byte-identical to the
source task's. We use that to recover, for each CF task, the instruction the scene was trained with (DeLock's negative)
and the object that instruction names (the *distractor*).
"""

import hashlib
import json
import pathlib
import re
from typing import Dict, List, Optional

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH = ROOT / "third_party/libero-cf/libero/libero"

SOURCE_SUITE = {
    "libero_cf_object": "libero_object",
    "libero_cf_spatial": "libero_spatial",
    "libero_object": "libero_object",
    "libero_spatial": "libero_spatial",
}

# Receptacles and fixtures are never "objects" a policy is asked to pick.
RECEPTACLES = {"basket", "plate", "wooden_cabinet", "flat_stove", "wine_rack", "floor", "table"}

# Natural-language name of every pickable object category we may need.
NOUN = {
    "alphabet_soup": "alphabet soup",
    "bbq_sauce": "bbq sauce",
    "butter": "butter",
    "chocolate_pudding": "chocolate pudding",
    "cream_cheese": "cream cheese",
    "ketchup": "ketchup",
    "milk": "milk",
    "orange_juice": "orange juice",
    "salad_dressing": "salad dressing",
    "tomato_sauce": "tomato sauce",
    "akita_black_bowl": "black bowl",
    "cookies": "cookie box",
    "glazed_rim_porcelain_ramekin": "ramekin",
}
OBJECT_SUITE_VOCAB = [
    "alphabet_soup", "bbq_sauce", "butter", "chocolate_pudding", "cream_cheese",
    "ketchup", "milk", "orange_juice", "salad_dressing", "tomato_sauce",
]
GENERIC_NOUN = "bottle"


def language_from_filename(bddl_name: str) -> str:
    """LIBERO derives task.language from the BDDL filename (minus an 'NN-' CF prefix)."""
    stem = pathlib.Path(bddl_name).stem
    stem = re.sub(r"^\d+-", "", stem)
    return stem.replace("_", " ")


def parse_bddl(path: pathlib.Path) -> Dict:
    text = path.read_text()
    objects_block = re.search(r"\(:objects(.*?)\)\s*\n\s*\(:", text, re.S)
    objects = []
    if objects_block:
        for line in objects_block.group(1).strip().splitlines():
            line = line.strip()
            if " - " in line:
                names, cat = line.split(" - ")
                for name in names.split():
                    objects.append((name.strip(), cat.strip()))
    goal = re.search(r"\(:goal\s*\(And\s*\((\w+)\s+(\w+)\s+(\w+)\)", text, re.S | re.I)
    goal_pred = goal_obj = goal_target = None
    if goal:
        goal_pred, goal_obj, goal_target = goal.group(1).lower(), goal.group(2), goal.group(3)
    return {"objects": objects, "goal": (goal_pred, goal_obj, goal_target)}


def _md5(path: pathlib.Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _category(instance: str) -> str:
    return re.sub(r"_\d+$", "", instance)


def _receptacle_phrase(language: str) -> str:
    # "pick up the X and place it in the basket" -> "and place it in the basket"
    m = re.search(r" and place it .*$", language)
    return m.group(0) if m else ""


def with_object(language: str, noun: str) -> str:
    """Instruction of the same form as `language`, asking for `noun` instead."""
    return f"pick up the {noun}{_receptacle_phrase(language)}"


def resolve_instructed(language: str, info: Dict, distractor: Optional[str]) -> str:
    """The object the instruction asks for.

    LIBERO-CF keeps the source scene's BDDL :goal, so for libero_cf_spatial the goal names the trained bowl, not the
    instructed object. We match the instruction's object noun against the scene instead. For "black bowl ..." in a
    CF scene the instructed bowl is the one the scene was *not* trained on.
    """
    goal_obj = info["goal"][1]
    m = re.match(r"pick up the (.*?) and place it", language)
    phrase = m.group(1) if m else ""
    candidates = [n for n, c in info["objects"] if c not in RECEPTACLES and phrase.startswith(NOUN.get(c, "#"))]
    if not candidates:
        return goal_obj
    if goal_obj in candidates and (distractor is None or distractor == goal_obj and len(candidates) == 1):
        return goal_obj
    non_trained = [n for n in candidates if n != distractor]
    return (non_trained or candidates)[0]


def task_order(suite: str) -> List[str]:
    """BDDL stems in LIBERO's benchmark order (libero_suite_task_map.py; not alphabetical for libero_object)."""
    scope: Dict = {}
    exec((BENCH / "benchmark/libero_suite_task_map.py").read_text(), scope)
    return list(scope["libero_task_map"][suite])


def build_suite(suite: str) -> List[Dict]:
    """One record per task, in LIBERO benchmark order."""
    src_suite = SOURCE_SUITE[suite]
    src_by_hash = {}
    for f in sorted((BENCH / "init_files" / src_suite).glob("*.pruned_init")):
        src_by_hash[_md5(f)] = f.name.replace(".pruned_init", ".bddl")
    tasks = []
    for name in task_order(suite):
        bddl = BENCH / "bddl_files" / suite / (name + ".bddl")
        info = parse_bddl(bddl)
        language = language_from_filename(bddl.name)
        init = BENCH / "init_files" / suite / bddl.name.replace(".bddl", ".pruned_init")
        src_bddl = src_by_hash.get(_md5(init)) if init.exists() else None
        src_info = parse_bddl(BENCH / "bddl_files" / src_suite / src_bddl) if src_bddl else None
        distractor = src_info["goal"][1] if src_info else None
        instructed = resolve_instructed(language, info, distractor)
        train_instruction = language_from_filename(src_bddl) if src_bddl else None
        pickable = [n for n, c in info["objects"] if c not in RECEPTACLES]
        others = [n for n in pickable if n not in (instructed, distractor)]
        scene_cats = {_category(n) for n in pickable}
        absent_pool = [c for c in OBJECT_SUITE_VOCAB if c not in scene_cats]
        # deterministic choices: first other object in BDDL order; first absent object in vocab order
        taken = {NOUN[_category(instructed)], NOUN[_category(distractor)] if distractor else None}
        distinct = [n for n in others if NOUN[_category(n)] not in taken]
        other = (distinct or others or [None])[0]
        absent = absent_pool[0] if absent_pool else None
        negatives = {
            "empty": "",
            "train": train_instruction,
            "generic": with_object(language, GENERIC_NOUN),
            "other": with_object(language, NOUN[_category(other)]) if other else None,
            "absent": with_object(language, NOUN[absent]) if absent else None,
        }
        tasks.append({
            "suite": suite,
            "task_id": len(tasks),
            "bddl": f"{suite}/{bddl.name}",
            "language": language,
            "instructed": instructed,
            "distractor": distractor,
            "same_as_training": distractor == instructed,
            "source_bddl": f"{src_suite}/{src_bddl}" if src_bddl else None,
            "scene_objects": pickable,
            "goal": info["goal"],
            "negatives": negatives,
        })
    return tasks


_CACHE: Dict[str, List[Dict]] = {}


def suite_tasks(suite: str) -> List[Dict]:
    if suite not in _CACHE:
        _CACHE[suite] = build_suite(suite)
    return _CACHE[suite]


def task_by_language(suite: str, language: str) -> Optional[Dict]:
    for t in suite_tasks(suite):
        if t["language"] == language:
            return t
    return None


def negative_prompt(suite: str, task_id: int, kind: str) -> str:
    neg = suite_tasks(suite)[task_id]["negatives"][kind]
    if neg is None:
        raise KeyError(f"no '{kind}' negative for {suite} task {task_id}")
    return neg


if __name__ == "__main__":
    import sys

    for s in sys.argv[1:] or ["libero_cf_object", "libero_cf_spatial", "libero_object"]:
        print(json.dumps(suite_tasks(s), indent=1))
