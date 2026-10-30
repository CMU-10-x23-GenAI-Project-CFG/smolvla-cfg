"""Build per-task metadata for LIBERO-CF: which condition is the *instructed* one and which is the *default*.

Upstream main_cf.py ends an episode when ANY listed condition holds and its "success rate" counts that, so
placing the distractor counts as success. For our metrics we need, per task:

  instructed   condition whose subject is the object named in the instruction
  default      the behaviour the policy was trained on in this layout (BDDL :goal when it differs from the
               instruction, as in cf_spatial / cf_long; the single other condition in cf_object), else None
  others       every non-instructed condition

Stdlib only; run with any Python:
    python3 eval/cf_tasks.py            # writes configs/cf_tasks.json, prints unresolved tasks
"""

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
BENCH = REPO / "third_party/libero-cf/libero/libero"
SUITES = ["libero_cf_object", "libero_cf_spatial", "libero_cf_spatial_focused", "libero_cf_ood", "libero_cf_long"]

# object id (without _N suffix) -> phrases used for it in instructions
ALIASES = {
    "cookies": ["cookie box"],
    "glazed_rim_porcelain_ramekin": ["ramekin"],
    "akita_black_bowl": ["black bowl", "bowl"],
    "coke": ["coke can", "coke"],
    "white_yellow_mug": ["yellow and white mug"],
    "wooden_cabinet": ["wooden cabinet"],
    "flat_stove": ["stove"],
}
# instruction prefix before the object phrase, and words that end it
OBJECT_PHRASE = re.compile(r"^(?:pick up the|put the|open the middle drawer and put the) (.+?)(?= and (?:place|put|turn)| on | in | inside| next to | between |$)")
RELATION = re.compile(r"(on|next to|between) the (.+?)(?= and | on | in |$)")


def base(obj_id: str) -> str:
    return re.sub(r"_\d+$", "", obj_id)


def phrases(obj_id: str) -> list[str]:
    b = base(obj_id)
    return ALIASES.get(b, []) + [b.replace("_", " ")]


def subject(cond: str) -> str:
    return cond.split()[1]


def norm_pred(pred: str) -> str:
    return " ".join(pred.lower().split())


def parse_bddl(path: pathlib.Path) -> dict:
    text = " ".join(path.read_text().split())
    language = re.search(r"\(:language (.+?)\)", text).group(1)
    goal = re.findall(r"\((On|In) ([^\s()]+) ([^\s()]+)\)", text.split("(:goal", 1)[1])
    init = re.findall(r"\((On|In) ([^\s()]+) ([^\s()]+)\)", text.split("(:init", 1)[1].split("(:goal", 1)[0])
    return {
        "language": language,
        "goal": [norm_pred(" ".join(g)) for g in goal],
        "init": {obj: (pred.lower(), target) for pred, obj, target in init},
    }


def resolve(instruction: str, conds: list[str], bddl: dict) -> tuple[str | None, str]:
    m = OBJECT_PHRASE.match(instruction)
    if not m:
        return None, "no object phrase"
    obj_phrase = m.group(1)
    rest = instruction[m.end():]
    matches = [c for c in conds if any(obj_phrase == p or obj_phrase.endswith(" " + p) for p in phrases(subject(c)))]
    matches = list(dict.fromkeys(matches))
    if len({subject(c) for c in matches}) == 1:
        return matches[0], "name"
    if len(matches) > 1:
        # e.g. two black bowls: pick the one whose initial placement matches the spatial relation
        rel = RELATION.match(rest.strip())
        if rel:
            prep, rel_words = rel.groups()
            hits = []
            for c in matches:
                pred, target = bddl["init"].get(subject(c), ("", ""))
                if prep == "on" and pred != "on":  # "on the cabinet" is not "in the cabinet's drawer"
                    continue
                if rel_words in target.replace("_", " ") or any(
                    rel_words in phrases(obj) and base(obj) in target for obj in bddl["init"]
                ):
                    hits.append(c)
            if len(hits) == 1:
                return hits[0], "relation"
        return None, f"ambiguous: {[subject(c) for c in matches]}"
    return None, "no match"


def build() -> dict:
    out = {}
    for suite in SUITES:
        conds_db = json.loads((BENCH / "conditions" / f"{suite}.json").read_text())
        for key, conds in conds_db.items():
            bddl = parse_bddl(BENCH / "bddl_files" / key)
            instruction = pathlib.Path(key).stem[3:].replace("_", " ")
            instructed, how = resolve(instruction, conds, bddl)
            others = [c for c in dict.fromkeys(conds) if c != instructed]
            goal_in_conds = [c for c in others if norm_pred(c) in bddl["goal"]]
            if goal_in_conds:
                default = goal_in_conds[0]
            elif instructed is not None and len(others) == 1:
                default = others[0]
            else:
                default = None
            out[key] = {
                "suite": suite,
                "task_id": int(pathlib.Path(key).stem[:2]) - 1,
                "instruction": instruction,
                "bddl_language": bddl["language"],
                "conditions": conds,
                "instructed": instructed,
                "default": default,
                "others": others,
                "resolved_by": how,
            }
    return out


def main():
    tasks = build()
    path = REPO / "configs" / "cf_tasks.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(tasks, indent=2) + "\n")
    print(f"wrote {path} ({len(tasks)} tasks)")
    for key, t in tasks.items():
        if t["instructed"] is None or t["default"] is None:
            print(f"  {key}: instructed={t['instructed']} default={t['default']} ({t['resolved_by']})")


if __name__ == "__main__":
    main()
