import json
import pathlib
import re

HERE = pathlib.Path(__file__).parent
BENCH = HERE.parent.parent / "third_party" / "libero-cf" / "libero" / "libero"


def name(token):
    return re.sub(r"_\d+$", "", token).replace("_", " ")


def prompt_of(bddl):
    return re.sub(r"^\d+-|\.bddl$", "", bddl.name).replace("_", " ")


def training_instruction(obj):
    return f"pick up the {obj} and place it in the basket"


def main():
    conditions = json.loads((BENCH / "conditions" / "libero_cf_object.json").read_text())
    trained = {prompt_of(p) for p in (BENCH / "bddl_files" / "libero_object").glob("*.bddl")}
    objects = sorted(p[len("pick up the "):-len(" and place it in the basket")] for p in trained)
    controls = {}
    for key in sorted(conditions):
        prompt = prompt_of(pathlib.Path(key))
        bddl = (BENCH / "bddl_files" / key).read_text()
        block = re.search(r"\(:objects(.*?)\)", bddl, re.S).group(1)
        scene = {name(line.split("-")[0].strip()) for line in block.strip().splitlines()}
        absent = [o for o in objects if o not in scene]
        controls[prompt] = {"absent": training_instruction(absent[0]), "absent_object": absent[0],
                            "absent_candidates": absent}
    (HERE / "controls_absent.json").write_text(json.dumps(controls, indent=1) + "\n")


if __name__ == "__main__":
    main()
