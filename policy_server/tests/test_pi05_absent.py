import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).parents[2]
BENCH = ROOT / "third_party/libero-cf/libero/libero"
ABSENT = json.loads((ROOT / "policy_server/pi05_cf/controls_absent.json").read_text())
CONTROLS = json.loads((ROOT / "policy_server/pi05_cf/controls.json").read_text())


def scenes():
    for key in json.loads((BENCH / "conditions/libero_cf_object.json").read_text()):
        prompt = re.sub(r"^\d+-|\.bddl$", "", pathlib.Path(key).name).replace("_", " ")
        yield prompt, (BENCH / "bddl_files" / key).read_text()


@pytest.mark.parametrize("prompt,bddl", list(scenes()))
def test_absent_object_is_not_in_scene(prompt, bddl):
    entry = ABSENT[prompt]
    assert entry["absent_object"].replace(" ", "_") + "_1" not in bddl
    assert entry["absent"] == f"pick up the {entry['absent_object']} and place it in the basket"
    assert entry["absent"] in CONTROLS
    assert entry["absent"] not in (prompt, CONTROLS[prompt]["negative"], CONTROLS[prompt]["wrong"])


def test_covers_every_cf_object_prompt():
    assert set(ABSENT) == set(CONTROLS)
