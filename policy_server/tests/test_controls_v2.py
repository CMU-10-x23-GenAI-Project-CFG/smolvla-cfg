import hashlib
import json
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).parents[2]
BENCH = ROOT / "third_party/libero-cf/libero/libero"
V2 = json.loads((ROOT / "policy_server/pi05_cf/controls_v2.json").read_text())
OLD = json.loads((ROOT / "policy_server/pi05_cf/controls.json").read_text())
TASKS = V2["tasks"]
SPOT = V2["trained_spot"]
CF = {k: e for k, e in TASKS.items() if e["suite"] == "libero_cf_object"}
STD = {k: e for k, e in TASKS.items() if e["suite"] == "libero_object"}
CFS = {k: e for k, e in TASKS.items() if e["suite"] == "libero_cf_spatial"}


def named(text):
    return re.fullmatch(r"pick up the (.*) and place it in the basket", text).group(1)


def bddl(key):
    return (BENCH / "bddl_files" / f"{key}.bddl").read_text()


def body(obj):
    return obj.replace(" ", "_") + "_1"


def md5(suite, stem):
    return hashlib.md5((BENCH / "init_files" / suite / f"{stem}.pruned_init").read_bytes()).hexdigest()


def test_file_is_regenerated_output(tmp_path):
    before = (ROOT / "policy_server/pi05_cf/controls_v2.json").read_text()
    subprocess.run([sys.executable, str(ROOT / "policy_server/pi05_cf/make_controls_v2.py")], check=True)
    assert (ROOT / "policy_server/pi05_cf/controls_v2.json").read_text() == before


def test_two_spots_five_objects_each():
    assert sorted(SPOT.values()) == ["A"] * 5 + ["B"] * 5
    assert {o for o, s in SPOT.items() if s == "A"} == {"cream cheese", "salad dressing", "bbq sauce", "tomato sauce",
                                                         "orange juice"}


@pytest.mark.parametrize("key", sorted(CF))
def test_absent_negatives(key):
    entry, text = CF[key], bddl(key)
    distractor_spot = SPOT[entry["distractor"]]
    assert entry["target_spot"] == distractor_spot
    for null in ("absentsame1", "absentsame2"):
        obj = named(entry["nulls"][null])
        assert body(obj) not in text and SPOT[obj] == distractor_spot
    for null in ("absentother1", "absentother2"):
        obj = named(entry["nulls"][null])
        assert body(obj) not in text and SPOT[obj] != distractor_spot
    assert len({entry["nulls"][n] for n in ("absentsame1", "absentsame2", "absentother1", "absentother2")}) == 4
    for null in ("absentsame1", "absentsame2", "absentother1", "absentother2", "oov"):
        assert V2["prompts"][null][entry["prompt"]] == entry["nulls"][null]


@pytest.mark.parametrize("key", sorted(CF))
def test_negative_is_the_old_oracle_negative_and_scene_training_prompt(key):
    entry = CF[key]
    assert entry["nulls"]["negative"] == OLD[entry["prompt"]]["negative"] == entry["scene_prompt"]
    assert md5("libero_cf_object", key.split("/")[1]) == md5(
        "libero_object", entry["scene_prompt"].replace(" ", "_"))


def test_oov_is_outside_the_vocabulary():
    word = V2["oov"]
    for path in (BENCH / "bddl_files").rglob("*.bddl"):
        assert word not in path.read_text().lower() and word not in path.name
    for path in (BENCH / "assets").rglob("*"):
        assert word not in path.name.lower()
    assert all(text == f"pick up the {word} and place it in the basket" for text in V2["prompts"]["oov"].values())


@pytest.mark.parametrize("key", sorted(CF))
def test_negation_names_both_objects(key):
    entry = CF[key]
    text = V2["prompts"]["negation"][entry["prompt"]]
    assert text.startswith(entry["prompt"]) and text != entry["prompt"]
    assert entry["instructed"] in text and entry["distractor"] in text and "not" in text


@pytest.mark.parametrize("key", sorted(STD))
def test_swap_candidates(key):
    entry, text = STD[key], bddl(key)
    assert SPOT[entry["scene_target"]] == entry["target_spot"]
    for null in ("swapsame1", "swapsame2"):
        obj = named(V2["prompts"][null][entry["prompt"]])
        assert body(obj) not in text and SPOT[obj] == entry["target_spot"]
    for null in ("swapother1", "swapother2"):
        obj = named(V2["prompts"][null][entry["prompt"]])
        assert body(obj) not in text and SPOT[obj] != entry["target_spot"]
    other = [o for o, s in entry["objects"].items() if s and s != entry["target_spot"]]
    assert len(other) == 1


def test_matrix_has_fifty_pairs():
    matrix = V2["matrix"]
    assert len(matrix) == 50
    assert len({(m["task_key"], m["object"]) for m in matrix}) == 50
    assert sum(m["existing"] for m in matrix) == 10
    for m in matrix:
        entry = CF[m["task_key"]]
        assert m["object"] in entry["objects"] and m["object"] != entry["distractor"]
        assert m["negative"] == entry["scene_prompt"]
        assert m["existing"] == (m["object"] == entry["instructed"])


@pytest.mark.parametrize("key", sorted(CFS))
def test_spatial_negative_is_training_prompt_of_identical_init(key):
    entry = CFS[key]
    stem = entry["nulls"]["negative"].replace(" ", "_")
    assert (BENCH / "bddl_files/libero_spatial" / f"{stem}.bddl").exists()
    assert md5("libero_cf_spatial", key.split("/")[1]) == md5("libero_spatial", stem)
    assert entry["nulls"]["negative"] != entry["prompt"]


@pytest.mark.parametrize("key", sorted(CFS))
def test_spatial_roles_come_from_the_filename(key):
    entry = CFS[key]
    prompt = re.sub(r"^\d+-", "", key.split("/")[1]).replace("_", " ")
    assert entry["prompt"] == prompt
    if "bowl" not in prompt:
        expected = "cookies_1" if "cookie box" in prompt else "glazed_rim_porcelain_ramekin_1"
        assert entry["instructed_body"] == expected
    else:
        assert entry["instructed_body"] == "akita_black_bowl_2"
    assert entry["trained_body"] == "akita_black_bowl_1"


def test_spatial_tasks_14_and_15_differ_from_bddl_language():
    roles = {k.split("/")[1][:2]: e["instructed_body"] for k, e in CFS.items()}
    assert roles["14"] == "akita_black_bowl_2"
    assert roles["15"] == "glazed_rim_porcelain_ramekin_1"
    for task in ("14", "15"):
        key = next(k for k in CFS if k.split("/")[1].startswith(task))
        language = re.search(r":language (.*?)\)", bddl(key)).group(1).lower()
        assert language.replace("pick the akita", "pick up the") != CFS[key]["prompt"]


def test_candidates_are_training_instructions():
    assert len(V2["candidates"]["libero_object"]) == 10
    assert set(V2["candidates"]["libero_object"]) == set(OLD)
    assert len(V2["candidates"]["libero_spatial"]) == 10
