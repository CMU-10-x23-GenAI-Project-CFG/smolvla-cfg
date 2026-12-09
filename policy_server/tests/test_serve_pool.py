import json
import pathlib
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]
V2 = json.loads((ROOT / "policy_server/pi05_cf/controls_v2.json").read_text())
CF_KEY = "libero_cf_object/02-pick_up_the_butter_and_place_it_in_the_basket"
BOWL = "pick up the black bowl on the stove and place it on the plate"


@pytest.fixture(scope="module")
def pool():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    import serve_pool

    return serve_pool


def obs(episode, grip=0.0387):
    state = np.zeros(8, dtype=np.float32)
    state[6:] = [grip, -grip]
    return {"observation/state": state, "task_key": CF_KEY, "episode": episode}


def test_fallback_uses_the_object_controls_first(pool):
    prompt = "pick up the butter and place it in the basket"
    assert pool.fallback(prompt, "negative") == pool.CONTROLS[prompt]["negative"]
    assert pool.fallback(prompt, "generic") == pool.CONTROLS[prompt]["generic"]


def test_fallback_names_the_ramekin_on_plate_tasks(pool):
    assert pool.fallback(BOWL, "negative") == "pick up the ramekin and place it on the plate"
    with pytest.raises(KeyError):
        pool.fallback(BOWL, "generic")
    with pytest.raises(KeyError):
        pool.fallback(pool.PLATE_NEGATIVE, "negative")
    with pytest.raises(KeyError):
        pool.fallback("open the drawer", "negative")


def test_task_nulls_win_over_the_fallback(pool):
    stub = types.SimpleNamespace()
    entry = V2["tasks"][CF_KEY]
    seen = pool.Pi05Pool.other_prompt(stub, {"task_key": CF_KEY, "prompt": entry["prompt"]}, "negative")
    assert seen == entry["nulls"]["negative"]
    assert pool.Pi05Pool.other_prompt(stub, {"prompt": BOWL}, "negative") == pool.PLATE_NEGATIVE


def test_two_clients_on_one_arm_keep_separate_episodes(pool):
    stub = types.SimpleNamespace(episodes={}, client=1)
    first = pool.Pi05Pool.track(stub, obs(0), "s.neg.L11.gate")
    first["closed"] = True
    stub.client = 2
    second = pool.Pi05Pool.track(stub, obs(0), "s.neg.L11.gate")
    assert "closed" not in second
    stub.client = 1
    assert pool.Pi05Pool.track(stub, obs(0), "s.neg.L11.gate") is first
    assert pool.Pi05Pool.track(stub, obs(1), "s.neg.L11.gate") == {}


def test_forget_drops_only_that_client(pool):
    stub = types.SimpleNamespace(episodes={}, client=1)
    pool.Pi05Pool.track(stub, obs(0), "a")
    pool.Pi05Pool.track(stub, obs(0), "b")
    stub.client = 2
    pool.Pi05Pool.track(stub, obs(0), "a")
    pool.Pi05Pool.forget(stub, 1)
    assert list(stub.episodes) == [("a", 2)]
