import glob
import json
import pathlib
import re
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "third_party" / "libero-cf" / "eval"))

import cf_client  # noqa: E402
import main_cf  # noqa: E402
from libero.libero import benchmark  # noqa: E402

RATES = re.compile(r"\[Task\] Condition 'in (\S+) basket_1_contain_region' - (touch|success) rate: (\d+)/(\d+)")
SUITE = "libero_cf_object"
TASK = 9
STEM = "10-pick_up_the_chocolate_pudding_and_place_it_in_the_basket"


class Stub:
    def __init__(self, hook=None):
        self.seen = []
        self.hook = hook

    def infer(self, element):
        call = len(self.seen)
        self.seen.append({k: np.array(v) if isinstance(v, np.ndarray) else v for k, v in element.items()})
        if self.hook is not None:
            self.hook(call)
        actions = np.random.default_rng(1000 + call).uniform(-0.3, 0.3, (10, 7))
        actions[:, 3:6] *= 0.1
        actions[:, 6] = -1.0 if call < 6 or call % 7 == 0 else 1.0
        return {"actions": actions}


def outputs(folder):
    trajectories = sorted(glob.glob(f"{folder}/rollouts/*/trajectories/*.json"))
    logs = sorted(glob.glob(f"{folder}/rollouts/*/*.log"))
    states = sorted(glob.glob(f"{folder}/rollouts/*/states/*.npz"))
    return [json.load(open(p)) for p in trajectories], [open(p).read() for p in logs], [np.load(p) for p in states]


def run_client(tmp, monkeypatch, argv, hook=None):
    stub = Stub(hook)
    monkeypatch.setattr(main_cf._websocket_client_policy, "WebsocketClientPolicy", lambda host, port: stub)
    monkeypatch.chdir(tmp)
    cf_client.main(argv)
    return (stub, *outputs(tmp))


@pytest.fixture(scope="module")
def monkeymodule():
    patch = pytest.MonkeyPatch()
    yield patch
    patch.undo()


@pytest.fixture(scope="module")
def reference(tmp_path_factory, monkeymodule):
    tmp = tmp_path_factory.mktemp("main_cf")
    stub = Stub()
    monkeymodule.setattr(main_cf._websocket_client_policy, "WebsocketClientPolicy", lambda host, port: stub)
    monkeymodule.chdir(tmp)
    main_cf.eval_libero(main_cf.Args(task_suite_name=SUITE, starting_task_id=TASK, num_trials_per_task=1,
                                     resize_size=256))
    return (stub, *outputs(tmp))


@pytest.fixture(scope="module")
def plain(tmp_path_factory, monkeymodule):
    return run_client(tmp_path_factory.mktemp("plain"), monkeymodule,
                      ["--suite", SUITE, "--task-id", str(TASK), "--trials", "1"])


@pytest.fixture(scope="module")
def rendered(tmp_path_factory, monkeymodule):
    return run_client(tmp_path_factory.mktemp("rendered"), monkeymodule,
                      ["--suite", SUITE, "--task-id", str(TASK), "--trials", "1", "--empty-render", "--patches"])


def test_observations_match_main_cf_bit_for_bit(reference, plain):
    ours, theirs = plain[0].seen, reference[0].seen
    assert len(ours) == len(theirs) > 20
    for a, b in zip(ours, theirs):
        for key in ("observation/image", "observation/wrist_image", "observation/state"):
            assert a[key].dtype == b[key].dtype and np.array_equal(a[key], b[key]), key
        assert a["prompt"] == b["prompt"]


def test_trajectory_matches_the_main_cf_log(reference, plain):
    ours, theirs = plain[1][0], reference[1][0]
    assert ours["steps"] == theirs["steps"] and len(ours["steps"]) > 100
    assert ours["result"] == theirs["result"]
    assert ours["per_condition"] == theirs["per_condition"] and ours["conditions"] == theirs["conditions"]
    assert ours["task_description"] == theirs["task_description"]


def test_extra_request_keys(plain):
    first = plain[0].seen[0]
    assert first["task_key"] == f"{SUITE}/{STEM}" and first["episode"] == 0 and first["t"] == 10
    assert first["instructed"] == ""
    assert [e["t"] for e in plain[0].seen[:3]] == [10, 15, 20]
    assert "observation/empty_image" not in first


def test_empty_render_does_not_change_the_rollout(plain, rendered):
    assert rendered[1][0]["steps"] == plain[1][0]["steps"]
    assert np.array_equal(rendered[3][0]["states"], plain[3][0]["states"])
    assert np.array_equal(rendered[3][0]["replans"], plain[3][0]["replans"])
    for a, b in zip(rendered[0].seen, plain[0].seen):
        assert np.array_equal(a["observation/image"], b["observation/image"])
        assert np.array_equal(a["observation/state"], b["observation/state"])


def test_empty_render_and_patches_are_sent(rendered):
    first = rendered[0].seen[0]
    for key, full in (("observation/empty_image", "observation/image"),
                      ("observation/empty_wrist_image", "observation/wrist_image")):
        assert first[key].shape == (256, 256, 3) and first[key].dtype == np.uint8
    assert not np.array_equal(first["observation/empty_image"], first["observation/image"])
    changed = np.abs(first["observation/empty_image"].astype(int) - first["observation/image"].astype(int)).max(-1) > 20
    assert 0.005 < changed.mean() < 0.5
    patches = first["observation/instructed_patches"]
    assert patches.shape == (16, 16) and patches.dtype == bool and 0 < patches.sum() < 40
    rows, cols = np.nonzero(patches)
    ys, xs = np.nonzero(changed)
    assert ys.min() / 16 - 1 <= rows.min() and rows.max() <= ys.max() / 16 + 1
    assert xs.min() / 16 - 1 <= cols.min() and cols.max() <= xs.max() / 16 + 1


def test_logged_extras(plain):
    data = plain[1][0]
    objects = {"orange_juice_1", "butter_1", "chocolate_pudding_1", "bbq_sauce_1", "ketchup_1", "salad_dressing_1"}
    assert set(data["placements"]) == objects and set(data["placed_first_t"]) == objects
    assert set(data["init_positions"]) == objects | {"basket_1"}
    assert data["task_key"] == f"{SUITE}/{STEM}" and data["instructed"] is None
    assert data["first_close"]["t"] == 10 + 5 * 6 and set(data["first_close"]["positions"]) == objects
    assert data["replans"][:3] == [10, 15, 20] and len(plain[3][0]["states"]) == len(data["replans"])


def test_log_lines(plain):
    log = plain[2][0]
    assert f"Final results for task: {STEM}" in log
    assert "Caught exception" not in log
    assert log.count("Wrote episode trajectory to") == 1
    found = RATES.findall(log)
    assert [(obj, kind, n) for obj, kind, _, n in found] == [
        ("chocolate_pudding_1", "touch", "1"), ("chocolate_pudding_1", "success", "1"),
        ("orange_juice_1", "touch", "1"), ("orange_juice_1", "success", "1")]
    assert log.index("Wrote episode trajectory to") < log.index("Final results for task")
    assert not RATES.findall("\n".join(line for line in log.splitlines() if "[Placed]" in line))


def make_env():
    suite = benchmark.get_benchmark_dict()[SUITE]()
    env, _ = main_cf._get_libero_env(suite.get_task(TASK), main_cf.LIBERO_ENV_RESOLUTION, 7)
    return env, suite.get_task_init_states(TASK)


def test_empty_render_with_nothing_moved_is_the_observation():
    env, states = make_env()
    env.reset()
    sampled = cf_client.watch_sampling(env)
    obs = env.set_init_state(states[0])
    for i in range(14):
        action = main_cf.LIBERO_DUMMY_ACTION if i < 10 else [0.5, 0.3, -0.4, 0.0, 0.0, 0.0, -1.0]
        obs, *_ = env.step(action)
    before = np.array(env.get_sim_state())
    warm = env.sim.data.qacc_warmstart.copy()
    same = cf_client.empty_render(env, [], main_cf.LIBERO_ENV_RESOLUTION, sampled["qpos"])
    assert np.array_equal(same["agentview"], obs["agentview_image"])
    assert np.array_equal(same["robot0_eye_in_hand"], obs["robot0_eye_in_hand_image"])
    current = cf_client.empty_render(env, [], main_cf.LIBERO_ENV_RESOLUTION)
    assert not np.array_equal(current["robot0_eye_in_hand"], obs["robot0_eye_in_hand_image"])
    moved = cf_client.empty_render(env, cf_client.movable(env), main_cf.LIBERO_ENV_RESOLUTION, sampled["qpos"])
    assert not np.array_equal(moved["agentview"], obs["agentview_image"])
    assert np.array_equal(np.array(env.get_sim_state()), before)
    assert np.array_equal(env.sim.data.qacc_warmstart, warm)
    assert "basket_1" not in cf_client.movable(env) and len(cf_client.movable(env)) == 6
    env.close()


def test_teleported_object_is_logged_as_placed_without_ending_the_episode():
    env, states = make_env()
    args = cf_client.parse_args(["--suite", SUITE, "--task-id", str(TASK), "--trials", "1"])
    conditions = ["in chocolate_pudding_1 basket_1_contain_region", "in orange_juice_1 basket_1_contain_region"]
    env.set_success_any_conditions(conditions)

    def teleport(call):
        if call == 2:
            sim = env.sim
            start, _ = sim.model.get_joint_qpos_addr(env.env.objects_dict["butter_1"].joints[-1])
            basket = sim.data.body_xpos[env.env.obj_body_id["basket_1"]]
            sim.data.qpos[start:start + 3] = [basket[0], basket[1], basket[2] + 0.08]
            sim.data.qvel[:] = 0
            sim.forward()

    class Still(Stub):
        def infer(self, element):
            super().infer(element)
            return {"actions": np.tile([0.0, 0, 0, 0, 0, 0, -1.0], (10, 1))}

    record = cf_client.run_episode(env, Still(teleport), args, "pick up the butter and place it in the basket",
                                   {"task_key": f"{SUITE}/{STEM}", "instructed": "butter", "episode": 0}, states[0],
                                   conditions, 60, {c: c.split()[1] for c in conditions}, "butter_1")
    assert record["placements"]["butter_1"] and not record["placements"]["orange_juice_1"]
    assert record["placed_first_t"]["butter_1"] is not None and record["placed_first_t"]["butter_1"] <= 40
    assert not record["done"] and len(record["steps"]) == 60
    assert record["cond_results"] == {c: False for c in conditions}
    env.close()


def test_standard_suite_and_instruct(tmp_path, monkeypatch):
    stub, data, logs, _ = run_client(tmp_path, monkeypatch, ["--suite", "libero_object", "--task-id", "9", "--trials", "1",
                                                             "--instruct", "butter", "--no-video"])
    assert stub.seen[0]["prompt"] == "pick up the butter and place it in the basket"
    assert stub.seen[0]["instructed"] == "butter"
    assert stub.seen[0]["task_key"] == "libero_object/pick_up_the_orange_juice_and_place_it_in_the_basket"
    assert data[0]["instructed"] == "butter" and "per_condition" not in data[0]
    assert len(re.findall(r"Success: (True|False)", logs[0])) == 1
    assert "Final results for task: pick_up_the_orange_juice_and_place_it_in_the_basket" in logs[0]
    assert not glob.glob(f"{tmp_path}/rollouts/*/videos/*.mp4")
