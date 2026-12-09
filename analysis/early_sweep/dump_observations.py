import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../third_party/libero-cf/eval"))
from libero.libero import benchmark
from main_cf import LIBERO_DUMMY_ACTION, LIBERO_ENV_RESOLUTION, _get_libero_env, _quat2axisangle
from openpi_client import image_tools

sweep, out = sys.argv[1], sys.argv[2]
suite = benchmark.get_benchmark_dict()["libero_cf_object"]()
records = {"image": [], "wrist": [], "state": [], "prompt": [], "task": [], "step": [], "phase": []}


def element(obs):
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    state = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
    return (image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 256, 256)),
            image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, 256, 256)), state)


for task_id in range(suite.n_tasks):
    task = suite.get_task(task_id)
    env, description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, 7)
    path = sorted(glob.glob(f"{sweep}/baseline/attempt_*/rollouts/*/trajectories/rollout_{task_id + 1:02d}-*_000_*.json"))[0]
    steps = json.load(open(path))["steps"]
    close = next(i for i, s in enumerate(steps) if s["action"][6] > 0)
    wanted = {0: "start", close // 2: "approach", max(close - 5, 1): "pre-grasp"}
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(task_id)[0])
    for _ in range(10):
        obs, *_ = env.step(LIBERO_DUMMY_ACTION)
    for i, s in enumerate(steps[: max(wanted) + 1]):
        if i in wanted:
            image, wrist, state = element(obs)
            for key, value in zip(records, (image, wrist, state, description, task_id + 1, i, wanted[i])):
                records[key].append(value)
        obs, *_ = env.step(s["action"])
    env.close()
    print(f"task {task_id + 1:02d} {description}: steps {sorted(wanted)}", flush=True)

np.savez_compressed(out, **{k: np.array(v) for k, v in records.items()})
