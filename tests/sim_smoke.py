"""Sim-env smoke test: build one LIBERO-CF task, step dummy actions, render, evaluate conditions.

Run in the sim env with CPU rendering:
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python tests/sim_smoke.py
"""
import json
import pathlib
import time

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

SUITE = "libero_cf_object"
DUMMY_ACTION = [0.0] * 6 + [-1.0]


def main():
    suite = benchmark.get_benchmark_dict()[SUITE]()
    task = suite.get_task(0)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    conds = json.loads((pathlib.Path(get_libero_path("conditions")) / f"{SUITE}.json").read_text())
    task_conds = conds[f"{task.problem_folder}/{task.bddl_file}"]
    print(f"suite={SUITE} n_tasks={suite.n_tasks} task0={task.language!r}\nconditions={task_conds}")

    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(7)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(0)[0])

    t0 = time.time()
    for _ in range(10):
        obs, reward, done, info = env.step(DUMMY_ACTION)
    dt = (time.time() - t0) / 10

    state = np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]])
    print(f"agentview={obs['agentview_image'].shape} wrist={obs['robot0_eye_in_hand_image'].shape} "
          f"state_raw={state.shape} step={dt * 1000:.1f}ms")
    print("evaluate_conditions:", env.evaluate_conditions(task_conds))
    env.close()
    print("SIM SMOKE OK")


if __name__ == "__main__":
    main()
