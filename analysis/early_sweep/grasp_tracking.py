import glob
import json
import os
import sys

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

sweep, config = sys.argv[1], sys.argv[2]
suite = benchmark.get_benchmark_dict()["libero_cf_object"]()
for task_id in range(suite.n_tasks):
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
    env.seed(7)
    env.reset()
    states = suite.get_task_init_states(task_id)
    names = [n for n in env.env.objects_dict if n != "basket_1"]
    grasps, targets = [], []
    seen = set()
    for path in sorted(glob.glob(f"{sweep}/{config}/attempt_*/rollouts/*/trajectories/rollout_{task_id + 1:02d}-*.json")):
        data = json.load(open(path))
        episode = data["episode_index"]
        closes = [s for s in data["steps"] if s["action"][6] > 0]
        if episode in seen or not closes:
            continue
        seen.add(episode)
        env.set_init_state(states[episode])
        objects = {n: env.env.sim.data.body_xpos[env.env.obj_body_id[n]][:2].copy() for n in names}
        eef = np.array(closes[0]["eef_pos"][:2])
        nearest = min(objects, key=lambda n: np.linalg.norm(objects[n] - eef))
        grasps.append(eef)
        targets.append(objects[nearest])
    env.close()
    grasps, targets = np.array(grasps), np.array(targets)
    spread = targets.std(axis=0) * 100
    error = np.linalg.norm(grasps - targets, axis=1).mean() * 100
    to_mean = np.linalg.norm(grasps - grasps.mean(axis=0), axis=1).mean() * 100
    target_to_mean = np.linalg.norm(targets - grasps.mean(axis=0), axis=1).mean() * 100
    corr = [np.corrcoef(grasps[:, i], targets[:, i])[0, 1] for i in range(2)]
    print(f"task {task_id + 1:02d} n={len(grasps)} object spread x/y={spread[0]:.1f}/{spread[1]:.1f}cm  "
          f"grasp-to-object={error:.1f}cm  object-to-avg-grasp={target_to_mean:.1f}cm  corr x/y={corr[0]:.2f}/{corr[1]:.2f}")
