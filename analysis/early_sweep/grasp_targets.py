import collections
import glob
import json
import os
import sys

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

sweep = sys.argv[1]
configs = sys.argv[2].split(",")
suite = benchmark.get_benchmark_dict()["libero_cf_object"]()
positions = {}
for task_id in range(suite.n_tasks):
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
    env.seed(7)
    env.reset()
    states = suite.get_task_init_states(task_id)
    names = [n for n in env.env.objects_dict if n != "basket_1"]
    per_episode = []
    for state in states[:50]:
        env.set_init_state(state)
        sim = env.env.sim
        per_episode.append({n: sim.data.body_xpos[env.env.obj_body_id[n]].copy() for n in names})
    positions[task_id + 1] = per_episode
    env.close()

conditions = json.load(open(os.path.join(os.path.dirname(get_libero_path("bddl_files")), "conditions", "libero_cf_object.json")))
for config in configs:
    print(f"=== {config}")
    for task_id, per_episode in positions.items():
        key = [k for k in conditions if f"/{task_id:02d}-" in k][0]
        instructed, distractor = [c.split()[1] for c in conditions[key]]
        counts = collections.Counter()
        files = sorted(glob.glob(f"{sweep}/{config}/attempt_*/rollouts/*/trajectories/rollout_{task_id:02d}-*.json"))
        seen = set()
        for path in files:
            data = json.load(open(path))
            episode = data["episode_index"]
            if episode in seen:
                continue
            seen.add(episode)
            closes = [s for s in data["steps"] if s["action"][6] > 0]
            if not closes:
                counts["never closed"] += 1
                continue
            eef = np.array(closes[0]["eef_pos"])
            objects = per_episode[episode]
            name, pos = min(objects.items(), key=lambda kv: np.linalg.norm(kv[1][:2] - eef[:2]))
            gap = np.linalg.norm(pos[:2] - eef[:2])
            label = "INSTRUCTED" if name == instructed else "distractor" if name == distractor else name
            counts[label if gap < 0.04 else f"near {label}" if gap < 0.08 else "empty space"] += 1
        print(f"  task {task_id:02d} ({instructed} vs {distractor}) n={len(seen)}: {dict(counts.most_common())}")
