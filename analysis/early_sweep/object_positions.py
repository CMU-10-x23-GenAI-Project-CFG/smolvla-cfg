import json
import os
import sys

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_cf_object"]()
positions = {}
for task_id in range(suite.n_tasks):
    task = suite.get_task(task_id)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                             camera_heights=64, camera_widths=64)
    env.seed(7)
    env.reset()
    env.set_init_state(suite.get_task_init_states(task_id)[0])
    positions[task_id + 1] = {n: env.env.sim.data.body_xpos[env.env.obj_body_id[n]][:2].tolist() for n in env.env.objects_dict}
    env.close()
json.dump(positions, open(sys.argv[1], "w"), indent=1)
