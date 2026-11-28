import json
import os
import pathlib
import sys

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

HERE = pathlib.Path(__file__).resolve().parent
SUITES = ["libero_cf_object", "libero_object", "libero_cf_spatial", "libero_spatial"]


def main(suites):
    path = HERE / "init_positions.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for name in suites:
        suite = benchmark.get_benchmark_dict()[name]()
        for task_id in range(suite.n_tasks):
            task = suite.get_task(task_id)
            key = f"{task.problem_folder}/{task.bddl_file[:-len('.bddl')]}"
            if key in out:
                continue
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
            env.seed(7)
            env.reset()
            per_episode = []
            for state in suite.get_task_init_states(task_id)[:50]:
                env.set_init_state(state)
                sim = env.env.sim
                per_episode.append({n: [round(float(v), 5) for v in sim.data.body_xpos[env.env.obj_body_id[n]]]
                                    for n in env.env.objects_dict})
            env.close()
            out[key] = per_episode
            path.write_text(json.dumps(out) + "\n")
            print(key, len(per_episode), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or SUITES)
