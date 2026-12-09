import os
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

def objects(suite_name, task_id):
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
    env.seed(7)
    env.reset()
    env.set_init_state(suite.get_task_init_states(task_id)[0])
    found = {n: env.env.sim.data.body_xpos[env.env.obj_body_id[n]][:2].copy() for n in env.env.objects_dict if n != "basket_1"}
    env.close()
    return task.language, found

train = benchmark.get_benchmark_dict()["libero_object"]()
trained_spot = {}
for t in range(train.n_tasks):
    language, found = objects("libero_object", t)
    name = [n for n in found if n.replace("_1", "").replace("_", " ") in language.lower()][0]
    trained_spot[name] = found[name]
    print(f"train: {language:55s} {name} at {np.round(found[name], 3)}")

cf = benchmark.get_benchmark_dict()["libero_cf_object"]()
for t in range(cf.n_tasks):
    language, found = objects("libero_cf_object", t)
    name = [n for n in found if n.replace("_1", "").replace("_", " ") in language.lower()][0]
    spot = trained_spot[name]
    nearest = min(found, key=lambda n: np.linalg.norm(found[n] - spot))
    print(f"cf {t+1:02d}: '{language}' -> {name} trained at {np.round(spot,3)}; in this scene that spot holds {nearest} ({np.linalg.norm(found[nearest]-spot):.3f} m away); {name} itself is {np.linalg.norm(found[name]-spot):.3f} m from its trained spot")
