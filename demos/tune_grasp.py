"""Grid-search the scripted grasp per object category: grasp height offset x yaw convention. Writes grasp_table.json."""
import itertools, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scripted import Scene, run_episode, REPO
from cfgvla import tasks as cf_tasks

trials = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
DZ = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [-0.02, 0.0, 0.02]
table_path = pathlib.Path(__file__).parent / "grasp_table.json"
prev = json.loads(table_path.read_text()) if table_path.exists() else {}
results, best = {}, {}
# one scene per category is enough: every category appears in several scenes; use the first scene containing it
seen = {}
for sid in range(10):
    for o in cf_tasks.suite_tasks("libero_object")[sid]["scene_objects"]:
        seen.setdefault(cf_tasks._category(o), (sid, o))
for cat, (sid, obj) in sorted(seen.items()):
    if ONLY and cat not in ONLY:
        continue
    scene = Scene(sid)
    for dz, align, flip in itertools.product(DZ, [True], [False, True]):
        g = {"dz": dz, "align": align, "flip": flip}
        rng = np.random.default_rng(0)
        ok = sum(run_episode(scene, obj, k, rng, g)[0] for k in range(trials))
        results.setdefault(cat, []).append((ok, g))
        print(cat, g, ok, "/", trials, flush=True)
    scene.env.close()
    best[cat] = max(results[cat], key=lambda r: r[0])[1]
table_path.write_text(json.dumps({**prev, **best}, indent=1))
print(json.dumps({c: max(r, key=lambda x: x[0]) for c, r in results.items()}, indent=1))
