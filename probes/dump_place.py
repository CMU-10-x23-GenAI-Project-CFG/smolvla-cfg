import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cf_client  # noqa: E402
import cf_client_place  # noqa: E402
import main_cf  # noqa: E402
from dump_obs import snapshot  # noqa: E402
from libero.libero import benchmark  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
SPEC = ROOT / "policy_server" / "pi05_cf" / "place_v1.json"


def scenes(spec):
    out = {(task_id, "plain"): ({}, []) for task_id in range(10)}
    for cell in spec["cells"]:
        if cell["kind"] == "swap":
            tag = "swap_" + "_".join(sorted(name[:-2] for name in cell["swap"][0]))
        else:
            tag = f"{cell['object'].replace(' ', '_')}_{cell['tag']}"
        out[(cell["task_id"], tag)] = (cell["place"], [tuple(pair) for pair in cell["swap"]])
    return sorted(out.items())


def dump(suite, task_id, tag, moves, swaps, inits, size, out_dir):
    task = suite.get_task(task_id)
    stem = task.bddl_file[: -len(".bddl")]
    out = out_dir / f"libero_cf_object_t{task_id:02d}@{tag}.npz"
    if out.exists():
        return
    env, description = main_cf._get_libero_env(task, main_cf.LIBERO_ENV_RESOLUTION, 7)
    states = suite.get_task_init_states(task_id)
    names, records, drift = None, [], 0.0
    for episode in range(inits):
        env.reset()
        sampled = cf_client.watch_sampling(env)
        obs = env.set_init_state(states[episode])
        targets = cf_client_place.apply(env, moves, swaps)
        names = names or cf_client.movable(env)
        for _ in range(10):
            obs, *_ = env.step(main_cf.LIBERO_DUMMY_ACTION)
        for name, xy in targets.items():
            drift = max(drift, float(np.linalg.norm(cf_client_place.where(env, name) - np.array(xy))))
        records.append(snapshot(env, obs, names, size, sampled["qpos"]))
    env.close()
    arrays = {key: np.stack([r[key] for r in records]) for key in records[0]}
    np.savez_compressed(out, **arrays, episode=np.arange(inits), phase=np.zeros(inits, dtype=int), names=np.array(names),
                        prompt=str(description), suite="libero_cf_object", task_id=task_id,
                        task_key=f"{task.problem_folder}/{stem}", tag=tag, drift=drift)
    print(f"{out.name}: {len(records)} states, placed objects moved {drift:.3f} m while settling", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inits", type=int, default=10)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--out", default=str(HERE / "obs_place"))
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()["libero_cf_object"]()
    for (task_id, tag), (moves, swaps) in scenes(json.loads(SPEC.read_text()))[shard::shards]:
        dump(suite, task_id, tag, moves, swaps, args.inits, args.resize, out_dir)


if __name__ == "__main__":
    main()
