import argparse
import glob
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import cf_client  # noqa: E402
import main_cf  # noqa: E402
from libero.libero import benchmark  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
PHASES = (0, 20, 40)


def snapshot(env, obs, names, size, qpos):
    image, element = cf_client.make_element(obs, "", size)
    empty = cf_client.empty_render(env, names, main_cf.LIBERO_ENV_RESOLUTION, qpos)
    segmentation = np.asarray(obs["agentview_segmentation_instance"]).squeeze()
    patches = {name: cf_client.patch_grid(np.ascontiguousarray((segmentation == env.instance_to_id[name])[::-1, ::-1]))
               for name in names}
    return {
        "image": image,
        "wrist": element["observation/wrist_image"],
        "state": element["observation/state"].astype(np.float32),
        "empty_image": cf_client.prepare_image(empty["agentview"], size),
        "empty_wrist": cf_client.prepare_image(empty["robot0_eye_in_hand"], size),
        "patches": np.stack([patches[name] for name in names]).astype(np.float32),
        "positions": np.array([cf_client.positions(env, names)[name] for name in names], dtype=np.float32),
        "eef": np.array(obs["robot0_eef_pos"], dtype=np.float32),
    }


def logged_steps(replay_root, stem, episode):
    paths = sorted(glob.glob(f"{replay_root}/attempt_t*/rollouts/*/trajectories/rollout_{stem}_{episode:03d}_*.json"))
    return json.load(open(paths[0]))["steps"] if paths else None


def dump(suite_name, task_id, inits, replay_inits, replay_root, size, out_dir):
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    stem = task.bddl_file[: -len(".bddl")]
    out = out_dir / f"{suite_name}_t{task_id:02d}.npz"
    if out.exists():
        return
    env, description = main_cf._get_libero_env(task, main_cf.LIBERO_ENV_RESOLUTION, 7)
    states = suite.get_task_init_states(task_id)
    names = None
    records, meta, worst = [], [], 0.0
    for episode in range(inits):
        env.reset()
        sampled = cf_client.watch_sampling(env)
        obs = env.set_init_state(states[episode])
        names = names or cf_client.movable(env)
        for _ in range(10):
            obs, *_ = env.step(main_cf.LIBERO_DUMMY_ACTION)
        records.append(snapshot(env, obs, names, size, sampled["qpos"]))
        meta.append((episode, 0))
        steps = logged_steps(replay_root, stem, episode) if replay_root and episode < replay_inits else None
        if steps is None:
            continue
        for i, step in enumerate(steps[: max(PHASES)]):
            obs, _, done, _ = env.step(step["action"])
            worst = max(worst, float(np.abs(np.array(obs["robot0_eef_pos"]) - np.array(step["eef_pos"])).max()))
            if done:
                break
            if i + 1 in PHASES:
                records.append(snapshot(env, obs, names, size, sampled["qpos"]))
                meta.append((episode, i + 1))
    env.close()
    arrays = {key: np.stack([r[key] for r in records]) for key in records[0]}
    np.savez_compressed(out, **arrays, episode=np.array([m[0] for m in meta]), phase=np.array([m[1] for m in meta]),
                        names=np.array(names), prompt=str(description), suite=suite_name, task_id=task_id,
                        task_key=f"{task.problem_folder}/{stem}", replay_error=worst)
    print(f"{out.name}: {len(records)} states, replay eef error {worst:.2e}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--tasks", default="0-9")
    parser.add_argument("--inits", type=int, default=50)
    parser.add_argument("--replay-inits", type=int, default=10)
    parser.add_argument("--replay-root")
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--out", default=str(HERE / "obs"))
    args = parser.parse_args()
    first, last = map(int, args.tasks.split("-"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for task_id in range(first, last + 1):
        dump(args.suite, task_id, args.inits, args.replay_inits, args.replay_root, args.resize, out_dir)


if __name__ == "__main__":
    main()
