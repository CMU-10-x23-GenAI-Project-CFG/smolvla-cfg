"""Plan A: replay LIBERO-Object human demonstrations with object identities swapped (Python 3.8, sim env).

For a demo in scene S whose target T sits at the grasp spot, pick another object X in S, swap the (x, y) positions of
T and X in the demo's initial simulator state (each keeps its own height and orientation), replay the recorded
actions open-loop, and keep the episode if X ends in the basket. The instruction is renamed to ask for X. Pairs that
LIBERO-CF evaluates (scene S, its CF-instructed object) are never generated.

    python training/demos/swap_replay.py --hdf5-dir ~/data/libero_hdf5/libero_object --scene 0 --out data/swap
"""

import argparse
import json
import logging
import pathlib
import sys

import h5py
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "training" / "demos"))

from cfgvla import tasks as cf_tasks  # noqa: E402
from scripted import Scene, drop_noops, held_out_pairs, record_obs  # noqa: E402


def free_joint_addr(env, name):
    e = env.env
    obj = e.objects_dict[name]
    return e.sim.model.get_joint_qpos_addr(obj.joints[-1])


def replay(scene, state0, actions, target, other):
    env = scene.env
    env.reset()
    obs = env.set_init_state(state0)
    sim = env.env.sim
    (a0, _), (b0, _) = free_joint_addr(env, target), free_joint_addr(env, other)
    qpos = sim.data.qpos
    t_xy, o_xy = qpos[a0:a0 + 2].copy(), qpos[b0:b0 + 2].copy()
    qpos[a0:a0 + 2], qpos[b0:b0 + 2] = o_xy, t_xy
    sim.forward()
    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])  # refresh observations after the edit
    frames = []
    for a in actions:
        img, wrist, state = record_obs(obs)
        frames.append((img, wrist, state, np.asarray(a, dtype=np.float32)))
        obs, _, _, _ = env.step(list(map(float, a)))
    for _ in range(20):  # let the object settle
        if scene.placed(other):
            break
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    return scene.placed(other), frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5-dir", required=True)
    p.add_argument("--scene", type=int, required=True)
    p.add_argument("--demos", type=int, default=50)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene(args.scene)
    meta = scene.meta
    target = meta["instructed"]
    held = held_out_pairs()
    path = pathlib.Path(args.hdf5_dir) / (pathlib.Path(meta["bddl"]).stem + "_demo.hdf5")
    stats = {}
    with h5py.File(str(path), "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))[: args.demos]
        others = [o for o in meta["scene_objects"] if o != target and (meta["bddl"], o) not in held]
        for i, d in enumerate(demos):
            states, actions = f["data"][d]["states"][()], f["data"][d]["actions"][()]
            other = others[i % len(others)]  # spread demos over the swap partners
            ok, frames = replay(scene, states[0], actions, target, other)
            stats.setdefault(other, [0, 0])
            stats[other][1] += 1
            if ok:
                stats[other][0] += 1
                frames = drop_noops(frames)
                language = cf_tasks.with_object(meta["language"], cf_tasks.NOUN[cf_tasks._category(other)])
                np.savez_compressed(
                    str(out / "scene{:02d}_{}_{}.npz".format(args.scene, other, d)),
                    image=np.stack([x[0] for x in frames]), wrist=np.stack([x[1] for x in frames]),
                    state=np.stack([x[2] for x in frames]), action=np.stack([x[3] for x in frames]),
                    task=np.array(language), scene=np.array(meta["bddl"]), object=np.array(other),
                    source=np.array("swap"))
            logging.info("scene %d %s -> %s: %s", args.scene, d, other, ok)
    (out / "stats_scene{:02d}.json".format(args.scene)).write_text(
        json.dumps({k: {"success": v[0], "attempts": v[1]} for k, v in stats.items()}, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
