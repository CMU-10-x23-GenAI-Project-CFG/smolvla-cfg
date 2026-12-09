"""Dump the first policy observation of LIBERO-CF episodes plus object geometry, for the shortcut diagnostics
(analysis/shortcut.py). Python 3.8 sim env.

For each libero_cf_object task and init state: the 256 px observation exactly as the evaluator sends it (after the 10
settle steps), the eef position, every scene object's position, and each object's *memorised spot*: where that object
sits in its own LIBERO-Object training scene (same init state), i.e. where a policy that maps names to positions reaches.

    python analysis/dump_first_obs.py --trials 10 --out results/shortcut/first_obs.npz
"""

import argparse
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))
sys.path.insert(0, str(REPO / "training" / "demos"))

from cfgvla import tasks as cf_tasks  # noqa: E402
from scripted import Scene, record_obs  # noqa: E402


def settle(scene, k):
    env = scene.env
    env.reset()
    obs = env.set_init_state(scene.init_states[k])
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    return obs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    # memorised spot of each object category: its position in its own training scene
    memo = {}
    for t in cf_tasks.suite_tasks("libero_object"):
        scene = Scene(t["task_id"])
        for k in range(args.trials):
            settle(scene, k)
            memo[(cf_tasks._category(t["instructed"]), k)] = scene.body_pos(t["instructed"])
        scene.env.close()
    rows = {k: [] for k in ("image", "wrist", "state", "eef", "task_id", "trial", "instructed_pos", "distractor_pos",
                            "memo_instructed", "memo_distractor", "prompt", "train_prompt")}
    for t in cf_tasks.suite_tasks("libero_cf_object"):
        scene = Scene(t["task_id"], suite="libero_cf_object")
        for k in range(args.trials):
            obs = settle(scene, k)
            img, wrist, state = record_obs(obs)
            rows["image"].append(img)
            rows["wrist"].append(wrist)
            rows["state"].append(state)
            rows["eef"].append(np.array(obs["robot0_eef_pos"]))
            rows["task_id"].append(t["task_id"])
            rows["trial"].append(k)
            rows["instructed_pos"].append(scene.body_pos(t["instructed"]))
            rows["distractor_pos"].append(scene.body_pos(t["distractor"]))
            rows["memo_instructed"].append(memo[(cf_tasks._category(t["instructed"]), k)])
            rows["memo_distractor"].append(memo[(cf_tasks._category(t["distractor"]), k)])
            rows["prompt"].append(t["language"])
            rows["train_prompt"].append(t["negatives"]["train"])
        scene.env.close()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{k: np.stack(v) if not isinstance(v[0], str) else np.array(v) for k, v in rows.items()})
    print("saved", len(rows["task_id"]))


if __name__ == "__main__":
    main()
