"""Build the swapped-identity training set: the original SmolVLA LIBERO dataset (k1000dai/libero, LeRobot v2.1, untouched,
symlinked) plus new demonstration episodes (npz from demos/scripted.py and demos/swap_replay.py) written in exactly the
same parquet schema. Runs in the policy env (Python 3.10, LeRobot 0.3.3).

    python demos/to_lerobot.py --base ~/data/k1000dai_libero --demos ~/data/demos/scripted ~/data/demos/swap \
        --out ~/data/libero_swapped
"""

import argparse
import io
import json
import pathlib
import shutil

import datasets
import numpy as np
from PIL import Image

from lerobot.datasets.compute_stats import compute_episode_stats
from lerobot.datasets.utils import get_hf_features_from_features

FPS = 10


def png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--demos", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-per-pair", type=int, default=0, help="cap episodes per (scene, object, source); 0 = no cap")
    args = p.parse_args()
    base, out = pathlib.Path(args.base), pathlib.Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "meta").mkdir(parents=True)
    info = json.loads((base / "meta/info.json").read_text())
    tasks = read_jsonl(base / "meta/tasks.jsonl")
    episodes = read_jsonl(base / "meta/episodes.jsonl")
    ep_stats = read_jsonl(base / "meta/episodes_stats.jsonl")
    for f in sorted((base / "data").rglob("*.parquet")):
        dst = out / f.relative_to(base)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(f.resolve())
    task_index = {t["task"]: t["task_index"] for t in tasks}
    features = info["features"]
    hf_features = get_hf_features_from_features(features)
    stat_features = {k: v for k, v in features.items() if k not in ("timestamp", "frame_index", "episode_index", "index", "task_index")}

    files = sorted(f for d in args.demos for f in pathlib.Path(d).glob("*.npz"))
    if args.max_per_pair:
        groups = {}
        for f in files:
            z = np.load(f)
            groups.setdefault((str(z["scene"]), str(z["object"]), str(z["source"])), []).append(f)
        files = sorted(f for g in groups.values() for f in g[: args.max_per_pair])
    ep_idx = info["total_episodes"]
    frame_idx = info["total_frames"]
    manifest = []
    for f in files:
        z = np.load(f)
        task = str(z["task"])
        if task not in task_index:
            task_index[task] = len(task_index)
            tasks.append({"task_index": task_index[task], "task": task})
        n = len(z["action"])
        rows = {
            "observation.images.image": [png(x) for x in z["image"]],
            "observation.images.wrist_image": [png(x) for x in z["wrist"]],
            "observation.state": z["state"].astype(np.float32).tolist(),
            "action": z["action"].astype(np.float32).tolist(),
            "timestamp": (np.arange(n) / FPS).astype(np.float32).tolist(),
            "frame_index": list(range(n)),
            "episode_index": [ep_idx] * n,
            "index": list(range(frame_idx, frame_idx + n)),
            "task_index": [task_index[task]] * n,
        }
        ds = datasets.Dataset.from_dict(rows, features=hf_features)
        chunk = ep_idx // info["chunks_size"]
        path = out / info["data_path"].format(episode_chunk=chunk, episode_index=ep_idx)
        path.parent.mkdir(parents=True, exist_ok=True)
        ds.to_parquet(str(path))
        stats = compute_episode_stats({
            "observation.images.image": z["image"], "observation.images.wrist_image": z["wrist"],
            "observation.state": z["state"].astype(np.float32), "action": z["action"].astype(np.float32),
        }, {k: stat_features[k] for k in ("observation.images.image", "observation.images.wrist_image",
                                           "observation.state", "action")})
        ep_stats.append({"episode_index": ep_idx, "stats": {k: {s: np.asarray(v).tolist() for s, v in d.items()}
                                                              for k, d in stats.items()}})
        episodes.append({"episode_index": ep_idx, "tasks": [task], "length": n})
        manifest.append({"episode_index": ep_idx, "file": f.name, "task": task, "scene": str(z["scene"]),
                         "object": str(z["object"]), "source": str(z["source"]), "length": n})
        ep_idx += 1
        frame_idx += n
        print(f"{ep_idx - info['total_episodes']}/{len(files)} {f.name} ({n} frames)", flush=True)

    info.update(total_episodes=ep_idx, total_frames=frame_idx, total_tasks=len(tasks),
                total_chunks=(ep_idx - 1) // info["chunks_size"] + 1, splits={"train": f"0:{ep_idx}"})
    (out / "meta/info.json").write_text(json.dumps(info, indent=4))
    write_jsonl(out / "meta/tasks.jsonl", tasks)
    write_jsonl(out / "meta/episodes.jsonl", episodes)
    write_jsonl(out / "meta/episodes_stats.jsonl", ep_stats)
    for extra in (base / "meta").glob("*"):
        if not (out / "meta" / extra.name).exists():
            shutil.copy(extra, out / "meta" / extra.name)
    write_jsonl(out / "meta/new_episodes_manifest.jsonl", manifest)
    print(f"done: {len(manifest)} new episodes, {ep_idx} total, {len(tasks)} tasks")


if __name__ == "__main__":
    main()
