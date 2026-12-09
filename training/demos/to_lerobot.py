"""Build the swapped-identity training set: the original SmolVLA LIBERO dataset (k1000dai/libero, LeRobot v2.1, untouched,
symlinked) plus new demonstration episodes (npz from training/demos/scripted.py and training/demos/swap_replay.py) written in exactly the
same parquet schema. Runs in the policy env (Python 3.10, LeRobot 0.3.3).

    python training/demos/to_lerobot.py --base ~/data/k1000dai_libero --demos ~/data/demos/scripted ~/data/demos/swap \
        --out ~/data/libero_swapped
"""

import argparse
import io
import json
import multiprocessing
import pathlib
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from lerobot.datasets.compute_stats import compute_episode_stats

FPS = 10


def png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


_CTX = None


def image_stats(frames, max_samples=100):
    """LeRobot's per-episode image stats: per channel over sampled frames, in [0, 1], shape (3, 1, 1)."""
    idx = np.linspace(0, len(frames) - 1, min(max_samples, len(frames))).astype(int)
    x = frames[idx].astype(np.float32).transpose(0, 3, 1, 2) / 255.0  # N, C, H, W
    red = lambda f: f(x, axis=(0, 2, 3), keepdims=True)[0]
    return {"min": red(np.min), "max": red(np.max), "mean": red(np.mean), "std": red(np.std),
            "count": np.array([len(idx)])}


def _encode(item):
    f, ep_idx, frame_idx, n = item
    info, hf_features, stat_features, task_index, out = _CTX
    z = np.load(f)
    task = str(z["task"])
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
    # same schema (incl. the HF features metadata) as the base dataset's own parquet files
    table = pa.Table.from_pydict(rows, schema=hf_features)
    path = out / info["data_path"].format(episode_chunk=ep_idx // info["chunks_size"], episode_index=ep_idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(path))
    stats = compute_episode_stats({"observation.state": z["state"].astype(np.float32),
                                   "action": z["action"].astype(np.float32)},
                                  {k: stat_features[k] for k in ("observation.state", "action")})
    for key, arr in (("observation.images.image", z["image"]), ("observation.images.wrist_image", z["wrist"])):
        stats[key] = image_stats(arr)
    stats = {k: {s: np.asarray(v).tolist() for s, v in d.items()} for k, d in stats.items()}
    return stats, {"task": task, "scene": str(z["scene"]), "object": str(z["object"]), "source": str(z["source"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--demos", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=12)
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
    hf_features = pq.read_schema(next((base / "data").rglob("*.parquet")))  # base parquet schema
    stat_features = {k: v for k, v in features.items() if k not in ("timestamp", "frame_index", "episode_index", "index", "task_index")}

    files = sorted(f for d in args.demos for f in pathlib.Path(d).glob("*.npz"))
    if args.max_per_pair:
        groups = {}
        for f in files:
            z = np.load(f)
            groups.setdefault((str(z["scene"]), str(z["object"]), str(z["source"])), []).append(f)
        files = sorted(f for g in groups.values() for f in g[: args.max_per_pair])
    # assign episode / frame indices up front, then encode episodes in parallel
    plan, ep_idx, frame_idx = [], info["total_episodes"], info["total_frames"]
    for f in files:
        n = int(np.load(f)["action"].shape[0])
        plan.append((str(f), ep_idx, frame_idx, n))
        ep_idx += 1
        frame_idx += n
    for f, _, _, _ in plan:  # task indices are assigned serially so they are deterministic
        task = str(np.load(f)["task"])
        if task not in task_index:
            task_index[task] = len(task_index)
            tasks.append({"task_index": task_index[task], "task": task})
    global _CTX
    _CTX = (info, hf_features, stat_features, task_index, out)
    with multiprocessing.Pool(args.workers) as pool:
        results = pool.map(_encode, plan, chunksize=4)
    manifest = []
    for (f, e, _, n), (stats, meta) in zip(plan, results):
        ep_stats.append({"episode_index": e, "stats": stats})
        episodes.append({"episode_index": e, "tasks": [meta["task"]], "length": n})
        manifest.append({"episode_index": e, "file": pathlib.Path(f).name, **meta, "length": n})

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
