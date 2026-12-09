import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "policy_server" / "pi05_cf"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import kv_tools  # noqa: E402
import serve_multi  # noqa: E402
from probe import instruction  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
V2 = serve_multi.V2
BANDS = {"all": None, "0-5": range(0, 6), "6-11": range(6, 12), "12-17": range(12, 18)}


def bind(policy, path, out_dir, limit):
    out = out_dir / path.name
    if out.exists():
        return
    data = np.load(path)
    entry = V2["tasks"][str(data["task_key"])]
    names = [str(n) for n in data["names"]]
    objects = [n[:-2].replace("_", " ") for n in names]
    keep = [i for i in range(len(data["episode"])) if data["episode"][i] < limit and data["phase"][i] == 0]
    maps = []
    for i in keep:
        obs = {"observation/image": data["image"][i], "observation/wrist_image": data["wrist"][i],
               "observation/state": data["state"][i], "prompt": ""}
        generic = policy.cache(policy.prepare(obs, entry["nulls"]["generic"]))
        per_object = []
        for obj in objects:
            cache = policy.cache(policy.prepare(obs, instruction(obj)))
            per_object.append(np.stack([kv_tools.binding_map(cache, generic, part, layers)
                                        for part in ("k", "v") for layers in BANDS.values()]))
        maps.append(np.stack(per_object))
    np.savez_compressed(out, binding=np.stack(maps).astype(np.float32), patches=data["patches"][keep],
                        positions=data["positions"][keep], episode=data["episode"][keep], names=data["names"],
                        objects=np.array(objects), task_key=data["task_key"], task_id=data["task_id"],
                        tag=str(data["tag"]) if "tag" in data.files else "plain",
                        columns=np.array([f"{part}|{band}" for part in ("K", "V") for band in BANDS]))
    print(f"{out.name}: {len(keep)} states, {len(objects)} objects", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs", default=str(HERE / "obs_place"))
    parser.add_argument("--out", default=str(HERE / "bind"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = serve_multi.Pi05Multi()
    for path in sorted(pathlib.Path(args.obs).glob("*.npz"))[shard::shards]:
        bind(policy, path, out_dir, args.limit)


if __name__ == "__main__":
    main()
