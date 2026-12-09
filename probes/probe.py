import argparse
import json
import pathlib
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "policy_server" / "pi05_cf"))

import kv_tools  # noqa: E402
import serve_multi  # noqa: E402
from openpi.shared import nnx_utils  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
V2 = serve_multi.V2
SCALE = 2.0
GROUP_BATCH = 96


def instruction(obj):
    return f"pick up the {obj} and place it in the basket"


def branches(policy, obs, entry, record):
    suite = entry["suite"].replace("libero_cf_", "libero_")
    candidates = V2["candidates"][suite]
    inputs = policy.prepare(obs)
    empty = {**obs, "observation/image": record["empty_image"], "observation/wrist_image": record["empty_wrist"]}
    generic = entry["nulls"]["generic"]
    out = {f"cand:{c}": policy.prepare(obs, c) for c in candidates}
    out["cond"] = inputs
    out["generic"] = policy.prepare(obs, generic)
    out["mask"] = serve_multi.Pi05All.null_inputs(policy, obs, inputs, "mask")
    out["oov"] = policy.prepare(obs, instruction(V2["oov"]))
    out["cond_empty"] = policy.prepare(empty)
    out["generic_empty"] = policy.prepare(empty, generic)
    return out


def methods(entry, prompt, names):
    def cand(obj):
        return f"cand:{instruction(obj)}"

    plan = {"baseline": (["cond"], [1.0]), "mask_only": (["mask"], [1.0]), "generic_only": (["generic"], [1.0])}
    for key in names:
        if key.startswith("cand:"):
            plan[f"only:{key[5:]}"] = ([key], [1.0])
    pair = [SCALE, 1.0 - SCALE]
    plan["generic-step"] = (["cond", "generic"], pair)
    plan["mask-step"] = (["cond", "mask"], pair)
    plan["oov-step"] = (["cond", "oov"], pair)
    plan["objev-step"] = (["cond", "cond_empty"], pair)
    plan["did-step"] = (["cond", "generic", "cond_empty", "generic_empty"], [1 + SCALE, -SCALE, -SCALE, SCALE])
    if entry["suite"] in ("libero_cf_object", "libero_object"):
        target = entry["scene_target"]
        if cand(target) != f"cand:{prompt}":
            plan["negative-step"] = (["cond", cand(target)], pair)
        for kind in ("absent_same", "absent_other"):
            for i, obj in enumerate(entry[kind][:2], 1):
                plan[f"{kind.replace('_', '')}{i}-step"] = (["cond", cand(obj)], pair)
        mates = [cand(o) for o in entry["spot_mates"] if cand(o) != f"cand:{prompt}"]
        plan["spotmean-step"] = (["cond", *mates], [SCALE, *[(1 - SCALE) / len(mates)] * len(mates)])
    return plan


def run_groups(policy, sample, obs_one, caches, plan, noise, steps=10):
    names = list(caches)
    stacked = kv_tools.stack_caches([caches[n] for n in names])
    seeds = noise.shape[0]
    out = {}
    items = list(plan.items())
    while items:
        chunk, size = [], 0
        assert len(items[0][1][0]) * seeds < GROUP_BATCH, items[0][0]
        while items and size + len(items[0][1][0]) * seeds < GROUP_BATCH:
            chunk.append(items.pop(0))
            size += len(chunk[-1][1][0]) * seeds
        index, owner, weight = [], [], []
        for m, (_, (used, coef)) in enumerate(chunk):
            for s in range(seeds):
                for name, w in zip(used, coef):
                    index.append(names.index(name))
                    owner.append(m * seeds + s)
                    weight.append(w)
        pad = GROUP_BATCH - len(index)
        groups = len(chunk) * seeds
        index += [0] * pad
        owner += [groups] * pad
        weight += [0.0] * pad
        start = jnp.concatenate([jnp.tile(noise, (len(chunk), 1, 1)),
                                 jnp.zeros((GROUP_BATCH - groups, *noise.shape[1:]))])
        weights = jnp.tile(jnp.asarray(weight, dtype=jnp.float32)[None], (steps, 1))
        actions = np.asarray(sample(obs_one, kv_tools.take_caches(stacked, np.array(index)), start, weights,
                                    jnp.asarray(owner)))
        for m, (name, _) in enumerate(chunk):
            out[name] = actions[m * seeds:(m + 1) * seeds]
    return out


def unnormalize(policy, inputs, chunks):
    flat = chunks.reshape(-1, chunks.shape[-1])
    raw = policy.policy._output_transform({"state": np.asarray(inputs["state"]), "actions": flat})["actions"]
    return np.asarray(raw).reshape(*chunks.shape[:-1], -1)


def cache_methods(policy, obs, entry, caches, inputs, record, names):
    extra, plan = {}, {}
    cond = caches["cond"]
    tokens = cond["mask"].shape[1]
    layout = kv_tools.token_layout(tokens)
    layers = np.ones(cond["k"].shape[0], dtype=bool)
    pair = [SCALE, 1.0 - SCALE]
    target = f"cand:{entry.get('scene_prompt')}"
    if target in caches and target != f"cand:{obs['prompt']}":
        for route in ("image", "text"):
            extra[f"route_{route}"] = kv_tools.splice(cond, caches[target], kv_tools.token_mask(layout[route], tokens), layers)
            plan[f"route{'img' if route == 'image' else 'txt'}-step"] = (["cond", f"route_{route}"], pair)
        mates = [f"cand:{instruction(o)}" for o in entry["spot_mates"]]
        mates = [m for m in mates if m != f"cand:{obs['prompt']}"]
        lengths = [int(caches[m]["len"][0]) for m in mates]
        mode = max(sorted(set(lengths)), key=lengths.count)
        extra["centroid"] = kv_tools.mean_cache([caches[m] for m, n in zip(mates, lengths) if n == mode])
        plan["spotcentroid-step"] = (["cond", "centroid"], pair)
    scores = kv_tools.binding_map(cond, caches["generic"])
    for k in (4, 8, 16):
        extra[f"bind{k}"] = policy.cache(inputs, kv_tools.mask_patches(scores, k, num_tokens=tokens))
        plan[f"bindmask{k}-step"] = (["cond", f"bind{k}"], pair)
    instructed = entry.get("instructed")
    body = instructed.replace(" ", "_") + "_1" if instructed else None
    if body in names:
        patches = kv_tools.object_patches(record["patches"][names.index(body)])
        extra["seg"] = policy.cache(inputs, kv_tools.keep_from_patches(patches, num_tokens=tokens))
        plan["segmask-step"] = (["cond", "seg"], pair)
    return extra, plan, scores


def probe_task(policy, sample, path, out_dir, seeds, limit, phases):
    out = out_dir / path.name
    if out.exists():
        return
    data = np.load(path, allow_pickle=False)
    entry = V2["tasks"][str(data["task_key"])]
    names = [str(n) for n in data["names"]]
    prompt = entry["prompt"]
    model = policy.policy._model
    noise = jax.random.normal(jax.random.key(11), (seeds, model.action_horizon, model.action_dim))
    keep = [i for i in range(len(data["episode"])) if data["episode"][i] < limit and data["phase"][i] in phases]
    results, maps = {}, []
    for i in keep:
        record = {k: data[k][i] for k in ("image", "wrist", "state", "empty_image", "empty_wrist", "patches")}
        obs = {"observation/image": record["image"], "observation/wrist_image": record["wrist"],
               "observation/state": record["state"], "prompt": prompt}
        prepared = branches(policy, obs, entry, record)
        caches = {name: policy.cache(inputs) for name, inputs in prepared.items()}
        plan = methods(entry, prompt, list(caches))
        extra, cache_plan, scores = cache_methods(policy, obs, entry, caches, prepared["cond"], record, names)
        caches.update(extra)
        plan.update(cache_plan)
        chunks = run_groups(policy, sample, policy.batch([prepared["cond"]]), caches, plan, noise)
        for name, value in chunks.items():
            results.setdefault(name, []).append(value[..., : serve_multi.REAL_DIMS])
        maps.append(scores)
    arrays = {f"norm/{name}": np.stack(v) for name, v in results.items()}
    inputs = policy.prepare({"observation/image": data["image"][0], "observation/wrist_image": data["wrist"][0],
                             "observation/state": data["state"][0], "prompt": prompt})
    full = {name: np.concatenate([value, np.zeros((*value.shape[:-1], model.action_dim - value.shape[-1]))], -1)
            for name, value in arrays.items()}
    raw = {name.replace("norm/", "raw/"): unnormalize(policy, inputs, value.astype(np.float32)) for name, value in full.items()}
    np.savez_compressed(out, **arrays, **raw, binding=np.stack(maps), index=np.array(keep), episode=data["episode"][keep],
                        phase=data["phase"][keep], positions=data["positions"][keep], eef=data["eef"][keep],
                        patches=data["patches"][keep], names=data["names"], task_key=data["task_key"], prompt=prompt)
    print(f"{out.name}: {len(keep)} states, {len(results)} methods", flush=True)


def main():
    global GROUP_BATCH
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs", default=str(HERE / "obs"))
    parser.add_argument("--out", default=str(HERE / "chunks"))
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--phases", default="0,20,40")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--batch", type=int, default=GROUP_BATCH)
    args = parser.parse_args()
    GROUP_BATCH = args.batch
    shard, shards = map(int, args.shard.split("/"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = serve_multi.Pi05Multi()
    sample = nnx_utils.module_jit(types.MethodType(kv_tools.sample_groups, policy.policy._model))
    paths = sorted(pathlib.Path(args.obs).glob("*.npz"))
    for path in paths[shard::shards]:
        probe_task(policy, sample, path, out_dir, args.seeds, args.limit, [int(p) for p in args.phases.split(",")])


if __name__ == "__main__":
    main()
