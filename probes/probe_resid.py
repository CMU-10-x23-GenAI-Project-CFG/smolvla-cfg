import argparse
import io
import json
import pathlib
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "policy_server" / "pi05_cf"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import kv_tools  # noqa: E402
import serve_multi  # noqa: E402
from openpi.shared import nnx_utils  # noqa: E402
import probe  # noqa: E402
import resid  # noqa: E402
import sae  # noqa: E402
from probe import instruction  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
V2 = serve_multi.V2
OBJECTS = sorted(V2["trained_spot"])
GENERIC = "pick up the object and place it in the basket"
LAYERS = (5, 11)
DATASET = "physical-intelligence/libero"
CFG_SCALES = (1.0, 3.0)
CAA_SCALES = (2.0, 8.0)
FEATURE_SCALES = (0.5, 2.0)


def body(obj):
    return obj.replace(" ", "_") + "_1"


def observation(data, i, prompt=""):
    return {"observation/image": data["image"][i], "observation/wrist_image": data["wrist"][i],
            "observation/state": data["state"][i], "prompt": prompt}


def verify(policy, tool, obs_dir):
    path = sorted(pathlib.Path(obs_dir).glob("*.npz"))[0]
    data = np.load(path)
    inputs = policy.prepare(observation(data, 0, str(data["prompt"])))
    normal = policy.cache(inputs)
    manual, _ = tool.states(tool.prefix([inputs]))
    report = {}
    for part in ("k", "v"):
        a = np.asarray(jnp.asarray(normal[part]).astype(jnp.float32))
        b = np.asarray(jnp.asarray(manual[part]).astype(jnp.float32))
        report[part] = float(np.linalg.norm(a - b) / np.linalg.norm(a))
    model = policy.policy._model
    sample = nnx_utils.module_jit(types.MethodType(kv_tools.sample_groups, model))
    noise = jax.random.normal(jax.random.key(11), (4, model.action_horizon, model.action_dim))
    chunks = probe.run_groups(policy, sample, policy.batch([inputs]), {"normal": normal, "manual": manual},
                              {"normal": (["normal"], [1.0]), "manual": (["manual"], [1.0])}, noise)
    real = {name: value[..., : serve_multi.REAL_DIMS] for name, value in chunks.items()}
    report["chunk_gap"] = float(np.abs(real["normal"] - real["manual"]).max())
    report["chunk_scale"] = float(np.abs(real["normal"]).max())
    report["mask_equal"] = bool(np.array_equal(np.asarray(normal["mask"]), np.asarray(manual["mask"])))
    report["passed"] = report["k"] < 0.02 and report["v"] < 0.02 and report["mask_equal"]
    print(json.dumps(report), flush=True)
    return report


def fetch(root, per_task):
    from huggingface_hub import snapshot_download

    base = pathlib.Path(snapshot_download(DATASET, repo_type="dataset", allow_patterns=["meta/*"]))
    info = json.loads((base / "meta" / "info.json").read_text())
    chosen, seen = [], {}
    for line in (base / "meta" / "episodes.jsonl").read_text().splitlines():
        item = json.loads(line)
        task = item["tasks"][0]
        if seen.get(task, 0) < per_task:
            seen[task] = seen.get(task, 0) + 1
            chosen.append(int(item["episode_index"]))
    files = [info["data_path"].format(episode_chunk=e // info["chunks_size"], episode_index=e) for e in chosen]
    snapshot_download(DATASET, repo_type="dataset", allow_patterns=files, max_workers=8)
    root.mkdir(parents=True, exist_ok=True)
    (root / "episodes.json").write_text(json.dumps({"files": files, "tasks": len(seen), "episodes": len(chosen)}) + "\n")
    print(f"{len(chosen)} episodes from {len(seen)} tasks", flush=True)


def frames(root, shard, shards):
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from PIL import Image

    base = pathlib.Path(snapshot_download(DATASET, repo_type="dataset", allow_patterns=["meta/*"]))
    tasks = {}
    for line in (base / "meta" / "tasks.jsonl").read_text().splitlines():
        item = json.loads(line)
        tasks[int(item["task_index"])] = item["task"]

    def picture(cell):
        return np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))

    for name in json.loads((root / "episodes.json").read_text())["files"][shard::shards]:
        for row in pq.read_table(base / name).to_pylist():
            yield {"episode": int(row["episode_index"]), "frame": int(row["frame_index"]),
                   "obs": {"observation/image": picture(row["image"]), "observation/wrist_image": picture(row["wrist_image"]),
                           "observation/state": np.asarray(row["state"], dtype=np.float32),
                           "prompt": tasks[int(row["task_index"])]}}


def collect(policy, tool, root, out_dir, shard, shards, batch, limit):
    out = out_dir / f"shard_{shard:02d}_of_{shards:02d}.npz"
    if out.exists():
        return
    rows = {f"{pool}{layer}": [] for pool in ("all", "base") for layer in LAYERS}
    episode, frame, pending = [], [], []

    def flush():
        if not pending:
            return
        inputs = [policy.prepare(item["obs"]) for item in pending]
        while len(inputs) < batch:
            inputs.append(inputs[-1])
        prefix = tool.prefix(inputs)
        _, states = tool.states(prefix, taps=LAYERS, stop=max(LAYERS))
        base = jnp.zeros_like(prefix[1]).at[:, resid.BASE].set(True)
        for layer in LAYERS:
            rows[f"all{layer}"].append(np.asarray(tool.pool(states[layer], prefix[1]))[: len(pending)].astype(np.float16))
            rows[f"base{layer}"].append(np.asarray(tool.pool(states[layer], base))[: len(pending)].astype(np.float16))
        episode.extend(item["episode"] for item in pending)
        frame.extend(item["frame"] for item in pending)
        pending.clear()

    for count, item in enumerate(frames(root, shard, shards)):
        if limit and count >= limit:
            break
        pending.append(item)
        if len(pending) == batch:
            flush()
            if (count + 1) % (50 * batch) == 0:
                print(f"shard {shard}: {count + 1} frames", flush=True)
    flush()
    np.savez_compressed(out, **{name: np.concatenate(value) for name, value in rows.items()},
                        episode=np.array(episode), frame=np.array(frame))
    print(f"{out.name}: {len(episode)} frames, {len(set(episode))} episodes", flush=True)


def names(policy, tool, paths, out_dir, limit):
    prompts = [GENERIC] + [instruction(obj) for obj in OBJECTS]
    for path in paths:
        out = out_dir / path.name
        if out.exists():
            continue
        data = np.load(path)
        keep = [i for i in range(len(data["episode"])) if data["episode"][i] < limit and data["phase"][i] == 0]
        rows = {f"{pool}{layer}": [] for pool in ("all", "base") for layer in LAYERS}
        norms = []
        for i in keep:
            inputs = [policy.prepare(observation(data, i, prompt)) for prompt in prompts]
            prefix = tool.prefix(inputs)
            _, states = tool.states(prefix, taps=LAYERS, stop=max(LAYERS))
            for layer in LAYERS:
                tokens = np.asarray(states[layer][:, resid.BASE].astype(jnp.float32))
                rows[f"all{layer}"].append(np.asarray(tool.pool(states[layer], prefix[1])))
                rows[f"base{layer}"].append(tokens.astype(np.float16))
                centred = tokens - tokens.mean(-1, keepdims=True)
                norms.append(float(np.linalg.norm(centred, axis=-1).mean()))
        np.savez_compressed(out, **{name: np.stack(value) for name, value in rows.items()}, patches=data["patches"][keep],
                            positions=data["positions"][keep], names=data["names"], objects=np.array(OBJECTS),
                            task_key=data["task_key"], suite=str(data["suite"]),
                            norms=np.array(norms).reshape(len(keep), len(LAYERS)))
        print(f"{out.name}: {len(keep)} states x {len(prompts)} prompts", flush=True)


def spot_split(means):
    import itertools

    total = ((means - means.mean()) ** 2).sum()
    if total <= 0:
        return 0.0, 0.0
    index = np.arange(len(OBJECTS))
    truth = np.array([V2["trained_spot"][obj] == "A" for obj in OBJECTS])

    def eta(mask):
        a, b = means[mask], means[~mask]
        between = len(a) * (a.mean() - means.mean()) ** 2 + len(b) * (b.mean() - means.mean()) ** 2
        return between / total

    scores = [eta(np.isin(index, combo)) for combo in itertools.combinations(index, 5) if 0 in combo]
    real = eta(truth)
    return float(real), float(np.mean(np.array(scores) >= real - 1e-12))


def directions(root):
    files = sorted((root / "names").glob("*.npz"))
    data = [np.load(path) for path in files]
    standard = [d for d in data if str(d["suite"]) == "libero_object"]
    out, summary = {}, {}
    for layer in LAYERS:
        pooled = np.concatenate([d[f"all{layer}"] for d in data]).astype(np.float32)
        usual = np.concatenate([d[f"all{layer}"] for d in standard]).astype(np.float32)
        out[f"caa{layer}"] = (usual[:, 1:] - usual[:, :1]).mean(0)
        out[f"norm{layer}"] = np.float32(np.mean([d["norms"][:, LAYERS.index(layer)].mean() for d in data]))
        model = dict(np.load(root / f"sae_all{layer}.npz"))
        params = {name: model[name] for name in ("enc", "dec", "pre")}
        acts = sae.activations(params, pooled.reshape(-1, pooled.shape[-1]), int(model["k"])).reshape(*pooled.shape[:2], -1)
        by_name = acts[:, 1:]
        name_gain = np.stack([by_name[:, j].mean(0) - np.delete(by_name, j, axis=1).mean((0, 1))
                              for j in range(len(OBJECTS))])
        present = np.array([[body(obj) in [str(n) for n in d["names"]] for obj in OBJECTS]
                            for d in data for _ in range(len(d[f"all{layer}"]))])
        generic = acts[:, 0]
        seen_gain = np.nan_to_num(np.stack([generic[present[:, j]].mean(0) - generic[~present[:, j]].mean(0)
                                            for j in range(len(OBJECTS))]), nan=-1.0)
        out[f"name_feature{layer}"] = name_gain.argmax(1)
        out[f"seen_feature{layer}"] = seen_gain.argmax(1)
        out[f"name_dir{layer}"] = params["dec"][:, name_gain.argmax(1)].T
        out[f"seen_dir{layer}"] = params["dec"][:, seen_gain.argmax(1)].T
        scene_mean = by_name.mean(0)
        within = by_name.var(0, ddof=1).mean(0) / len(by_name)
        ratio = scene_mean.var(0, ddof=1) / np.maximum(within, 1e-12)
        sensitive = np.flatnonzero((ratio > 3.4) & (scene_mean.max(0) > 0.01))
        splits = [spot_split(scene_mean[:, f]) for f in sensitive]
        general = model["stat_p_general"][sensitive] >= 0.5
        summary[f"layer{layer}"] = {
            "name_sensitive_features": int(len(sensitive)),
            "spot_separating": int(sum(rank <= 0.05 for _, rank in splits)),
            "mean_eta_spot": float(np.mean([e for e, _ in splits])) if splits else None,
            "sensitive_and_general": int(general.sum()),
            "name_features": {obj: int(out[f"name_feature{layer}"][j]) for j, obj in enumerate(OBJECTS)},
            "seen_features": {obj: int(out[f"seen_feature{layer}"][j]) for j, obj in enumerate(OBJECTS)},
            "name_feature_gain": {obj: float(name_gain[j].max()) for j, obj in enumerate(OBJECTS)},
            "seen_feature_gain": {obj: float(seen_gain[j].max()) for j, obj in enumerate(OBJECTS)},
            "name_feature_p_general": {obj: float(model["stat_p_general"][out[f"name_feature{layer}"][j]])
                                       for j, obj in enumerate(OBJECTS)},
        }
        patch_model = dict(np.load(root / f"sae_patch{layer}.npz"))
        patch_params = {name: patch_model[name] for name in ("enc", "dec", "pre")}
        features = patch_params["enc"].shape[0]
        on, off, counts = np.zeros((len(OBJECTS), features)), np.zeros((len(OBJECTS), features)), np.zeros(len(OBJECTS))
        encode = sae.encoder(patch_params, int(patch_model["k"]))
        for d in data:
            scene = [str(n) for n in d["names"]]
            tokens = d[f"base{layer}"]
            for s in range(len(tokens)):
                flat = jnp.asarray(tokens[s].reshape(-1, tokens.shape[-1]), dtype=jnp.float32)
                z = np.asarray(encode(flat)).reshape(tokens.shape[1], tokens.shape[2], features)
                for j, obj in enumerate(OBJECTS):
                    if body(obj) not in scene:
                        continue
                    mask = kv_tools.object_patches(d["patches"][s][scene.index(body(obj))]).reshape(-1)
                    if not mask.any():
                        continue
                    on[j] += z[1 + j][mask].mean(0)
                    off[j] += np.delete(z[1:], j, axis=0)[:, mask].mean((0, 1))
                    counts[j] += 1
        bind_gain = (on - off) / np.maximum(counts, 1)[:, None]
        out[f"bind_feature{layer}"] = bind_gain.argmax(1)
        out[f"bind_dir{layer}"] = patch_params["dec"][:, bind_gain.argmax(1)].T
        summary[f"layer{layer}"]["bind_features"] = {obj: int(out[f"bind_feature{layer}"][j]) for j, obj in enumerate(OBJECTS)}
        summary[f"layer{layer}"]["bind_feature_gain"] = {obj: float(bind_gain[j].max()) for j, obj in enumerate(OBJECTS)}
    np.savez_compressed(root / "directions.npz", **out, objects=np.array(OBJECTS))
    (root / "directions.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary)[:2000], flush=True)


def arms(tool, prefixes, taps, vectors, obj, patch_mask):
    tokens = prefixes["x"][0].shape[1]
    width = prefixes["x"][0].shape[-1]
    image = np.zeros((1, tokens, 1), dtype=np.float32)
    image[:, :768] = 1.0
    patches = np.zeros((1, tokens, 1), dtype=np.float32)
    patches[0, np.flatnonzero(patch_mask), 0] = 1.0
    j = OBJECTS.index(obj)
    plan = []
    for layer in LAYERS:
        x = np.asarray(taps["x"][layer].astype(jnp.float32))
        for other, label in (("generic", "cfg-generic"), ("neg", "cfg-negative")):
            if other not in taps:
                continue
            gap = (x - np.asarray(taps[other][layer].astype(jnp.float32))) * image
            for scale in CFG_SCALES:
                plan.append((f"{label}@{layer}|a{scale:g}|instr", "x", layer, scale * gap))
        unit = float(vectors[f"norm{layer}"])
        wide = np.ones((1, tokens, 1), dtype=np.float32)
        for prompt in ("x", "generic"):
            tag = "instr" if prompt == "x" else "generic"
            for scale in CAA_SCALES:
                plan.append((f"caa@{layer}|a{scale:g}|{tag}", prompt, layer,
                             scale * vectors[f"caa{layer}"][j].reshape(1, 1, width) * wide))
            for kind in ("name", "seen"):
                for scale in FEATURE_SCALES:
                    plan.append((f"sae-{kind}@{layer}|c{scale:g}|{tag}", prompt, layer,
                                 scale * unit * vectors[f"{kind}_dir{layer}"][j].reshape(1, 1, width) * wide))
            for scale in FEATURE_SCALES:
                plan.append((f"patch-bind@{layer}|c{scale:g}|{tag}", prompt, layer,
                             scale * unit * vectors[f"bind_dir{layer}"][j].reshape(1, 1, width) * patches))
    return plan


def steer(policy, tool, sample, path, out_dir, vectors, seeds, limit):
    out = out_dir / path.name
    if out.exists():
        return
    data = np.load(path)
    entry = V2["tasks"][str(data["task_key"])]
    scene = [str(n) for n in data["names"]]
    obj = entry["instructed"]
    model = policy.policy._model
    noise = jax.random.normal(jax.random.key(11), (seeds, model.action_horizon, model.action_dim))
    keep = [i for i in range(len(data["episode"])) if data["episode"][i] < limit and data["phase"][i] == 0]
    results = {}
    for i in keep:
        prompts = {"x": entry["prompt"], "generic": entry["nulls"]["generic"], "neg": entry["nulls"]["negative"]}
        inputs = {name: policy.prepare(observation(data, i, prompt)) for name, prompt in prompts.items()}
        prefixes = {name: tool.prefix([value]) for name, value in inputs.items()}
        caches, taps = {}, {}
        for name, prefix in prefixes.items():
            caches[name], taps[name] = tool.states(prefix, taps=LAYERS)
        mask = np.zeros(prefixes["x"][0].shape[1], dtype=bool)
        mask[:256] = kv_tools.object_patches(data["patches"][i][scene.index(body(obj))]).reshape(-1)
        plan = {name: ([name], [1.0]) for name in caches}
        plan["negative-step"] = (["x", "neg"], [probe.SCALE, 1.0 - probe.SCALE])
        for name, base, layer, delta in arms(tool, prefixes, taps, vectors, obj, mask):
            caches[name], _ = tool.states(prefixes[base], delta=delta, layer=layer)
            plan[name] = ([name], [1.0])
        chunks = probe.run_groups(policy, sample, policy.batch([inputs["x"]]), caches, plan, noise)
        for name, value in chunks.items():
            results.setdefault(name, []).append(value[..., : serve_multi.REAL_DIMS])
    arrays = {f"norm/{name}": np.stack(value) for name, value in results.items()}
    first = policy.prepare(observation(data, 0, entry["prompt"]))
    full = {name: np.concatenate([value, np.zeros((*value.shape[:-1], model.action_dim - value.shape[-1]))], -1)
            for name, value in arrays.items()}
    raw = {name.replace("norm/", "raw/"): probe.unnormalize(policy, first, value.astype(np.float32))
           for name, value in full.items()}
    np.savez_compressed(out, **arrays, **raw, episode=data["episode"][keep], positions=data["positions"][keep],
                        eef=data["eef"][keep], names=data["names"], task_key=data["task_key"], instructed=obj)
    print(f"{out.name}: {len(keep)} states, {len(results)} arms", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "verify", "data", "names", "directions", "steer"])
    parser.add_argument("--per-task", type=int, default=15)
    parser.add_argument("--root", default=str(HERE / "resid"))
    parser.add_argument("--obs", default=str(HERE / "obs_place"))
    parser.add_argument("--standard", default=str(HERE / "obs"))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    root = pathlib.Path(args.root)
    shard, shards = map(int, args.shard.split("/"))
    if args.action == "fetch":
        fetch(root, args.per_task)
        return
    if args.action == "directions":
        directions(root)
        return
    policy = serve_multi.Pi05Multi()
    tool = resid.Resid(policy)
    plain = sorted(pathlib.Path(args.obs).glob("*@plain.npz"))
    if args.action == "verify":
        raise SystemExit(0 if verify(policy, tool, args.obs)["passed"] else 1)
    if args.action == "data":
        (root / "data").mkdir(parents=True, exist_ok=True)
        collect(policy, tool, root, root / "data", shard, shards, args.batch, args.frames)
    if args.action == "names":
        (root / "names").mkdir(parents=True, exist_ok=True)
        usual = sorted(pathlib.Path(args.standard).glob("libero_object_t*.npz"))
        names(policy, tool, (plain + usual)[shard::shards], root / "names", args.limit)
    if args.action == "steer":
        (root / "steer").mkdir(parents=True, exist_ok=True)
        vectors = dict(np.load(root / "directions.npz"))
        sample = nnx_utils.module_jit(types.MethodType(kv_tools.sample_groups, policy.policy._model))
        for path in plain[shard::shards]:
            steer(policy, tool, sample, path, root / "steer", vectors, args.seeds, args.limit)


if __name__ == "__main__":
    main()
