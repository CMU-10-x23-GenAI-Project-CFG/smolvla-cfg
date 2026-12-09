import argparse
import itertools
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
from openpi.models import gemma  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.models.tokenizer import PaligemmaTokenizer  # noqa: E402
from openpi.shared import download  # noqa: E402
from openpi.shared import nnx_utils  # noqa: E402
from openpi.training import config as _config  # noqa: E402
import probe  # noqa: E402
from probe import instruction  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
V2 = serve_multi.V2
REAL = 2 * kv_tools.IMAGE_TOKENS
STATE_DIMS = 8
STYLES = ("state", "plain")
PARTS = ("k", "v")
BANDS = {"0-5": range(0, 6), "6-11": range(6, 12), "12-17": range(12, 18), "all": range(18)}
SPLICES = {"V": "V", "KV": "KV"}
FIELDS = ("image", "wrist", "state", "patches", "episode", "phase", "positions", "eef")


class Pair:
    def __init__(self):
        self.policy = serve_multi.Pi05Multi()
        params = _model.restore_params(download.maybe_download("gs://openpi-assets/checkpoints/pi05_base") / "params",
                                       dtype=jnp.bfloat16)
        self.base = _config.get_config("pi05_libero").model.load(params)
        self.base_prefix = nnx_utils.module_jit(types.MethodType(kv_tools.prefix_cache, self.base))
        self.tokenizer = PaligemmaTokenizer(200)
        self.sample = nnx_utils.module_jit(types.MethodType(kv_tools.sample_groups, self.policy.policy._model))

    def base_inputs(self, inputs, prompt, style):
        if style == "plain":
            return inputs
        tokens, mask = self.tokenizer.tokenize(prompt, np.asarray(inputs["state"])[:STATE_DIMS])
        return {**inputs, "tokenized_prompt": tokens, "tokenized_prompt_mask": mask}

    def base_cache(self, inputs, prompt, style):
        return self.base_prefix(self.policy.batch([self.base_inputs(inputs, prompt, style)]), jnp.ones((1, 1), dtype=bool))

    def caches(self, obs, prompt):
        inputs = self.policy.prepare(obs, prompt)
        return inputs, self.policy.cache(inputs), {style: self.base_cache(inputs, prompt, style) for style in STYLES}


def rotate(x, sign):
    positions = sign * jnp.arange(x.shape[2], dtype=jnp.float32)
    return jax.vmap(lambda layer: gemma._apply_rope(layer, positions=jnp.broadcast_to(positions[None], layer.shape[:2])))(x)


def image_block(cache, part):
    assert bool(np.asarray(cache["mask"])[:, :REAL].all())
    block = jnp.asarray(cache[part])[:, :, :REAL].astype(jnp.float32)
    return rotate(block, -1.0) if part == "k" else block


def flat(cache, part):
    block = image_block(cache, part)
    return block.reshape(block.shape[0], -1, block.shape[-1])


def moments(a, b):
    out = {"n": np.float64(a.shape[1]), "sa": a.sum(1), "sb": b.sum(1), "sab": jnp.einsum("ltd,lte->lde", a, b),
           "saa": jnp.einsum("ltd,lte->lde", a, a)}
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def solve(m):
    n = m["n"]
    mua, mub = m["sa"] / n, m["sb"] / n
    cross = m["sab"] - n * mua[:, :, None] * mub[:, None, :]
    u, s, vt = np.linalg.svd(cross)
    spread = np.trace(m["saa"], axis1=1, axis2=2) - n * (mua * mua).sum(1)
    return {"q": u @ vt, "scale": s.sum(1) / spread, "mua": mua, "mub": mub}


def solve_linear(m, ridge=1e-3):
    n = m["n"]
    mua, mub = m["sa"] / n, m["sb"] / n
    cross = m["sab"] - n * mua[:, :, None] * mub[:, None, :]
    inner = m["saa"] - n * mua[:, :, None] * mua[:, None, :]
    dim = inner.shape[-1]
    damp = ridge * np.trace(inner, axis1=1, axis2=2)[:, None, None] / dim * np.eye(dim)
    return {"q": np.linalg.solve(inner + damp, cross), "scale": np.ones(len(mua)), "mua": mua, "mub": mub}


def apply_map(a, m):
    centred = a - jnp.asarray(m["mua"], dtype=jnp.float32)[:, None, :]
    moved = jnp.einsum("ltd,lde->lte", centred, jnp.asarray(m["q"], dtype=jnp.float32))
    return moved * jnp.asarray(m["scale"], dtype=jnp.float32)[:, None, None] + jnp.asarray(m["mub"], dtype=jnp.float32)[:, None, :]


def mapped_cache(cache, maps):
    out = dict(cache)
    for part in PARTS:
        block = image_block(cache, part)
        moved = apply_map(block.reshape(block.shape[0], -1, block.shape[-1]), maps[part]).reshape(block.shape)
        if part == "k":
            moved = rotate(moved, 1.0)
        full = jnp.asarray(cache[part])
        out[part] = jnp.concatenate([moved.astype(full.dtype), full[:, :, REAL:]], axis=2)
    return out


def read(path):
    data = np.load(path, allow_pickle=False)
    entry = V2["tasks"][str(data["task_key"])]
    return entry, {k: data[k] for k in FIELDS}, [str(n) for n in data["names"]]


def pick(arrays, parity, limit, phases):
    chosen = [i for i in range(len(arrays["episode"])) if arrays["episode"][i] % 2 == parity
              and arrays["episode"][i] < 2 * limit and arrays["phase"][i] in phases]
    return chosen


def observation(arrays, i):
    return {"observation/image": arrays["image"][i], "observation/wrist_image": arrays["wrist"][i],
            "observation/state": arrays["state"][i], "prompt": ""}


def fit(pair, paths, out, limit, phases):
    sums = {}
    for path in paths:
        entry, arrays, _ = read(path)
        for i in pick(arrays, 0, limit, phases):
            _, own, others = pair.caches(observation(arrays, i), entry["prompt"])
            for style, part in itertools.product(STYLES, PARTS):
                m = moments(flat(others[style], part), flat(own, part))
                total = sums.setdefault((style, part), {k: np.zeros_like(v) for k, v in m.items()})
                for k, v in m.items():
                    total[k] += v
        print(f"fit {path.name}", flush=True)
    maps = {key: {"mapped": solve(m), "linear": solve_linear(m)} for key, m in sums.items()}
    errors = {key: np.zeros((4, maps[key]["mapped"]["q"].shape[0])) for key in maps}
    for path in paths:
        entry, arrays, _ = read(path)
        for i in pick(arrays, 1, limit, phases):
            _, own, others = pair.caches(observation(arrays, i), entry["prompt"])
            for (style, part), kinds in maps.items():
                a, b = flat(others[style], part), flat(own, part)
                centre = jnp.asarray(kinds["mapped"]["mub"], dtype=jnp.float32)[:, None, :]
                rows = [((b - apply_map(a, kinds["mapped"])) ** 2).sum((1, 2)), ((b - a) ** 2).sum((1, 2)),
                        ((b - centre) ** 2).sum((1, 2)), ((b - apply_map(a, kinds["linear"])) ** 2).sum((1, 2))]
                errors[(style, part)] += np.asarray(jnp.stack(rows), dtype=np.float64)
        print(f"score {path.name}", flush=True)
    arrays = {}
    for (style, part), kinds in maps.items():
        for kind, m in kinds.items():
            for name, value in m.items():
                arrays[f"{style}/{part}/{kind}/{name}"] = value
        arrays[f"{style}/{part}/errors"] = errors[(style, part)]
    np.savez_compressed(out, **arrays)


def load_maps(path):
    data = np.load(path)
    return {style: {kind: {part: {name: data[f"{style}/{part}/{kind}/{name}"] for name in ("q", "scale", "mua", "mub")}
                           for part in PARTS} for kind in ("mapped", "linear")} for style in STYLES}


def bind(pair, paths, out, limit):
    for path in paths:
        entry, arrays, names = read(path)
        target = out / path.name
        if entry["suite"] != "libero_cf_object" or target.exists():
            continue
        chosen = pick(arrays, 1, limit, [0]) + pick(arrays, 0, limit, [0])
        rows = []
        for i in chosen[:limit]:
            obs = observation(arrays, i)
            _, own, others = pair.caches(obs, entry["prompt"])
            _, generic, generic_others = pair.caches(obs, entry["nulls"]["generic"])
            variants = [(own, generic)] + [(others[s], generic_others[s]) for s in STYLES]
            rows.append([[kv_tools.binding_map(a, b, part) for part in PARTS] for a, b in variants])
        np.savez_compressed(target, binding=np.array(rows), patches=arrays["patches"][chosen[:limit]],
                            names=np.array(names), task_key=str(np.load(path)["task_key"]),
                            variants=np.array(["libero", *[f"base {s}" for s in STYLES]]))
        print(f"bind {path.name}: {len(rows)} states", flush=True)


def body(obj):
    return obj.replace(" ", "_") + "_1"


def object_name(prompt):
    return prompt[len("pick up the "):-len(" and place it in the basket")]


def arms(own, others, maps, entry, prompt, names, patches, sp, rng, guided):
    tokens = own["mask"].shape[1]
    layout = kv_tools.token_layout(tokens)
    sets = {"image": np.arange(REAL), "base": layout["base"]}
    target = body(object_name(prompt))
    if target in names:
        cells = np.flatnonzero(kv_tools.object_patches(patches[names.index(target)]).reshape(-1))
        if len(cells):
            sets["object"] = cells
    caches, plan = {"x": own}, {"x": (["x"], [1.0]), "self": (["x"], [1.0])}
    sources = {(style, "direct"): others[style] for style in STYLES}
    sources.update({(style, "mapped"): mapped_cache(others[style], maps[style]["mapped"]) for style in STYLES})
    sources[("state", "linear")] = mapped_cache(others["state"], maps["state"]["linear"])
    for (style, kind), source in sources.items():
        for band, part, name in itertools.product(BANDS if style == "state" else ["all"], SPLICES, sets):
            key = f"{style}|{kind}|{name}|{band}|{part}"
            caches[key] = kv_tools.splice(own, source, kv_tools.token_mask(sets[name], tokens),
                                          kv_tools.layer_mask(BANDS[band]), part)
            plan[key] = ([key], [1.0])
    if kv_tools.same_layout(own, others["plain"]):
        positions = layout["text"][0] + kv_tools.name_tokens(sp, prompt, object_name(prompt))
        for band, part in itertools.product(BANDS, SPLICES):
            key = f"plain|direct|name|{band}|{part}"
            caches[key] = kv_tools.splice(own, others["plain"], kv_tools.token_mask(positions, tokens),
                                          kv_tools.layer_mask(BANDS[band]), part)
            plan[key] = ([key], [1.0])
    for j in range(3):
        key = f"state|mapped|image|random{j}|KV"
        layers = sorted(rng.choice(18, 6, replace=False).tolist())
        caches[key] = kv_tools.splice(own, sources[("state", "mapped")], kv_tools.token_mask(sets["image"], tokens),
                                      kv_tools.layer_mask(layers), "KV")
        plan[key] = ([key], [1.0])
    if guided:
        for key in ("state|mapped|image|all|KV", "state|mapped|image|all|V", "state|direct|image|all|KV",
                    "state|mapped|object|all|KV", "state|mapped|image|12-17|KV", "state|linear|image|all|KV",
                    "state|linear|image|12-17|KV"):
            if key in caches:
                plan[f"cfg:{key}"] = ([key, "x"], [2.0, -1.0])
    return caches, plan


def swap(pair, path, out_dir, maps, seeds, limit, fidelity_limit):
    out = out_dir / path.name
    if out.exists():
        return
    entry, arrays, names = read(path)
    sp = pair.tokenizer._tokenizer
    model = pair.policy.policy._model
    noise = jax.random.normal(jax.random.key(11), (seeds, model.action_horizon, model.action_dim))
    if entry["suite"] == "libero_cf_object":
        conditions = {"instr": (entry["prompt"], entry["scene_prompt"], limit),
                      "trained": (entry["scene_prompt"], entry["prompt"], fidelity_limit)}
    else:
        conditions = {"own": (entry["prompt"], instruction(entry["absent_other"][0]), fidelity_limit)}
    saved = {}
    for condition, (prompt, other, count) in conditions.items():
        chosen = pick(arrays, 1, count, [0])
        results = {}
        rng = np.random.default_rng(0)
        for i in chosen:
            obs = observation(arrays, i)
            inputs, own, others = pair.caches(obs, prompt)
            caches, plan = arms(own, others, maps, entry, prompt, names, arrays["patches"][i], sp, rng,
                                condition == "instr")
            caches["alt"] = pair.policy.cache(pair.policy.prepare(obs, other))
            plan["alt"] = (["alt"], [1.0])
            chunks = probe.run_groups(pair.policy, pair.sample, pair.policy.batch([inputs]), caches, plan, noise)
            for name, value in chunks.items():
                results.setdefault(name, []).append(value[..., : serve_multi.REAL_DIMS])
        if not chosen:
            continue
        inputs = pair.policy.prepare(observation(arrays, chosen[0]), prompt)
        complete = [name for name, rows in results.items() if len(rows) == len(chosen)]
        for name in complete:
            value = np.stack(results[name]).astype(np.float32)
            padded = np.concatenate([value, np.zeros((*value.shape[:-1], model.action_dim - value.shape[-1]), np.float32)], -1)
            saved[f"norm/{condition}/{name}"] = value
            saved[f"raw/{condition}/{name}"] = probe.unnormalize(pair.policy, inputs, padded)
        saved[f"index/{condition}"] = np.array(chosen)
        saved[f"positions/{condition}"] = arrays["positions"][chosen]
        saved[f"eef/{condition}"] = arrays["eef"][chosen]
        print(f"swap {path.name} {condition}: {len(chosen)} states, {len(complete)} arms", flush=True)
    np.savez_compressed(out, **saved, names=np.array(names), task_key=str(np.load(path)["task_key"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fit", "bind", "swap"])
    parser.add_argument("--obs", default=str(HERE / "obs"))
    parser.add_argument("--out", default=str(HERE / "transplant"))
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--fidelity-limit", type=int, default=10)
    parser.add_argument("--phases", default="0,20,40")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--batch", type=int, default=probe.GROUP_BATCH)
    args = parser.parse_args()
    probe.GROUP_BATCH = args.batch
    out = pathlib.Path(args.out)
    (out / "bind").mkdir(parents=True, exist_ok=True)
    (out / "swap").mkdir(parents=True, exist_ok=True)
    paths = sorted(pathlib.Path(args.obs).glob("*.npz"))
    shard, shards = map(int, args.shard.split("/"))
    pair = Pair()
    if args.action == "fit":
        fit(pair, paths, out / "maps.npz", args.limit, [int(p) for p in args.phases.split(",")])
    elif args.action == "bind":
        bind(pair, paths[shard::shards], out / "bind", args.limit)
    else:
        maps = load_maps(out / "maps.npz")
        for path in paths[shard::shards]:
            swap(pair, path, out / "swap", maps, args.seeds, args.limit, args.fidelity_limit)


if __name__ == "__main__":
    main()
