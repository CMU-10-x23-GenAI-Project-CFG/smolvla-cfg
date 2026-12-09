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
from openpi.models.tokenizer import PaligemmaTokenizer  # noqa: E402
from openpi.shared import nnx_utils  # noqa: E402
import probe  # noqa: E402
from probe import instruction  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
V2 = serve_multi.V2
SPOT = V2["trained_spot"]
BANDS = {"0-5": range(0, 6), "6-11": range(6, 12), "12-17": range(12, 18), "all": range(18)}
PARTS = ("K", "V", "KV")
NOUNS = """apple banana orange lemon pear peach plum grape cherry mango melon carrot potato tomato onion garlic pepper
cucumber lettuce cabbage broccoli spinach mushroom corn bean rice bread cake cookie pie donut sandwich pizza burger
pasta noodle soup salad egg cheese butter milk cream yogurt juice water coffee tea soda beer wine honey jam sugar salt
flour oil vinegar sauce ketchup mustard cereal chocolate candy bottle can jar box bag cup mug glass plate bowl spoon
fork knife pan pot kettle lid tray basket bucket towel napkin sponge soap brush comb mirror clock watch lamp candle
book pen pencil paper notebook envelope stamp card key lock coin wallet purse phone camera radio remote battery cable
plug bulb fan heater pillow blanket sheet curtain carpet chair table desk shelf drawer cabinet door window ladder
hammer wrench screwdriver drill saw nail screw bolt tape glue rope chain wire hook scissors ruler stapler marker
eraser folder magnet ball bat racket glove helmet shoe boot sock hat scarf jacket shirt belt ring necklace bracelet
toy doll puzzle block robot kite drum guitar flute piano violin whistle bell vase flower plant leaf stone shell
feather stick cube sphere cone cylinder ramekin stove bin pouch carton sachet tin tube packet crate pallet funnel
grater ladle spatula whisk tongs peeler strainer thermos flask pitcher saucer teapot coaster""".split()


def spans(sp, prompt, name, tokens):
    layout = kv_tools.token_layout(tokens)
    text = layout["text"]
    name_tokens = text[0] + kv_tools.name_tokens(sp, prompt, name)
    count = len(sp.encode(prompt, add_bos=True)) + len(sp.encode("\n"))
    template = np.setdiff1d(text[:count], name_tokens)
    return {"text": text, "name": name_tokens, "template": template, "image": layout["image"],
            "base": layout["base"], "wrist": layout["wrist"]}, count


def partner(obj, same_spot, length, sp, exclude):
    pool = [o for o in sorted(SPOT) if o not in exclude and (SPOT[o] == SPOT[obj]) == same_spot]
    equal = [o for o in pool if len(sp.encode(o)) == length]
    return (equal or pool)[0]


def routes(policy, sample, path, out_dir, seeds, limit, phases):
    out = out_dir / path.name
    if out.exists():
        return
    data = np.load(path)
    entry = V2["tasks"][str(data["task_key"])]
    if entry["suite"] not in ("libero_cf_object", "libero_object"):
        return
    sp = PaligemmaTokenizer(200)._tokenizer
    model = policy.policy._model
    noise = jax.random.normal(jax.random.key(11), (seeds, model.action_horizon, model.action_dim))
    x_obj = entry["instructed"]
    length = len(sp.encode(x_obj))
    scene = set(entry["objects"])
    pairs = {"other_spot": partner(x_obj, False, length, sp, {x_obj}), "same_spot": partner(x_obj, True, length, sp, {x_obj})}
    keep = [i for i in range(len(data["episode"])) if data["episode"][i] < limit and data["phase"][i] in phases]
    labels, scores = None, []
    rng = np.random.default_rng(0)
    random_layers = [sorted(rng.choice(18, 6, replace=False).tolist()) for _ in range(3)]
    for i in keep:
        obs = {"observation/image": data["image"][i], "observation/wrist_image": data["wrist"][i],
               "observation/state": data["state"][i], "prompt": instruction(x_obj)}
        inputs = policy.prepare(obs)
        cache_x = policy.cache(inputs)
        tokens = cache_x["mask"].shape[1]
        sets, count_x = spans(sp, instruction(x_obj), x_obj, tokens)
        row, names = [], []
        for kind, y_obj in pairs.items():
            cache_y = policy.cache(policy.prepare(obs, instruction(y_obj)))
            equal = kv_tools.same_layout(cache_x, cache_y)
            caches = {"x": cache_x, "y": cache_y}
            plan = {"x": (["x"], [1.0]), "y": (["y"], [1.0])}
            for (token_set, band, part) in itertools.product(sets, BANDS, PARTS):
                whole = token_set == "text" and band == "all" and part == "KV"
                if not (equal or whole or token_set in ("image", "base", "wrist")):
                    continue
                key = f"{token_set}|{band}|{part}"
                caches[key] = kv_tools.splice(cache_x, cache_y, kv_tools.token_mask(sets[token_set], tokens),
                                              kv_tools.layer_mask(BANDS[band]), part)
                plan[key] = ([key], [1.0])
            caches["all|all|KV"] = kv_tools.splice(cache_x, cache_y, np.ones(tokens, dtype=bool), np.ones(18, dtype=bool))
            plan["all|all|KV"] = (["all|all|KV"], [1.0])
            if equal:
                for j, layers in enumerate(random_layers):
                    key = f"text|random{j}|KV"
                    caches[key] = kv_tools.splice(cache_x, cache_y, kv_tools.token_mask(sets["text"], tokens),
                                                  kv_tools.layer_mask(layers))
                    plan[key] = ([key], [1.0])
            chunks = probe.run_groups(policy, sample, policy.batch([inputs]), caches, plan, noise)
            real = {k: v[..., : serve_multi.REAL_DIMS].reshape(seeds, -1) for k, v in chunks.items()}
            effect = real["y"] - real["x"]
            norm = np.maximum((effect * effect).sum(-1), 1e-12)
            for key in plan:
                if key in ("x", "y"):
                    continue
                names.append(f"{kind}|{key}")
                row.append(float((((real[key] - real["x"]) * effect).sum(-1) / norm).mean()))
            names.append(f"{kind}|effect_norm")
            row.append(float(np.sqrt(norm).mean()))
        if labels is None:
            labels = names
        assert names == labels
        scores.append(row)
    np.savez_compressed(out, transfer=np.array(scores), labels=np.array(labels), episode=data["episode"][keep],
                        phase=data["phase"][keep], task_key=data["task_key"], x=x_obj,
                        y_other=pairs["other_spot"], y_same=pairs["same_spot"], in_scene=np.array(sorted(scene)))
    print(f"{out.name}: {len(keep)} states, {len(labels)} splices, partners {pairs}", flush=True)


def name_features(cache, positions):
    k = np.asarray(jnp.asarray(cache["k"]).astype(jnp.float32))[:, 0, :, 0, :]
    v = np.asarray(jnp.asarray(cache["v"]).astype(jnp.float32))[:, 0, :, 0, :]
    base = kv_tools.token_layout(k.shape[1])["base"]
    return np.stack([k[:, positions].mean(1), v[:, positions].mean(1), k[:, base].mean(1), v[:, base].mean(1)], axis=1)


def features(policy, paths, out, limit, nouns):
    sp = PaligemmaTokenizer(200)._tokenizer
    objects = sorted(SPOT)
    rows, scenes, vocabulary = [], [], None
    for path in paths:
        data = np.load(path)
        starts = [i for i in range(len(data["episode"])) if data["phase"][i] == 0 and data["episode"][i] < limit]
        for i in starts:
            obs = {"observation/image": data["image"][i], "observation/wrist_image": data["wrist"][i],
                   "observation/state": data["state"][i], "prompt": ""}
            per_object = []
            for obj in objects:
                prompt = instruction(obj)
                cache = policy.cache(policy.prepare(obs, prompt))
                per_object.append(name_features(cache, 768 + kv_tools.name_tokens(sp, prompt, obj)))
            rows.append(np.stack(per_object))
            scenes.append(f"{data['task_key']}#{int(data['episode'][i])}")
            if vocabulary is None and nouns:
                vocabulary = np.stack([
                    name_features(policy.cache(policy.prepare(obs, instruction(noun))),
                                  768 + kv_tools.name_tokens(sp, instruction(noun), noun))[:, :2]
                    for noun in NOUNS[:nouns]])
        print(f"{path.name}: {len(starts)} scenes", flush=True)
    np.savez_compressed(out, features=np.stack(rows).astype(np.float16), scenes=np.array(scenes),
                        objects=np.array(objects), spots=np.array([SPOT[o] for o in objects]),
                        vocabulary=np.zeros(0) if vocabulary is None else vocabulary.astype(np.float16),
                        nouns=np.array(NOUNS[:nouns]))


def load_base(policy):
    from openpi.models import model as _model
    from openpi.shared import download
    from openpi.training import config as _config

    train_config = _config.get_config("pi05_libero")
    params = _model.restore_params(download.maybe_download("gs://openpi-assets/checkpoints/pi05_base") / "params",
                                   dtype=jnp.bfloat16)
    model = train_config.model.load(params)
    policy.policy._model = model
    policy.prefix = nnx_utils.module_jit(types.MethodType(kv_tools.prefix_cache, model))
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["routes", "features"])
    parser.add_argument("--obs", default=str(HERE / "obs"))
    parser.add_argument("--out", default=str(HERE / "routes"))
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--phases", default="0,20,40")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--checkpoint", choices=["libero", "base"], default="libero")
    parser.add_argument("--nouns", type=int, default=200)
    parser.add_argument("--batch", type=int, default=probe.GROUP_BATCH)
    args = parser.parse_args()
    assert len(NOUNS) >= 200 and len(set(NOUNS)) == len(NOUNS)
    policy = serve_multi.Pi05Multi()
    paths = sorted(pathlib.Path(args.obs).glob("*.npz"))
    if args.action == "features":
        if args.checkpoint == "base":
            policy = load_base(policy)
        features(policy, paths, HERE / f"features_{args.checkpoint}.npz", args.limit, args.nouns)
        return
    shard, shards = map(int, args.shard.split("/"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = nnx_utils.module_jit(types.MethodType(kv_tools.sample_groups, policy.policy._model))
    probe.GROUP_BATCH = args.batch
    for path in paths[shard::shards]:
        routes(policy, sample, path, out_dir, args.seeds, args.limit, [int(p) for p in args.phases.split(",")])


if __name__ == "__main__":
    main()
