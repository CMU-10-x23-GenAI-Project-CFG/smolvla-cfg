import argparse
import pathlib
import sys
import types

import jax
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "policy_server" / "pi05_cf"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
ARMS = (("s.neg.L11", 1.0), ("s.gen.L11", 3.0), ("s.occ.L11", 1.0), ("s.neg2.L11", 1.0), ("s.neg2.L11", 2.0),
        ("s.self.L11", 1.0), ("s.adapt.L11", 1.0), ("s.neg.L11.k1", 1.0), ("s.gen.L11.k1", 3.0), ("s.neg.L11.k2", 1.0),
        ("s.neg.L11.hyb150", 1.0), ("s.neg.L8", 1.0), ("s.neg.L14", 1.0), ("s.neg.L11", 2.0), ("s.gen.L11", 2.0))
STEPS = 10
SIZE_LIMIT = 2.0


def label(null, scale):
    return f"{null}_w{scale:g}"


def screen(policy, sample, path, out_dir, seeds, limit):
    import probe
    import serve_multi
    import serve_steer

    out = out_dir / path.name
    if out.exists():
        return
    data = np.load(path)
    entry = serve_multi.V2["tasks"][str(data["task_key"])]
    model = policy.policy._model
    noise = jax.random.normal(jax.random.key(11), (seeds, model.action_horizon, model.action_dim))
    keep = [i for i in range(len(data["episode"])) if data["episode"][i] < limit and data["phase"][i] == 0]
    results = {}
    for i in keep:
        obs = {"observation/image": data["image"][i], "observation/wrist_image": data["wrist"][i],
               "observation/state": data["state"][i], "prompt": entry["prompt"], "task_key": str(data["task_key"]),
               "episode": int(data["episode"][i]), "t": 10, "instructed": ""}
        inputs = policy.prepare(obs)
        caches = {"x": policy.tool.states(policy.tool.prefix([inputs]))[0]}
        for name in ("generic", "negative"):
            caches[name] = policy.cache(policy.prepare(obs, policy.other_prompt(obs, name)))
        plan = {name: ([name], [1.0]) for name in caches}
        plan["negative-step"] = (["x", "negative"], [probe.SCALE, 1.0 - probe.SCALE])
        for null, scale in ARMS:
            name = label(null, scale)
            _, built, coef = policy.plan(obs, serve_steer.parse(null), scale, policy.track(obs, name))
            used = []
            for j, cache in enumerate(built):
                caches[f"{name}#{j}"] = cache
                used.append(f"{name}#{j}")
            plan[name] = (used, [float(v) for v in coef[0]])
        chunks = probe.run_groups(policy, sample, policy.batch([inputs]), caches, plan, noise)
        for name, value in chunks.items():
            results.setdefault(name, []).append(value[..., : serve_multi.REAL_DIMS])
    arrays = {f"norm/{name}": np.stack(value) for name, value in results.items()}
    first = policy.prepare({"observation/image": data["image"][0], "observation/wrist_image": data["wrist"][0],
                            "observation/state": data["state"][0], "prompt": entry["prompt"]})
    full = {name: np.concatenate([value, np.zeros((*value.shape[:-1], model.action_dim - value.shape[-1]))], -1)
            for name, value in arrays.items()}
    raw = {name.replace("norm/", "raw/"): probe.unnormalize(policy, first, value.astype(np.float32))
           for name, value in full.items()}
    np.savez_compressed(out, **arrays, **raw, episode=data["episode"][keep], positions=data["positions"][keep],
                        eef=data["eef"][keep], names=data["names"], task_key=data["task_key"])
    print(f"{out.name}: {len(keep)} states, {len(results)} arms", flush=True)


def report(folder):
    from probe_report import STUCK, V2, body, plan, unit

    spots = {k: np.array(v) for k, v in V2["spots"].items()}
    rows = {}
    for path in sorted(pathlib.Path(folder).glob("*.npz")):
        data = np.load(path)
        entry = V2["tasks"][str(data["task_key"])]
        names = [str(n) for n in data["names"]]
        eef = data["eef"][:, :2]
        instructed = data["positions"][:, names.index(body(entry["instructed"])), :2]
        distractor = data["positions"][:, names.index(body(entry["distractor"])), :2]
        axis = unit(instructed - distractor)[:, None, :]
        to_object = unit(instructed - eef)[:, None, :]
        to_spot = unit(spots[V2["trained_spot"][entry["instructed"]]][None] - eef)[:, None, :]
        swap = float(np.linalg.norm((data["norm/negative"] - data["norm/x"]).reshape(len(eef), -1, 70), axis=-1).mean())
        stuck = f"{entry['task_id'] + 1:02d}" in STUCK
        for key in data.files:
            name = key[4:]
            if not key.startswith("raw/") or name in ("x", "generic", "negative"):
                continue
            move = plan(data[key], STEPS)[..., :2] - plan(data["raw/x"], STEPS)[..., :2]
            size = float(np.linalg.norm((data[f"norm/{name}"] - data["norm/x"]).reshape(len(eef), -1, 70), axis=-1).mean())
            rows.setdefault(name, []).append((stuck, float((move * axis).sum(-1).mean()), float((move * to_object).sum(-1).mean()),
                                              float((move * to_spot).sum(-1).mean()), size / max(swap, 1e-9)))
    print("### Offline screen of the steering arms (CF start states; relative to the unsteered sample from the same noise)\n")
    print("| Arm | lateral shift, responsive | stuck | toward the object | toward its trained spot | size | rolled out |")
    print("|---|---|---|---|---|---|---|")
    for name in sorted(rows):
        a = np.array(rows[name])
        size = a[:, 4].mean()
        print(f"| {name} | {a[a[:, 0] == 0][:, 1].mean():+.3f} | {a[a[:, 0] == 1][:, 1].mean():+.3f} | {a[:, 2].mean():+.3f} | "
              f"{a[:, 3].mean():+.3f} | {size:.2f} | {'yes' if size <= SIZE_LIMIT else 'no, too large'} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["screen", "report"])
    parser.add_argument("--obs", default=str(HERE / "obs_place"))
    parser.add_argument("--out", default=str(HERE / "steer2" / "screen"))
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.action == "report":
        report(args.out)
        return
    import kv_tools
    import serve_steer
    from openpi.shared import nnx_utils

    shard, shards = map(int, args.shard.split("/"))
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = serve_steer.Pi05Steer()
    sample = nnx_utils.module_jit(types.MethodType(kv_tools.sample_groups, policy.policy._model))
    for path in sorted(pathlib.Path(args.obs).glob("*@plain.npz"))[shard::shards]:
        screen(policy, sample, path, out_dir, args.seeds, args.limit)


if __name__ == "__main__":
    main()
