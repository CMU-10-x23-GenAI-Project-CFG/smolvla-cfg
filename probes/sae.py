import argparse
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import optax

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
COEF = {"bias": -4.20, "coverage": 1.80, "onsets": 1.89, "magnitude": 0.52, "run": -0.36}
ONSET = 0.1


def geometric_median(x, steps=30):
    y = x.mean(0)
    for _ in range(steps):
        gap = np.maximum(np.linalg.norm(x - y, axis=1), 1e-8)
        y = (x / gap[:, None]).sum(0) / (1.0 / gap).sum()
    return y


def normalise(x, pre):
    y = x - pre
    y = y - y.mean(-1, keepdims=True)
    return y / jnp.maximum(jnp.linalg.norm(y, axis=-1, keepdims=True), 1e-8)


def top_only(values, k):
    top, index = jax.lax.top_k(values, k)
    rows = jnp.arange(values.shape[0])[:, None]
    return jnp.zeros_like(values).at[rows, index].set(jax.nn.relu(top))


def encode(params, x, k):
    xt = normalise(x, params["pre"])
    acts = xt @ params["enc"].T
    return top_only(acts, k), xt, acts


def loss_fn(params, x, dead, k, k_aux, scale):
    z, xt, acts = encode(params, x, k)
    error = xt - z @ params["dec"].T
    main = (error ** 2).sum(-1).mean() / scale
    masked = jnp.where(dead[None], acts, -jnp.inf)
    aux_top, aux_index = jax.lax.top_k(masked, k_aux)
    rows = jnp.arange(x.shape[0])[:, None]
    aux_z = jnp.zeros_like(acts).at[rows, aux_index].set(jnp.where(jnp.isfinite(aux_top), jax.nn.relu(aux_top), 0.0))
    aux_error = jax.lax.stop_gradient(error) - aux_z @ params["dec"].T
    aux = jnp.where(dead.any(), (aux_error ** 2).sum(-1).mean() / scale, 0.0)
    return main + aux / 32.0, (main, (z > 0).any(0))


def unit_columns(dec):
    return dec / jnp.maximum(jnp.linalg.norm(dec, axis=0, keepdims=True), 1e-8)


def init(x, features, k, seed):
    width = x.shape[1]
    dec = unit_columns(jax.random.normal(jax.random.key(seed), (width, features)))
    pre = jnp.asarray(geometric_median(np.asarray(x[:10000], dtype=np.float32)))
    return {"dec": dec, "enc": dec.T * np.sqrt(k / width), "pre": pre}


def train(x, features=None, k=100, k_aux=512, epochs=100, batch=4096, lr=1e-4, seed=0, max_steps=None, log=print):
    x = np.asarray(x)
    features = features or x.shape[1]
    params = init(x, features, k, seed)
    data = jnp.asarray(x)
    sample = normalise(jnp.asarray(x[:20000], dtype=jnp.float32), params["pre"])
    scale = float(((sample - sample.mean(0)) ** 2).sum(-1).mean())
    optimiser = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
    state = optimiser.init(params)
    k_aux = min(k_aux, features)

    @jax.jit
    def step(params, state, index, quiet):
        rows = data[index].astype(jnp.float32)
        (_, (main, fired)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, rows, quiet >= 500, k, k_aux, scale)
        dec = params["dec"]
        grads["dec"] = grads["dec"] - (grads["dec"] * dec).sum(0, keepdims=True) * dec
        updates, state = optimiser.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        params["dec"] = unit_columns(params["dec"])
        return params, state, main, jnp.where(fired, 0, quiet + 1)

    quiet = jnp.zeros(features, dtype=jnp.int32)
    per_epoch = max(len(x) // batch, 1)
    total = epochs * per_epoch if max_steps is None else min(epochs * per_epoch, max_steps)
    rng = np.random.default_rng(seed)
    history, done = [], 0
    while done < total:
        order = rng.permutation(len(x))
        for i in range(per_epoch):
            if done >= total:
                break
            params, state, main, quiet = step(params, state, jnp.asarray(order[i * batch:(i + 1) * batch]), quiet)
            done += 1
            if done % 250 == 0 or done == total:
                history.append((done, float(main), float((quiet >= 500).mean())))
                log(f"step {done}/{total}: unexplained {history[-1][1]:.4f}, dead {history[-1][2]:.3f}", flush=True)
    return {name: np.asarray(value, dtype=np.float32) for name, value in params.items()}, np.array(history)


def encoder(params, k=100):
    params = {name: jnp.asarray(value) for name, value in params.items()}
    return jax.jit(lambda rows: encode(params, rows, k)[0])


def activations(params, x, k=100, batch=8192, fn=None):
    fn = fn or encoder(params, k)
    out = [np.asarray(fn(jnp.asarray(x[i:i + batch], dtype=jnp.float32))) for i in range(0, len(x), batch)]
    return np.concatenate(out).astype(np.float32)


def generality(acts, episode):
    features = acts.shape[1]
    episodes = np.unique(episode)
    active = np.zeros(features)
    onsets, peak, run = np.zeros(features), np.zeros(features), np.zeros(features)
    for e in episodes:
        f = acts[episode == e]
        fires = (f > 0).any(0)
        state = np.zeros(features, dtype=bool)
        count, held = np.zeros(features), np.zeros(features)
        for row in f:
            new = np.where(row > ONSET, True, np.where(row == 0, False, state))
            count += new & ~state
            held += new
            state = new
        length = np.where(count > 0, held / np.maximum(count, 1), 0.0) / len(f)
        active += fires
        onsets += np.where(fires, count, 0)
        peak += np.where(fires, f.max(0), 0)
        run += np.where(fires, length, 0)
    seen = np.maximum(active, 1)
    stats = {"coverage": active / len(episodes), "onsets": onsets / seen, "magnitude": peak / seen, "run": run / seen}
    logit = COEF["bias"] + sum(COEF[name] * stats[name] for name in stats)
    stats["p_general"] = 1.0 / (1.0 + np.exp(-logit))
    stats["alive"] = active > 0
    return stats


def load_pooled(folder, key):
    rows, episode, frame = [], [], []
    for path in sorted(pathlib.Path(folder).glob("*.npz")):
        data = np.load(path)
        rows.append(data[key])
        episode.append(data["episode"])
        frame.append(data["frame"])
    order = np.lexsort((np.concatenate(frame), np.concatenate(episode)))
    return np.concatenate(rows)[order], np.concatenate(episode)[order]


def load_patches(folder, key):
    rows = [np.load(path)[key].reshape(-1, np.load(path)[key].shape[-1])
            for path in sorted(pathlib.Path(folder).glob("*.npz"))]
    return np.concatenate(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pooled", "patch"])
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--root", default=str(HERE / "resid"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args()
    root = pathlib.Path(args.root)
    if args.action == "pooled":
        x, episode = load_pooled(root / "data", f"all{args.layer}")
        params, history = train(x, k=args.k, epochs=args.epochs, max_steps=args.max_steps)
        acts = activations(params, x, args.k)
        stats = generality(acts, episode)
        alive = int(stats["alive"].sum())
        general = int((stats["p_general"][stats["alive"]] >= 0.5).sum())
        summary = {"layer": args.layer, "frames": int(len(x)), "episodes": int(len(np.unique(episode))), "alive": alive,
                   "general": general, "percent_general": round(100 * general / max(alive, 1), 2),
                   "unexplained": float(history[-1, 1])}
        np.savez_compressed(root / f"sae_all{args.layer}.npz", **params, history=history, k=args.k,
                            **{f"stat_{name}": value for name, value in stats.items()})
        (root / f"sae_all{args.layer}.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps(summary), flush=True)
    else:
        x = load_patches(root / "names", f"base{args.layer}")
        params, history = train(x, k=args.k, epochs=args.epochs, max_steps=args.max_steps or 8000)
        np.savez_compressed(root / f"sae_patch{args.layer}.npz", **params, history=history, k=args.k)
        print(json.dumps({"layer": args.layer, "vectors": int(len(x)), "unexplained": float(history[-1, 1])}), flush=True)


if __name__ == "__main__":
    main()
