"""Closed-form guidance schedule (Eq. 2) for pi0.5:

    w*(tau) = sum <u - v_n, v_c - v_n> / sum ||v_c - v_n||^2,   x_tau = tau eps + (1 - tau) a*,  u = eps - a*

with sums over samples (and the 7 real action dims), one value per Euler-grid tau. Eq. 1 is linear in w, so this is the
least-squares strength that makes the guided velocity match the flow-matching target for chunk a*.

Sources of target chunks a* (observation at a replanning step + the next H executed actions):
  capture   successful pi0.5 LIBERO-CF episodes captured by eval/run_cf.py --capture success (midway-report fit)
  demos     counterfactual demonstrations built for SmolVLA (demos/*.npz, 256 px -> resized like the evaluator)
  lerobot   original LIBERO training demos (k1000dai/libero parquet): sanity check, expect w* ~= 1

    python analysis/fit_schedule.py --source capture --paths results/part1 --tasks 0 1 2 3 4 --neg train \
        --out results/schedules/capture_fit04.json
"""

import argparse
import glob
import io
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi_client import image_tools

from cfgvla import tasks as cf_tasks
from pi05_cf.guided import jit_bound, pair_velocities_multi
from pi05_cf.serve import Pi05

H = 10
DIMS = 7


def samples_from_capture(paths, tasks, suite="libero_cf_object", stride=2):
    for path in paths:
        for f in sorted(glob.glob(f"{path}/**/capture/task*_trial*.npz", recursive=True)):
            z = np.load(f)
            if str(z["suite"]) != suite or int(z["task_id"]) not in tasks or not bool(z["instructed_placed"]):
                continue
            acts = z["actions"]
            for j in range(0, len(z["step"]), stride):
                s = int(z["step"][j])
                if s + H <= len(acts):
                    yield {"image": z["image"][j], "wrist": z["wrist"][j], "state": z["state"][j],
                           "prompt": str(z["prompt"]), "actions": acts[s:s + H], "suite": suite,
                           "task_id": int(z["task_id"])}


def samples_from_demos(paths, stride=10):
    """Counterfactual demos: the negative is the scene's training instruction (scene target)."""
    for path in paths:
        for f in sorted(glob.glob(f"{path}/*.npz")):
            z = np.load(f)
            scene = str(z["scene"])
            meta = next(t for t in cf_tasks.suite_tasks("libero_object") if t["bddl"] == scene)
            for s in range(0, len(z["action"]) - H, stride):
                yield {"image": z["image"][s], "wrist": z["wrist"][s], "state": z["state"][s],
                       "prompt": str(z["task"]), "actions": z["action"][s:s + H],
                       "negative": meta["language"]}


def samples_from_lerobot(root, suite_episodes, stride=10, max_episodes=60):
    import pyarrow.parquet as pq
    from PIL import Image

    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(f"{root}/meta/tasks.jsonl")}
    for ep in suite_episodes[:max_episodes]:
        t = pq.read_table(f"{root}/data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet").to_pydict()
        n = len(t["action"])
        for s in range(0, n - H, stride):
            dec = lambda d: np.array(Image.open(io.BytesIO(d["bytes"])))
            yield {"image": dec(t["observation.images.image"][s]), "wrist": dec(t["observation.images.wrist_image"][s]),
                   "state": np.array(t["observation.state"][s]), "prompt": tasks[t["task_index"][s]],
                   "actions": np.array(t["action"][s:s + H])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["capture", "demos", "lerobot"], required=True)
    p.add_argument("--paths", nargs="+", required=True)
    p.add_argument("--tasks", type=int, nargs="*", default=list(range(10)))
    p.add_argument("--neg", default="train", help="negative for capture: train|mask|...; demos always use the scene target")
    p.add_argument("--max-samples", type=int, default=3000)
    p.add_argument("--draws", type=int, default=2, help="noise draws per sample and tau")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--episodes", default="", help="lerobot: comma-separated episode indices")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    pi = Pi05()
    pv = jit_bound(pi.model, pair_velocities_multi)
    if args.source == "capture":
        gen = samples_from_capture(args.paths, set(args.tasks))
    elif args.source == "demos":
        gen = samples_from_demos(args.paths)
    else:
        gen = samples_from_lerobot(args.paths[0], [int(x) for x in args.episodes.split(",")])

    n = 10  # Euler grid of the sampler
    taus = np.array([1.0 - i / n for i in range(n)], dtype=np.float32)
    num, den, count = np.zeros(n), np.zeros(n), 0
    # also the per-tau MSE of the conditional velocity (w=1) and of the fitted mix, for reporting
    mse_c, mse_fit_parts = np.zeros(n), []
    rng = np.random.default_rng(0)

    def prep(sample, prompt=None, mask=False):
        size = 224
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(sample["image"], size, size))
        wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(sample["wrist"], size, size))
        data = {"observation/image": img, "observation/wrist_image": wrist, "observation/state": sample["state"],
                "prompt": prompt if prompt is not None else sample["prompt"]}
        if not mask and prompt is None:
            data["actions"] = sample["actions"]
        out = pi.policy._input_transform(data)
        if mask:
            out = {**out, "tokenized_prompt": np.zeros_like(out["tokenized_prompt"]),
                   "tokenized_prompt_mask": np.zeros_like(out["tokenized_prompt_mask"])}
        return out

    batch_c, batch_n, batch_a = [], [], []

    def flush():
        nonlocal count
        if not batch_c:
            return
        stack = lambda xs: jax.tree.map(lambda *a: jnp.stack(a), *xs)
        oc, on = stack(batch_c), stack(batch_n)
        a = jnp.asarray(np.stack(batch_a))  # normalized, padded [B, H, 32]
        b = a.shape[0]
        # all (tau, draw) pairs in one call: the prefix is encoded once per batch
        tt = np.repeat(taus, args.draws)  # [T]
        eps = rng.standard_normal((len(tt), *a.shape)).astype(np.float32)
        an = np.asarray(a)
        xs = tt[:, None, None, None] * eps + (1 - tt[:, None, None, None]) * an[None]
        u = eps - an[None]
        vc, vn = pv(_model.Observation.from_dict(oc), _model.Observation.from_dict(on), jnp.asarray(xs),
                    jnp.asarray(tt))
        vc, vn = np.asarray(vc)[..., :DIMS], np.asarray(vn)[..., :DIMS]
        u = u[..., :DIMS]
        d, r = vc - vn, u - vn
        for k in range(len(tt)):
            i = k // args.draws
            num[i] += float((r[k] * d[k]).sum())
            den[i] += float((d[k] * d[k]).sum())
            mse_c[i] += float(((u[k] - vc[k]) ** 2).sum())
        count += b
        batch_c.clear(), batch_n.clear(), batch_a.clear()

    for k, s in enumerate(gen):
        if k >= args.max_samples:
            break
        cond = prep(s)
        batch_a.append(cond.pop("actions"))
        if "negative" in s:
            neg = prep(s, prompt=s["negative"])
        elif args.neg == "mask":
            neg = prep(s, mask=True)
        elif args.source == "lerobot":
            neg = prep(s, mask=True)
        else:
            neg = prep(s, prompt=cf_tasks.negative_prompt(s["suite"], s["task_id"], args.neg))
        neg.pop("actions", None)
        batch_c.append(cond)
        batch_n.append(neg)
        if len(batch_c) == args.batch:
            flush()
    flush()
    w = num / np.maximum(den, 1e-12)
    result = {"source": args.source, "paths": args.paths, "tasks": args.tasks, "neg": args.neg, "samples": count,
              "draws": args.draws, "tau": taus.tolist(), "w": w.tolist(),
              "num": num.tolist(), "den": den.tolist(),
              "mse_cond_per_dim": (mse_c / max(count * args.draws * H * DIMS, 1)).tolist(),
              # MSE reduction achieved by w* relative to w=1, per tau: (den*(w-1)^2) / sum||u-vc||^2
              "mse_gain_vs_w1": ((den * (w - 1) ** 2) / np.maximum(mse_c, 1e-12)).tolist()}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({"samples": count, "w": [round(x, 3) for x in w]}))


if __name__ == "__main__":
    main()
