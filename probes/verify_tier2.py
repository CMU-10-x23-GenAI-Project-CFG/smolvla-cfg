import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "policy_server" / "pi05_cf"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import kv_tools  # noqa: E402
import serve_tier2  # noqa: E402
from serve_multi import TASKS  # noqa: E402

OBS = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe/obs"
LIMIT = 0.01
ARMS = ["s.neg.L11.gate", "s.did.L11.gate", "s.objev.L11.gate", "s.mask.L11.gate", "s.empty.L11.gate",
        "s.own.L11.gate", "s.negown.L11.gate", "s.genown.L11.gate", "s.absame.L11.gate", "s.abother.L11.gate",
        "s.spotc.L11.gate", "s.selfspot.L11.gate", "s.negation.L11.gate", "s.para.L11.gate", "s.wrong.L11.gate",
        "s.rand.L11.gate", "s.shuf.L11.gate", "s.neg.L11.gate.np", "s.neg.L11.gate.two8", "s.neg.L11.gate.ml8",
        "s.neg.L11.gate.top30", "s.gen.L11.gate.bind8", "s.neg.L11.gate.seg", "s.neg.L11.gate.orth",
        "s.neg.L11.gate.base", "s.neg.L11.gate.wrist", "s.neg.L11.gate.fast", "s.neg.L11.gate.imgtxt",
        "s.neg.L11.gate.hybrpp100", "s.neg.L11.gate.hybacfg200", "s.neg.L11.gate.hybopg100", "s.neg.L11.gate.hyb150.vanti",
        "v.negative.rpp.gate", "v.negative.acfg.gate", "v.negative.opg.gate", "v.negative.pp.gate", "v.negation.cfg.gate",
        "v.segmask.cfg.gate", "v.bindmask.cfg.gate", "v.objev.cfg.gate", "v.mask.cfg.gate", "did-gate", "segmask-gate"]


def gap_of(a, b):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-9))


def observation(path, index):
    data = np.load(path)
    key = str(data["task_key"])
    instructed = TASKS[key]["instructed"]
    names = [str(n) for n in data["names"]]
    cover = data["patches"][index][names.index(instructed.replace(" ", "_") + "_1")]
    return {"observation/image": data["image"][index], "observation/wrist_image": data["wrist"][index],
            "observation/state": data["state"][index], "prompt": str(data["prompt"]), "task_key": key,
            "episode": int(data["episode"][index]), "instructed": instructed,
            "observation/empty_image": data["empty_image"][index],
            "observation/empty_wrist_image": data["empty_wrist"][index],
            "observation/instructed_patches": kv_tools.object_patches(cover)}


def sampler_checks(policy, obs):
    inputs = policy.prepare(obs)
    negative = policy.prepare(obs, policy.other_prompt(obs, "negative"))
    caches = kv_tools.stack_caches([policy.cache(inputs), policy.cache(negative)])
    model = policy.policy._model
    noise = jax.random.normal(jax.random.key(3), (1, model.action_horizon, model.action_dim))
    rng = jax.random.key(4)
    plain = np.asarray(policy.from_caches(rng, policy.batch([inputs] * 2), caches, noise,
                                          jnp.asarray(np.tile([1.0, 0.0], (10, 1)), dtype=jnp.float32)))
    out = {}
    for method, w in (("rpp", 0.0), ("acfg", 1.0), ("opg", 0.0)):
        x = policy.sampler(rng, policy.batch([inputs]), caches, noise, jnp.full((10,), w, dtype=jnp.float32), method=method)
        out[f"{method} at w={w} vs plain"] = gap_of(plain, x)
    direct = policy.opg(rng, policy.batch([inputs, negative]), noise, jnp.float32(1.0))
    mine = policy.sampler(rng, policy.batch([inputs]), caches, noise, jnp.full((10,), 1.0, dtype=jnp.float32), method="opg")
    out["opg from caches vs opg"] = gap_of(direct, mine)
    moved = policy.sampler(rng, policy.batch([inputs]), caches, noise, jnp.full((10,), 2.0, dtype=jnp.float32), method="rpp")
    out["rpp at w=2 moves the chunk by"] = -gap_of(plain, moved)
    return out


def steering_check(policy, obs):
    spec = serve_tier2.parse("s.neg.L11.gate")
    inputs = policy.prepare(obs)
    prefix = policy.tool.prefix([inputs])
    mine = policy.fast.lower(prefix, 11)
    theirs = policy.lowers(obs, [policy.other_prompt(obs, "negative")], 11)
    gap = policy.fast_gap(mine, theirs, 11)
    if policy.verified:
        reference = policy.fast.cache(prefix, mine, 11, 2.0 * gap)
    else:
        reference = policy.tool.states(prefix, delta=2.0 * gap, layer=11)[0]
    ours = policy.steered(obs, inputs, prefix, spec, 2.0, {})
    return max(gap_of(reference["k"], ours["k"]), gap_of(reference["v"], ours["v"]))


def main():
    policy = serve_tier2.Pi05Tier2()
    worst = 0.0
    for path in sorted(OBS.glob("libero_cf_object_t*.npz"))[:2]:
        obs = observation(path, 5)
        for name, value in sampler_checks(policy, obs).items():
            print(f"{path.name} {name}: {abs(value):.2e}", flush=True)
            if value >= 0:
                worst = max(worst, value)
        value = steering_check(policy, obs)
        worst = max(worst, value)
        print(f"{path.name} steered cache vs serve_combo: {value:.2e}", flush=True)
    print(f"worst {worst:.2e} limit {LIMIT}", flush=True)
    obs = observation(sorted(OBS.glob("libero_cf_object_t*.npz"))[3], 5)
    failed = []
    for arm in ARMS:
        try:
            times, actions = [], None
            for _ in range(2):
                start = time.time()
                actions = np.asarray(policy.infer(obs, arm, 2.0)["actions"])
                times.append(time.time() - start)
            ok = np.isfinite(actions).all()
            print(f"{arm}: shape {actions.shape} finite {ok} first {times[0]:.1f}s then {times[1]:.2f}s", flush=True)
            if not ok:
                failed.append(arm)
        except Exception as error:
            failed.append(arm)
            print(f"{arm}: FAILED {type(error).__name__}: {error}", flush=True)
    print("TIER2 OK" if worst < LIMIT and not failed else f"TIER2 PROBLEMS {failed}", flush=True)
    sys.exit(0 if worst < LIMIT and not failed else 1)


if __name__ == "__main__":
    main()
