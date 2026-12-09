import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import verify_tier2  # noqa: E402
import kv_tools  # noqa: E402
import serve_tier3  # noqa: E402

ARMS = verify_tier2.ARMS + [
    "s.wrong.L11.gate", "s.neg.L11.gate.unsure", "s.neg.L11.gate.hyb200.trans", "s.neg.L11.gate.hyb200.tlast4",
    "s.neg.L11.gate.hyb200.tfirst4", "s.neg.L11.gate.hyb200.tramp", "s.neg.L11.decay8", "s.neg.L11.gate.ml8",
    "s.genown.L11.gate", "s.objev.L11.gate", "v.negative.cfg.gate.last4", "v.negative.cfg.gate.int",
    "v.negative.cfg.gate.ramp", "v.negative.cfg.gate.trans", "v.negative.cfg.n20", "v.negative.pp.n20",
    "v.negative.rpp.gate.g5", "v.negative.acfg.gate.k8.r50", "v.same.acfg.gate", "v.generic.rpp.gate",
    "spotmean-gate"]


def masked_check(policy, obs):
    inputs = policy.prepare(obs)
    negative = policy.prepare(obs, policy.other_prompt(obs, "negative"))
    caches = kv_tools.stack_caches([policy.cache(inputs), policy.cache(negative)])
    model = policy.policy._model
    noise = jax.random.normal(jax.random.key(3), (1, model.action_horizon, model.action_dim))
    rng = jax.random.key(4)
    plain = policy.from_caches(rng, policy.batch([inputs] * 2), caches, noise,
                               jnp.asarray(np.tile([1.0, 0.0], (10, 1)), dtype=jnp.float32))
    cfg = policy.from_caches(rng, policy.batch([inputs] * 2), caches, noise,
                             jnp.asarray(np.tile([2.0, -1.0], (10, 1)), dtype=jnp.float32))
    one = policy.masked(rng, policy.batch([inputs]), caches, noise, jnp.full((10,), 1.0, dtype=jnp.float32), dims=3)
    two = policy.masked(rng, policy.batch([inputs]), caches, noise, jnp.full((10,), 2.0, dtype=jnp.float32), dims=3)
    full = policy.masked(rng, policy.batch([inputs]), caches, noise, jnp.full((10,), 2.0, dtype=jnp.float32), dims=32)
    return {"trans at w=1 vs plain": verify_tier2.gap_of(plain, one),
            "trans on all dims vs cfg": verify_tier2.gap_of(cfg, full),
            "trans at w=2 moves the chunk by": -verify_tier2.gap_of(plain, two)}


def main():
    policy = serve_tier3.Pi05Tier3()
    worst = 0.0
    paths = sorted(verify_tier2.OBS.glob("libero_cf_object_t*.npz"))
    for path in paths[:2]:
        obs = verify_tier2.observation(path, 5)
        checks = {**verify_tier2.sampler_checks(policy, obs), **masked_check(policy, obs),
                  "steered cache vs reference": verify_tier2.steering_check(policy, obs)}
        for name, value in checks.items():
            print(f"{path.name} {name}: {abs(value):.2e}", flush=True)
            if value >= 0:
                worst = max(worst, value)
    print(f"worst {worst:.2e} limit {verify_tier2.LIMIT}", flush=True)
    obs = verify_tier2.observation(paths[3], 5)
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
    good = worst < verify_tier2.LIMIT and not failed
    print("TIER2 OK" if good else f"TIER2 PROBLEMS {failed}", flush=True)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
