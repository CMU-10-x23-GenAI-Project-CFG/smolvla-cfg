import pathlib
import sys

import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "policy_server" / "pi05_cf"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import resid  # noqa: E402
import resid_fast  # noqa: E402
import serve_multi  # noqa: E402

OBS = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe/obs"
OTHER = "pick up the object and place it in the basket"
LIMIT = 0.01


def gap_of(a, b):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-9))


def main():
    policy = serve_multi.Pi05Multi()
    tool = resid.Resid(policy)
    fast = resid_fast.Fast(tool)
    worst = 0.0
    for path in sorted(OBS.glob("libero_object_t*.npz"))[:3]:
        data = np.load(path)
        obs = {"observation/image": data["image"][0], "observation/wrist_image": data["wrist"][0],
               "observation/state": data["state"][0], "prompt": str(data["prompt"]) if "prompt" in data else OTHER}
        prefix = tool.prefix([policy.prepare(obs)])
        other = tool.prefix([policy.prepare(obs, OTHER.replace("object", "milk"))])
        for layer in (5, 11):
            _, mine = tool.states(prefix, taps=(layer,), stop=layer)
            _, theirs = tool.states(other, taps=(layer,), stop=layer)
            delta = 2.0 * (mine[layer].astype(jnp.float32) - theirs[layer].astype(jnp.float32))
            slow, _ = tool.states(prefix, delta=delta, layer=layer)
            lower = fast.lower(prefix, layer)
            quick = fast.cache(prefix, lower, layer, delta)
            plain, _ = tool.states(prefix)
            same = fast.cache(prefix, lower, layer)
            gaps = [gap_of(slow["k"], quick["k"]), gap_of(slow["v"], quick["v"]),
                    gap_of(plain["k"], same["k"]), gap_of(plain["v"], same["v"])]
            moved = gap_of(plain["v"], slow["v"])
            worst = max(worst, *gaps)
            print(f"{path.name} layer {layer}: steered k {gaps[0]:.2e} v {gaps[1]:.2e}; plain k {gaps[2]:.2e} v {gaps[3]:.2e}; "
                  f"steering itself moves v by {moved:.2e}", flush=True)
    print(f"worst {worst:.2e} limit {LIMIT}", flush=True)
    print("FAST OK" if worst < LIMIT else "FAST DIFFERS", flush=True)


if __name__ == "__main__":
    main()
