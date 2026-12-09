import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import verify_tier2  # noqa: E402
import serve_tier3  # noqa: E402

METHODS = [("none", 1.0), ("negative-step", 2.0), ("negative-gate", 3.0), ("v.negative.pp.gate", 1.0),
           ("v.negative.rpp.gate", 2.0), ("v.negative.acfg.gate", 2.0), ("v.negative.opg.gate", 1.0),
           ("did-step", 2.0), ("spotmean-step", 2.0), ("s.neg.L11.gate", 2.0), ("s.gen.L11.gate", 3.0),
           ("s.self.L11.gate", 2.0), ("s.neg.L11.gate.hyb200", 2.0), ("s.neg.L11.gate.rel10", 2.0)]
CALLS = 30


def main():
    policy = serve_tier3.Pi05Tier3()
    paths = sorted(verify_tier2.OBS.glob("libero_cf_object_t*.npz"))
    obs = verify_tier2.observation(paths[0], 5)
    print("| Method | Median ms per policy call | 90th percentile |", flush=True)
    print("|---|---|---|", flush=True)
    for null, scale in METHODS:
        for _ in range(3):
            policy.infer(obs, null, scale)
        times = []
        for _ in range(CALLS):
            start = time.perf_counter()
            np.asarray(policy.infer(obs, null, scale)["actions"])
            times.append(1000 * (time.perf_counter() - start))
        print(f"| `{null}_w{scale:g}` | {np.median(times):.0f} | {np.percentile(times, 90):.0f} |", flush=True)


if __name__ == "__main__":
    main()
