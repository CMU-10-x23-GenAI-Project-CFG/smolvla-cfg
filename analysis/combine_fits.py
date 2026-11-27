"""Combine schedule fits computed on different boxes / data shards: Eq. 2 sums numerator and denominator over samples
before dividing, so shards combine exactly by adding (num, den).

    python3 analysis/combine_fits.py out.json shard1.json shard2.json ...
"""
import json
import sys

import numpy as np

shards = [json.load(open(p)) for p in sys.argv[2:]]
num = np.sum([s["num"] for s in shards], 0)
den = np.sum([s["den"] for s in shards], 0)
out = {**shards[0], "paths": [p for s in shards for p in s["paths"]], "samples": int(sum(s["samples"] for s in shards)),
       "num": num.tolist(), "den": den.tolist(), "w": (num / np.maximum(den, 1e-12)).tolist(), "shards": sys.argv[2:]}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(out["samples"], [round(x, 3) for x in out["w"]])
