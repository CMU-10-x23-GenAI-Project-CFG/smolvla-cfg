"""Serve SmolVLA with a configurable guided sampler, one guidance spec per port.

    python -m smolvla_cf.serve --checkpoint k1000dai/smolvla_libero_finetune --jobs 8001@method=none 8002@method=cfg,neg=train,w=2
"""

import argparse
import asyncio
import logging


import common_serve
from cfgvla import spec as _spec
from smolvla_cf.policy import DEFAULT_CHECKPOINT, SmolVLA


def main():
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", required=True, help="PORT@SPEC")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    jobs = [(int(p), _spec.parse(t)) for p, t in (j.split("@", 1) for j in args.jobs)]
    asyncio.run(common_serve.serve(SmolVLA(args.checkpoint), jobs, 256))


if __name__ == "__main__":
    main()
