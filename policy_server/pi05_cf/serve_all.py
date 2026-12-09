import argparse
import asyncio
import json
import pathlib

from serve_base import serve
from serve_cfgpp import SUFFIX, Pi05Cfgpp
from serve_step import NULLS

ABSENT = json.loads((pathlib.Path(__file__).parent / "controls_absent.json").read_text())
ALL_NULLS = [*NULLS, "absent"]


def base_null(null):
    return null[: -len(SUFFIX)] if null.endswith(SUFFIX) else null.partition("-step")[0]


class Pi05All(Pi05Cfgpp):
    def null_inputs(self, obs, inputs, null):
        if null == "absent":
            return self.prepare(obs, ABSENT[str(obs["prompt"])]["absent"])
        return super().null_inputs(obs, inputs, null)


def main():
    parser = argparse.ArgumentParser()
    nulls = "/".join(ALL_NULLS)
    parser.add_argument("--jobs", nargs="+", required=True,
                        help=f"port:null:scale, null in none or <n>, <n>-step, <n>-step<k>, <n>{SUFFIX} "
                             f"with <n> in {nulls}")
    args = parser.parse_args()
    jobs = [(int(port), null, float(scale)) for port, null, scale in (job.split(":") for job in args.jobs)]
    for _, null, _ in jobs:
        assert null == "none" or base_null(null) in ALL_NULLS, null
    asyncio.run(serve(Pi05All(), jobs))


if __name__ == "__main__":
    main()
