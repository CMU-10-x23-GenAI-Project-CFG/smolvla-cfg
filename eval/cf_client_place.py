import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cf_client  # noqa: E402
import main_cf  # noqa: E402


def body(name):
    name = name.replace(" ", "_")
    return name if name.endswith("_1") else name + "_1"


def parse(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--place", action="append", default=[])
    parser.add_argument("--swap", action="append", default=[])
    own, rest = parser.parse_known_args(argv)
    moves = {}
    for item in own.place:
        name, xy = item.split(":")
        moves[body(name)] = [float(v) for v in xy.split(",")]
    swaps = [tuple(body(n) for n in item.split(":")) for item in own.swap]
    return moves, swaps, rest


def joint(env, name):
    return env.env.objects_dict[name].joints[-1]


def where(env, name):
    return np.array(env.sim.data.body_xpos[env.env.obj_body_id[name]][:2], dtype=np.float64)


def apply(env, moves, swaps):
    sim = env.sim
    targets = {name: np.array(xy, dtype=np.float64) for name, xy in moves.items()}
    for a, b in swaps:
        targets[a], targets[b] = where(env, b), where(env, a)
    shifts = {name: xy - where(env, name) for name, xy in targets.items()}
    for name, shift in shifts.items():
        start, _ = sim.model.get_joint_qpos_addr(joint(env, name))
        first, last = sim.model.get_joint_qvel_addr(joint(env, name))
        sim.data.qpos[start:start + 2] += shift
        sim.data.qvel[first:last] = 0.0
    if shifts:
        sim.forward()
    return {name: [float(v) for v in xy] for name, xy in targets.items()}


def placing(moves, swaps):
    make = main_cf._get_libero_env

    def make_env(*args, **kwargs):
        env, description = make(*args, **kwargs)
        set_init_state = env.set_init_state

        def placed_init_state(state):
            obs = set_init_state(state)
            apply(env, moves, swaps)
            return obs

        env.set_init_state = placed_init_state
        return env, description

    return make_env


def main(argv=None):
    moves, swaps, rest = parse(argv)
    main_cf._get_libero_env = placing(moves, swaps)
    cf_client.main(rest)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)
    main()
