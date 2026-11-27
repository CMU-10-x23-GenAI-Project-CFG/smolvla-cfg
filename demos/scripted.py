"""Scripted pick-and-place demonstrations in LIBERO-Object scenes (Python 3.8, sim env).

Plan B of the proposal, and the main plan because LIBERO-CF's instructed objects sit at the four non-target spots,
which swapped replays (Plan A, demos/swap_replay.py) cannot reach.

For a training scene and a (non-target) object in it, the controller reads the object's simulator pose and runs:
approach above -> descend -> close -> lift -> carry over the basket -> release. Actions are OSC_POSE deltas in the
same convention as the human demos ([-1, 1], gripper -1 open / +1 close). Waypoints, speed and action noise are
randomised per episode. Only episodes where the object ends inside the basket are kept.

Observations are recorded exactly as eval/run_cf.py feeds them to SmolVLA (256x256, rotated 180 degrees; state =
eef pos, axis-angle, gripper qpos), and no-op actions are dropped as in the openvla-regenerated LIBERO data.

    python demos/scripted.py --scene 0 --objects cream_cheese_1 --episodes 20 --out data/scripted
"""

import argparse
import json
import logging
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

from cfgvla import tasks as cf_tasks  # noqa: E402
from run_cf import quat2axisangle  # noqa: E402

POS_SCALE = 0.05  # OSC_POSE: action 1.0 = 5 cm
ROT_SCALE = 0.5  # 1.0 = 0.5 rad
LIFT_Z = 0.22
CARRY_Z = 0.24

# grasp height (eef site z) relative to the object's body origin, and whether to align the fingers with the
# object's short horizontal side. Tuned with --tune (see grasp_table.json).
DEFAULT_GRASP = {"dz": 0.0, "align": True}


def quat_to_mat(q):  # xyzw
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_axisangle(r):
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if angle < 1e-6:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * np.sin(angle))
    return axis * angle


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Scene:
    def __init__(self, task_id, suite="libero_object", resolution=256, seed=7):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.suite = benchmark.get_benchmark_dict()[suite]()
        self.task = self.suite.get_task(task_id)
        self.meta = cf_tasks.suite_tasks(suite)[task_id]
        bddl = pathlib.Path(get_libero_path("bddl_files")) / self.task.problem_folder / self.task.bddl_file
        self.env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=resolution, camera_widths=resolution)
        self.env.seed(seed)
        self.init_states = self.suite.get_task_init_states(task_id)

    def body_pos(self, name):
        e = self.env.env
        return np.array(e.sim.data.body_xpos[e.obj_body_id[name]])

    def body_mat(self, name):
        e = self.env.env
        return np.array(e.sim.data.body_xmat[e.obj_body_id[name]]).reshape(3, 3)

    def object_extent(self, name):
        """Axis-aligned half extents (world frame) of the object's collision geoms, from MuJoCo geom AABBs."""
        e = self.env.env
        model, data = e.sim.model, e.sim.data
        bid = e.obj_body_id[name]
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in range(model.ngeom):
            b = model.geom_bodyid[g]
            while b > bid:
                b = model.body_parentid[b]
            if b != bid:
                continue
            aabb = np.array(model.geom_aabb[g]).reshape(2, 3)  # center, half-size in geom frame
            r = np.array(data.geom_xmat[g]).reshape(3, 3)
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * aabb[1] + aabb[0]
            w = corners @ r.T + np.array(data.geom_xpos[g])
            lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
        return lo, hi

    def placed(self, name):
        return bool(self.env.evaluate_conditions(["in {} basket_1_contain_region".format(name)]).popitem()[1])


def record_obs(obs):
    return (np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
            np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
            np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"])).astype(np.float32))


def run_episode(scene, obj, init_idx, rng, grasp, max_steps=400, wait=10):
    env = scene.env
    env.reset()
    obs = env.set_init_state(scene.init_states[init_idx])
    for _ in range(wait):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

    lo, hi = scene.object_extent(obj)
    center = (lo + hi) / 2
    size = hi - lo
    top = hi[2]
    basket = scene.body_pos("basket_1")
    r0 = quat_to_mat(obs["robot0_eef_quat"])  # initial, top-down orientation
    # gripper yaw: fingers close along the eef's y axis; align it with the object's shorter horizontal side
    # The fingers close along one horizontal axis; `swap` (from the grasp table) says whether to rotate 90 degrees
    # when the object is narrower along world-x than along world-y.
    yaw = 0.0
    if grasp.get("align", True) and size[0] < size[1]:
        yaw = np.pi / 2
    if grasp.get("flip", False):
        yaw += np.pi / 2
    yaw += rng.uniform(-0.15, 0.15)
    r_target = rotz(yaw) @ r0
    grasp_z = max(center[2] + grasp.get("dz", 0.0), lo[2] + 0.012)
    jitter = rng.normal(0, 0.004, 3)
    gain = rng.uniform(0.8, 1.3)
    noise_std = 0.03

    phases = [
        ("approach", np.array([center[0], center[1], max(top + 0.08, grasp_z + 0.1)]) + jitter, -1.0, 0.012, 120),
        ("descend", np.array([center[0], center[1], grasp_z]) + jitter * [1, 1, 0.3], -1.0, 0.006, 60),
        ("close", None, 1.0, None, 14),
        ("lift", None, 1.0, 0.02, 60),
        ("carry", np.array([basket[0], basket[1], CARRY_Z]) + rng.normal(0, 0.01, 3), 1.0, 0.025, 120),
        ("release", None, -1.0, None, 12),
        ("settle", None, -1.0, None, 30),
    ]
    frames = []
    success_step = None
    t = 0
    for name, target, grip, tol, budget in phases:
        if name == "lift":
            p = obs["robot0_eef_pos"]
            target = np.array([p[0], p[1], LIFT_Z])
        if name in ("close", "release", "settle"):
            target = obs["robot0_eef_pos"] + (np.array([0, 0, -0.004]) if name == "close" else np.array([0, 0, 0.01]))
        for _ in range(budget):
            pos = obs["robot0_eef_pos"]
            err = target - pos
            a_pos = np.clip(gain * err / POS_SCALE * 2.0, -1, 1)
            if np.linalg.norm(a_pos) < 0.05 and name not in ("close", "release", "settle"):
                a_pos = a_pos / max(np.linalg.norm(a_pos), 1e-9) * 0.05
            r_cur = quat_to_mat(obs["robot0_eef_quat"])
            a_rot = np.clip(mat_to_axisangle(r_target @ r_cur.T) / ROT_SCALE * 1.5, -1, 1)
            action = np.concatenate([a_pos + rng.normal(0, noise_std, 3), a_rot + rng.normal(0, noise_std / 2, 3), [grip]])
            action[:6] = np.clip(action[:6], -1, 1)
            img, wrist, state = record_obs(obs)
            frames.append((img, wrist, state, action.astype(np.float32)))
            obs, _, _, _ = env.step(action.tolist())
            t += 1
            if name == "settle" and scene.placed(obj):
                success_step = t
                break
            if tol is not None and np.linalg.norm(err) < tol:
                break
            if t >= max_steps:
                break
        if t >= max_steps:
            break
    success = scene.placed(obj)
    return success, frames


def drop_noops(frames, thresh=1e-4):
    kept, prev_grip = [], None
    for f in frames:
        a = f[3]
        if np.linalg.norm(a[:6]) < thresh and prev_grip is not None and a[6] == prev_grip:
            continue
        kept.append(f)
        prev_grip = a[6]
    return kept


def held_out_pairs():
    """(libero_object scene bddl, object) pairs LIBERO-CF evaluates. No demonstration may use them."""
    return {(t["source_bddl"], t["instructed"]) for t in cf_tasks.suite_tasks("libero_cf_object")}


def save_episode(out, scene, obj, init_idx, frames):
    language = cf_tasks.with_object(scene.meta["language"], cf_tasks.NOUN[cf_tasks._category(obj)])
    path = out / "scene{:02d}_{}_init{:02d}.npz".format(scene.meta["task_id"], obj, init_idx)
    np.savez_compressed(str(path), image=np.stack([f[0] for f in frames]), wrist=np.stack([f[1] for f in frames]),
                        state=np.stack([f[2] for f in frames]), action=np.stack([f[3] for f in frames]),
                        task=np.array(language), scene=np.array(scene.meta["bddl"]), object=np.array(obj),
                        source=np.array("scripted"))
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=int, required=True, help="libero_object task id (scene)")
    p.add_argument("--objects", nargs="*", default=None, help="default: every non-target, non-held-out object")
    p.add_argument("--episodes", type=int, default=20, help="successful episodes wanted per object")
    p.add_argument("--max-attempts", type=int, default=60)
    p.add_argument("--grasp-table", default=str(REPO / "demos/grasp_table.json"))
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene(args.scene)
    held = held_out_pairs()
    table = json.loads(pathlib.Path(args.grasp_table).read_text()) if pathlib.Path(args.grasp_table).exists() else {}
    objs = args.objects or [o for o in scene.meta["scene_objects"] if o != scene.meta["instructed"]]
    stats = {}
    for obj in objs:
        if (scene.meta["bddl"], obj) in held:
            logging.info("skip held-out pair %s / %s", scene.meta["bddl"], obj)
            continue
        grasp = table.get(cf_tasks._category(obj), DEFAULT_GRASP)
        rng = np.random.default_rng(hash((args.seed, args.scene, obj)) % 2 ** 32)
        ok = tried = 0
        for attempt in range(args.max_attempts):
            if ok >= args.episodes:
                break
            init_idx = attempt % len(scene.init_states)
            success, frames = run_episode(scene, obj, init_idx, rng, grasp)
            tried += 1
            if success:
                frames = drop_noops(frames)
                save_episode(out, scene, obj, init_idx + 100 * (attempt // len(scene.init_states)), frames)
                ok += 1
            logging.info("scene %d %s attempt %d init %d: %s (%d frames)", args.scene, obj, attempt, init_idx,
                         success, len(frames))
        stats[obj] = {"success": ok, "attempts": tried}
    (out / "stats_scene{:02d}.json".format(args.scene)).write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
