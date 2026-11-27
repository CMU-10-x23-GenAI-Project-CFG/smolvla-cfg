"""LIBERO / LIBERO-CF evaluator (Python 3.8, sim env).

Follows upstream eval/main_cf.py exactly for the rollout itself (env construction, seed, 10 wait steps, 180-degree image
rotation, replan every 5 steps, OR-termination on the benchmark's conditions, max_steps per suite), and adds:

  * any task subset and trial range  (screens use trials 0-9, confirmations 10-49)
  * one JSON line per episode: placement of every scene object, touches, first grasp, latency
  * first-grasp classification: which object the gripper first closes on (instructed / distractor / other / nothing)
  * `noise_seed` sent with every request, a pure function of (suite, task, trial, chunk): every method sees the same
    initial noise for the same chunk (common random numbers -> paired comparisons)
  * optional capture of observations + executed actions, used to fit the guidance schedule (Eq. 2)
"""

import argparse
import collections
import json
import logging
import math
import os
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cfgvla import tasks as cf_tasks  # noqa: E402

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
MAX_STEPS = {
    "libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520,
    "libero_cf_spatial": 220, "libero_cf_object": 280, "libero_cf_long": 500,
}
SUITE_SEED_OFFSET = {"libero_cf_object": 1, "libero_cf_spatial": 2, "libero_object": 3, "libero_spatial": 4}
GRASP_WINDOW = 15  # env steps after the first close command in which a two-finger contact counts as the grasp


def quat2axisangle(quat):
    quat = np.array(quat, dtype=float)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class Contacts:
    """Maps MuJoCo bodies to scene-object instances and reports which instances each finger touches."""

    def __init__(self, env, instances):
        model = env.sim.model
        self.model = model
        self.root_to_instance = {}
        for inst in instances:
            root = self._resolve_root(inst)
            if root is not None:
                self.root_to_instance[root] = inst

    def _body_name(self, bid):
        try:
            return self.model.body_id2name(int(bid)) or ""
        except Exception:
            return ""

    def _root(self, bid):
        parent = int(self.model.body_parentid[bid])
        while parent > 0:
            bid = parent
            parent = int(self.model.body_parentid[bid])
        return bid

    def _resolve_root(self, inst):
        try:
            self.model.body_name2id(inst)
            return inst
        except Exception:
            pass
        roots = collections.Counter()
        for bid in range(int(self.model.nbody)):
            if self._body_name(bid).startswith(inst):
                roots[self._body_name(self._root(bid))] += 1
        return roots.most_common(1)[0][0] if roots else None

    @staticmethod
    def _finger_side(name):
        n = name.lower()
        if "leftfinger" in n or "finger_joint1" in n or "left_inner" in n:
            return "L"
        if "rightfinger" in n or "finger_joint2" in n or "right_inner" in n:
            return "R"
        if "gripper" in n or "finger" in n or "hand" in n:
            return "G"
        return None

    def touching(self, env):
        """dict instance -> set of gripper sides ('L', 'R', 'G') in contact this step."""
        data = env.sim.data
        out = collections.defaultdict(set)
        for i in range(int(data.ncon)):
            c = data.contact[i]
            b1 = int(self.model.geom_bodyid[int(c.geom1)])
            b2 = int(self.model.geom_bodyid[int(c.geom2)])
            for g, o in ((b1, b2), (b2, b1)):
                side = self._finger_side(self._body_name(g))
                if side is None:
                    continue
                inst = self.root_to_instance.get(self._body_name(self._root(o)))
                if inst is not None:
                    out[inst].add(side)
        return out


def placement_condition(suite, instance):
    if "object" in suite:
        return "in {} basket_1_contain_region".format(instance)
    return "on {} plate_1".format(instance)


def load_conditions(suite):
    from libero.libero import get_libero_path

    path = pathlib.Path(get_libero_path("conditions")) / "{}.json".format(suite)
    return json.loads(path.read_text()) if path.exists() else None


def run(args):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy as _wcp

    np.random.seed(args.seed)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    meta = cf_tasks.suite_tasks(args.suite)
    conditions_db = load_conditions(args.suite)
    max_steps = MAX_STEPS[args.suite]
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = _wcp.WebsocketClientPolicy(args.host, args.port)
    server_meta = client.get_server_metadata()

    for task_id in args.tasks:
        task = suite.get_task(task_id)
        info = meta[task_id]
        assert info["language"] == task.language, (info["language"], task.language)
        out_file = out_dir / "task{:02d}_trials{:02d}-{:02d}.jsonl".format(task_id, args.trial_start, args.trial_end)
        done_trials = set()
        if out_file.exists():
            for line in out_file.read_text().splitlines():
                done_trials.add(json.loads(line)["trial"])
        init_states = suite.get_task_init_states(task_id)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=LIBERO_ENV_RESOLUTION,
                                 camera_widths=LIBERO_ENV_RESOLUTION)
        env.seed(args.seed)
        term_conditions = []
        if conditions_db is not None:
            term_conditions = conditions_db[info["bddl"]]
            env.set_success_any_conditions(term_conditions)
        objects = info["scene_objects"]
        eval_conditions = [placement_condition(args.suite, o) for o in objects]
        contacts = None

        for trial in range(args.trial_start, args.trial_end):
            if trial in done_trials:
                continue
            t_episode = time.monotonic()
            env.reset()
            obs = env.set_init_state(init_states[trial])
            if contacts is None:
                contacts = Contacts(env, objects)
            plan = collections.deque()
            touched = {o: False for o in objects}
            first_close_step = None
            first_grasp = None
            first_close_near = None
            prev_grip_cmd = -1.0
            infer_ms, roundtrip_ms = [], []
            chunk_idx = 0
            replay, capture_obs, capture_actions, trace = [], [], [], []
            error = None  # kept in the record schema; episodes with errors are never written
            done = False
            t = 0
            while t < max_steps + args.num_steps_wait:
                try:
                    if t < args.num_steps_wait:
                        obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
                    wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, args.resize_size, args.resize_size))
                    if args.video:
                        replay.append(img)
                    if not plan:
                        state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                                obs["robot0_gripper_qpos"]))
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist,
                            "observation/state": state,
                            "prompt": str(task.language),
                            "suite": args.suite,
                            "task_id": int(task_id),
                            "noise_seed": int(SUITE_SEED_OFFSET.get(args.suite, 9) * 10 ** 8 + task_id * 10 ** 6
                                              + trial * 10 ** 3 + chunk_idx),
                        }
                        t0 = time.monotonic()
                        result = client.infer(element)
                        roundtrip_ms.append((time.monotonic() - t0) * 1000.0)
                        if "error" in result:
                            raise RuntimeError("server: " + str(result["error"]))
                        infer_ms.append(float(result.get("infer_ms", float("nan"))))
                        chunk = np.asarray(result["actions"])
                        if chunk.ndim == 1:
                            chunk = chunk.reshape(1, -1)
                        assert len(chunk) >= args.replan_steps
                        plan.extend(chunk[: args.replan_steps])
                        if args.capture:
                            capture_obs.append((t, img, wrist, state))
                        chunk_idx += 1
                    action = np.asarray(plan.popleft(), dtype=float)
                    if args.capture:
                        capture_actions.append(action)
                    obs, _, done, _ = env.step(action.tolist())
                    # gripper bookkeeping: -1 open, +1 close
                    touching = contacts.touching(env)
                    for o, sides in touching.items():
                        touched[o] = True
                    if first_close_step is None and action[-1] > 0 and prev_grip_cmd <= 0:
                        first_close_step = t
                        eef = np.asarray(obs["robot0_eef_pos"])
                        dists = {o: float(np.linalg.norm(env.env.sim.data.body_xpos[env.env.obj_body_id[o]][:2] - eef[:2]))
                                 for o in objects}
                        nearest = min(dists, key=dists.get)
                        first_close_near = (nearest, dists[nearest])
                    if first_close_step is not None and first_grasp is None:
                        held = [o for o, sides in touching.items() if "L" in sides and "R" in sides]
                        if held:
                            first_grasp = held[0]
                        elif t - first_close_step >= GRASP_WINDOW or action[-1] <= 0:
                            first_grasp = "nothing"
                    prev_grip_cmd = action[-1]
                    if args.trace:
                        trace.append([int(t), float(action[-1]), float(np.sum(np.abs(obs["robot0_gripper_qpos"]))),
                                      {o: "".join(sorted(sd)) for o, sd in touching.items()}])
                    if done:
                        break
                    t += 1
                except Exception:  # noqa: BLE001
                    # Never record an infrastructure failure as a failed episode: exit without writing this trial;
                    # the runner retries and the evaluator resumes from the first unwritten trial.
                    logging.exception("episode error; aborting without recording trial %d", trial)
                    env.close()
                    sys.exit(3)

            placed = env.evaluate_conditions(eval_conditions)
            placed = {o: bool(placed.get(c, False)) for o, c in zip(objects, eval_conditions)}
            if first_grasp is None:
                first_grasp = "never" if first_close_step is None else "nothing"
            def category(obj):
                return ("instructed" if obj == info["instructed"] else "distractor" if obj == info["distractor"]
                        else obj if obj in ("nothing", "never") else "other")

            # attempted object: the one held at the first close, else the nearest object (xy) if within 6 cm
            if first_grasp not in ("nothing", "never"):
                attempted = first_grasp
            elif first_close_near is not None and first_close_near[1] < 0.06:
                attempted = first_close_near[0]
            else:
                attempted = first_grasp
            fg_cat = ("instructed" if first_grasp == info["instructed"] else
                      "distractor" if first_grasp == info["distractor"] else
                      first_grasp if first_grasp in ("nothing", "never") else "other")
            record = {
                "suite": args.suite, "task_id": task_id, "trial": trial, "language": task.language,
                "spec": server_meta.get("spec"), "tag": args.tag,
                "instructed": info["instructed"], "distractor": info["distractor"],
                "instructed_placed": placed.get(info["instructed"], False),
                "distractor_placed": placed.get(info["distractor"], False) if info["distractor"] != info["instructed"] else None,
                "other_placed": any(v for o, v in placed.items() if o not in (info["instructed"], info["distractor"])),
                "placed": placed, "touched": touched, "first_grasp": first_grasp, "first_grasp_cat": fg_cat,
                "first_attempt": attempted, "first_attempt_cat": category(attempted),
                "first_close_near": first_close_near,
                "done": bool(done), "steps": int(t - args.num_steps_wait), "chunks": chunk_idx,
                "infer_ms_mean": float(np.nanmean(infer_ms)) if infer_ms else None,
                "infer_ms_median": float(np.nanmedian(infer_ms)) if infer_ms else None,
                "roundtrip_ms_median": float(np.median(roundtrip_ms)) if roundtrip_ms else None,
                "episode_s": time.monotonic() - t_episode, "error": error,
            }
            if args.trace:
                record["trace"] = trace
            with open(out_file, "a") as f:
                f.write(json.dumps(record) + "\n")
            logging.info("task %d trial %d: instructed=%s distractor=%s grasp=%s (%.0fs)", task_id, trial,
                         record["instructed_placed"], record["distractor_placed"], fg_cat, record["episode_s"])
            if args.video and trial < args.trial_start + args.video:
                import imageio

                vdir = out_dir / "videos"
                vdir.mkdir(exist_ok=True)
                imageio.mimwrite(str(vdir / "task{:02d}_trial{:02d}_{}.mp4".format(task_id, trial, fg_cat)),
                                 replay, fps=10)
            want = args.capture == "all" or (args.capture == "success" and record["instructed_placed"])
            if want and capture_obs:
                cdir = out_dir / "capture"
                cdir.mkdir(exist_ok=True)
                np.savez_compressed(
                    str(cdir / "task{:02d}_trial{:02d}.npz".format(task_id, trial)),
                    step=np.array([c[0] for c in capture_obs]) - args.num_steps_wait,
                    image=np.stack([c[1] for c in capture_obs]), wrist=np.stack([c[2] for c in capture_obs]),
                    state=np.stack([c[3] for c in capture_obs]).astype(np.float32),
                    actions=np.stack(capture_actions).astype(np.float32),
                    prompt=np.array(task.language), task_id=task_id, suite=np.array(args.suite),
                    instructed_placed=record["instructed_placed"],
                )
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--tasks", type=int, nargs="+", required=True)
    p.add_argument("--trial-start", type=int, default=0)
    p.add_argument("--trial-end", type=int, default=50)
    p.add_argument("--resize-size", type=int, default=224)
    p.add_argument("--replan-steps", type=int, default=5)
    p.add_argument("--num-steps-wait", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--video", type=int, default=0, help="save videos of the first N trials")
    p.add_argument("--trace", action="store_true", help="store per-step gripper command/width/contacts")
    p.add_argument("--capture", choices=["none", "success", "all"], default="none")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
