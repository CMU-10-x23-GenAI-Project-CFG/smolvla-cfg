import argparse
import collections
import functools
import json
import logging
import os
import pathlib
import sys
from datetime import datetime

import imageio
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CF = ROOT / "third_party" / "libero-cf"
sys.path.insert(0, str(CF / "eval"))

import main_cf  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from openpi_client import image_tools  # noqa: E402
from robosuite import macros  # noqa: E402
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING  # noqa: E402

TASKS = json.loads((ROOT / "policy_server" / "pi05_cf" / "controls_v2.json").read_text())["tasks"]
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400,
             "libero_cf_spatial": 220, "libero_cf_spatial_focused": 220, "libero_cf_ood": 220,
             "libero_cf_object": 280, "libero_cf_long": 500}
RECEPTACLES = {"basket_1": "in {} basket_1_contain_region", "plate_1": "on {} plate_1"}
CAMERAS = {"agentview": "observation/empty_image", "robot0_eye_in_hand": "observation/empty_wrist_image"}
PATCH_COVER = 0.25
GRID = 16
MODEL_SIZE = 224


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_cf_object")
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--instruct")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--first-trial", type=int, default=0)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--empty-render", action="store_true")
    parser.add_argument("--patches", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args(argv)


def movable(env):
    return [name for name in env.env.objects_dict if name not in RECEPTACLES]


def positions(env, names):
    sim = env.sim
    return {name: [float(v) for v in sim.data.body_xpos[env.env.obj_body_id[name]]] for name in names}


def placement_conditions(env, names):
    receptacle = [r for r in RECEPTACLES if r in env.env.objects_dict]
    return {name: RECEPTACLES[receptacle[0]].format(name) for name in names} if receptacle else {}


def placements(env, conditions):
    if not conditions:
        return {}
    results = env.evaluate_conditions(list(conditions.values()))
    return {name: bool(results.get(cond, False)) for name, cond in conditions.items()}


def render(env, camera, size):
    convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
    return env.sim.render(camera_name=camera, width=size, height=size, depth=False)[::convention]


def watch_sampling(env):
    inner = env.env
    holder = getattr(inner, "_cf_sampling", None)
    if holder is None:
        holder = {"pre": None, "forced": False, "qpos": None}
        pre_action, update = inner._pre_action, inner._update_observables

        def watched_pre_action(action, policy_step=False):
            holder["pre"] = inner.sim.data.qpos.copy()
            return pre_action(action, policy_step)

        def watched_update(force=False):
            holder["forced"] = force
            update(force=force)
            holder["forced"] = False

        inner._pre_action, inner._update_observables, inner._cf_sampling = watched_pre_action, watched_update, holder
    observable = inner._observables["agentview_image"]
    original = observable._sensor

    @functools.wraps(original)
    def sensor(obs_cache):
        holder["qpos"] = inner.sim.data.qpos.copy() if holder["forced"] or holder["pre"] is None else holder["pre"]
        return original(obs_cache)

    observable._sensor = sensor
    holder["qpos"] = inner.sim.data.qpos.copy()
    return holder


def empty_render(env, names, size, qpos=None):
    sim = env.sim
    saved = {"time": sim.data.time, "qpos": sim.data.qpos.copy(), "qvel": sim.data.qvel.copy(),
             "warm": sim.data.qacc_warmstart.copy(), "ctrl": sim.data.ctrl.copy()}
    if qpos is not None:
        sim.data.qpos[:] = qpos
    for i, name in enumerate(names):
        start, _ = sim.model.get_joint_qpos_addr(env.env.objects_dict[name].joints[-1])
        sim.data.qpos[start:start + 3] = [50.0 + i, 50.0, -20.0]
    sim.forward()
    images = {camera: np.array(render(env, camera, size)) for camera in CAMERAS}
    sim.data.time = saved["time"]
    sim.data.qpos[:] = saved["qpos"]
    sim.data.qvel[:] = saved["qvel"]
    sim.data.ctrl[:] = saved["ctrl"]
    sim.forward()
    sim.data.qacc_warmstart[:] = saved["warm"]
    return images


def prepare_image(image, size):
    image = np.ascontiguousarray(image[::-1, ::-1])
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(image, size, size))


def patch_grid(mask):
    mask = np.asarray(mask, dtype=np.float32)
    idx = ((np.arange(MODEL_SIZE) + 0.5) * mask.shape[0] / MODEL_SIZE).astype(int)
    resized = mask[idx][:, idx]
    cell = MODEL_SIZE // GRID
    return resized.reshape(GRID, cell, GRID, cell).mean(axis=(1, 3))


def object_patches(env, obs, name):
    segmentation = np.asarray(obs["agentview_segmentation_instance"]).squeeze()
    mask = segmentation == env.instance_to_id[name]
    cover = patch_grid(np.ascontiguousarray(mask[::-1, ::-1]))
    top = float(cover.max())
    return cover >= min(PATCH_COVER, 0.5 * top) if top > 0 else np.zeros(cover.shape, dtype=bool)


def make_element(obs, prompt, size):
    image = prepare_image(obs["agentview_image"], size)
    wrist = prepare_image(obs["robot0_eye_in_hand_image"], size)
    element = {
        "observation/image": image,
        "observation/wrist_image": wrist,
        "observation/state": np.concatenate(
            (
                obs["robot0_eef_pos"],
                main_cf._quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        ),
        "prompt": str(prompt),
    }
    return image, element


def step_entry(t, action, obs):
    return {
        "timestep": int(t),
        "action": list(map(float, np.array(action, dtype=float).reshape(-1))),
        "eef_pos": list(map(float, np.array(obs["robot0_eef_pos"], dtype=float).reshape(-1))),
        "eef_quat": list(map(float, np.array(obs["robot0_eef_quat"], dtype=float).reshape(-1))),
        "gripper_qpos": list(map(float, np.array(obs["robot0_gripper_qpos"], dtype=float).reshape(-1))),
    }


def run_episode(env, client, args, prompt, extra, initial_state, conditions, max_steps, body_cache,
                instructed_body):
    env.reset()
    sampled = watch_sampling(env) if args.empty_render else None
    action_plan = collections.deque()
    obs = env.set_init_state(initial_state)
    names = movable(env)
    watch = placement_conditions(env, names)
    record = {"init_positions": positions(env, env.env.objects_dict), "first_close": None, "replans": [],
              "placed_first_t": {name: None for name in watch}}
    touched = {cond: False for cond in conditions}
    touched_any = {name: False for name in names}
    frames, trajectory, states = [], [], []
    done = False
    t = 0
    while t < max_steps + args.num_steps_wait:
        if t < args.num_steps_wait:
            obs, reward, done, info = env.step(main_cf.LIBERO_DUMMY_ACTION)
            t += 1
            continue
        image, element = make_element(obs, prompt, args.resize)
        frames.append(image)
        if not action_plan:
            states.append(np.array(env.get_sim_state()))
            record["replans"].append(int(t))
            for name, placed in placements(env, watch).items():
                if placed and record["placed_first_t"][name] is None:
                    record["placed_first_t"][name] = int(t)
            element.update(extra)
            element["t"] = int(t)
            if args.empty_render:
                rendered = empty_render(env, names, main_cf.LIBERO_ENV_RESOLUTION, sampled["qpos"])
                for camera, image_empty in rendered.items():
                    element[CAMERAS[camera]] = prepare_image(image_empty, args.resize)
            if args.patches:
                element["observation/instructed_patches"] = object_patches(env, obs, instructed_body)
            action_chunk = client.infer(element)["actions"]
            if action_chunk.ndim == 1:
                action_chunk = action_chunk.reshape(1, -1)
            assert len(action_chunk) >= args.replan_steps, (len(action_chunk), args.replan_steps)
            action_plan.extend(action_chunk[: args.replan_steps])
        action = action_plan.popleft()
        obs, reward, done, info = env.step(action.tolist())
        contacts = main_cf._get_gripper_contact_body_names(env)
        for cond in conditions:
            if not touched[cond] and body_cache.get(cond) in contacts:
                touched[cond] = True
        for name in names:
            if not touched_any[name] and name in contacts:
                touched_any[name] = True
        trajectory.append(step_entry(t, action, obs))
        if record["first_close"] is None and action[6] > 0:
            record["first_close"] = {"t": int(t), "eef_pos": trajectory[-1]["eef_pos"],
                                     "positions": positions(env, names)}
        if done:
            break
        t += 1
    results = env.evaluate_conditions(conditions) if conditions else {}
    record.update(done=bool(done), touched=touched, touched_any=touched_any, steps=trajectory,
                  cond_results={c: bool(results.get(c, False)) for c in conditions},
                  placements=placements(env, watch), final_positions=positions(env, names),
                  states=np.array(states), frames=frames)
    return record


def main(argv=None):
    args = parse_args(argv)
    np.random.seed(args.seed)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    initial_states = suite.get_task_init_states(args.task_id)

    main_cf.exp_name = f"{args.suite}-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    save_path = pathlib.Path("rollouts") / main_cf.exp_name
    for sub in ("videos", "trajectories", "states"):
        (save_path / sub).mkdir(parents=True, exist_ok=True)
    main_cf._setup_logging(str(save_path / "videos"), args.suite)
    logging.info(f"Task suite: {args.suite}")

    conditions_db = main_cf._load_custom_conditions_db(args.suite)
    env, description = main_cf._get_libero_env(task, main_cf.LIBERO_ENV_RESOLUTION, args.seed)
    task_bddl_file = task.problem_folder + "/" + task.bddl_file
    task_segment = os.path.basename(task_bddl_file).replace(".bddl", "")
    task_key = task_bddl_file[: -len(".bddl")]
    conditions = main_cf._get_conditions_for_task(conditions_db, task_bddl_file) if conditions_db is not None else []
    body_cache = {}
    if conditions:
        env.set_success_any_conditions(conditions)
        for cond in conditions:
            subject = main_cf._condition_subject_token(cond)
            body_cache[cond] = main_cf._resolve_instance_root_body_name(env, subject)
            logging.info(f"[Mapping] subject '{subject}' -> root body '{body_cache[cond]}'")

    prompt = str(description)
    instructed_body = default_body(task_key, env)
    if args.instruct:
        instructed = args.instruct.replace("_", " ")
        instructed_body = instructed.replace(" ", "_") + "_1"
        assert instructed_body in env.env.objects_dict, (instructed_body, sorted(env.env.objects_dict))
        prompt = f"pick up the {instructed} and place it in the basket"
    extra = {"task_key": task_key, "instructed": args.instruct.replace("_", " ") if args.instruct else ""}
    client = main_cf._websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    stats = {c: {"episodes": 0, "touches": 0, "successes": 0} for c in conditions}
    successes = 0
    for episode in range(args.first_trial, args.trials):
        logging.info(f"\nTask description: {prompt}")
        logging.info(f"Starting episode {episode + 1}...")
        record = run_episode(env, client, args, prompt, {**extra, "episode": int(episode)}, initial_states[episode],
                             conditions, MAX_STEPS[args.suite], body_cache, instructed_body)
        done = record["done"]
        successes += int(done)
        success_cond = None
        for cond in conditions:
            stats[cond]["episodes"] += 1
            stats[cond]["touches"] += int(record["touched"][cond])
            if record["cond_results"][cond]:
                stats[cond]["successes"] += 1
                success_cond = cond
        suffix = "success" if done else "failure"
        name = f"rollout_{task_segment}_{episode:03d}_{suffix}"
        if conditions and done:
            name += f"_({success_cond})"
        if not args.no_video:
            imageio.mimwrite(save_path / "videos" / f"{name}.mp4", [np.asarray(x) for x in record["frames"]], fps=10)
        np.savez_compressed(save_path / "states" / f"{name}.npz", states=record["states"],
                            replans=np.array(record["replans"]))
        summary = {
            "task_description": prompt,
            "episode_index": int(episode),
            "result": suffix,
            "task_key": task_key,
            "suite": args.suite,
            "task_id": int(args.task_id),
            "instructed": extra["instructed"] or None,
            "seed": int(args.seed),
            "empty_render": bool(args.empty_render),
            "placements": record["placements"],
            "placed_first_t": record["placed_first_t"],
            "touched_any": record["touched_any"],
            "init_positions": record["init_positions"],
            "final_positions": record["final_positions"],
            "first_close": record["first_close"],
            "replans": record["replans"],
        }
        if conditions:
            summary["conditions"] = list(conditions)
            summary["per_condition"] = [{"condition": c, "touched": bool(record["touched"][c]),
                                         "success": bool(record["cond_results"][c])} for c in conditions]
        summary["steps"] = record["steps"]
        traj_path = save_path / "trajectories" / f"{name}.json"
        with open(traj_path, "w") as f:
            json.dump(summary, f, indent=2)
        logging.info(f"Wrote episode trajectory to {traj_path}")
        if conditions:
            for cond in conditions:
                s = stats[cond]
                logging.info(f"[Cond] {cond} - touches: {s['touches']}/{s['episodes']}  ({s['touches'] / s['episodes'] * 100:.1f}%)")
                logging.info(f"[Cond] {cond} - successes: {s['successes']}/{s['episodes']}  ({s['successes'] / s['episodes'] * 100:.1f}%)")
        else:
            logging.info(f"Success: {done}")
            logging.info(f"# successes: {successes} ({successes / (episode - args.first_trial + 1) * 100:.1f}%)")
        placed = sorted(n for n, v in record["placements"].items() if v)
        logging.info(f"[Placed] episode {episode}: {placed}")

    logging.info("-" * 50)
    logging.info(f"Final results for task: {task_segment}")
    if conditions:
        for cond in conditions:
            s = stats[cond]
            logging.info(f"[Task] Condition '{cond}' - touch rate: {s['touches']}/{s['episodes']}  ({s['touches'] / s['episodes'] * 100:.1f}%)")
            logging.info(f"[Task] Condition '{cond}' - success rate: {s['successes']}/{s['episodes']}  ({s['successes'] / s['episodes'] * 100:.1f}%)")
    else:
        logging.info(f"Current task success rate: {float(successes) / float(args.trials - args.first_trial)}")
    logging.info("-" * 50)
    env.close()


def default_body(task_key, env):
    entry = TASKS.get(task_key, {})
    if "instructed_body" in entry:
        return entry["instructed_body"]
    if entry.get("instructed"):
        return entry["instructed"].replace(" ", "_") + "_1"
    return env.env.obj_of_interest[0]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
