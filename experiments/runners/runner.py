"""Run a batch of evaluation units on one GPU box.

    python3 experiments/runners/runner.py experiments/jobs/p1-screen_cfg-b.json

Job file:
{
  "model": "pi05" | "smolvla",
  "checkpoint": "...",                 (optional; smolvla checkpoint dir or hub id)
  "servers": 2, "workers": 7,           policy-server processes (each holds a model copy) and evaluator processes
  "out": "results/part1",
  "units": [{"name": "cfg-train-w2", "spec": "method=cfg,neg=train,w=2", "suite": "libero_cf_object",
             "tasks": [0], "trials": [0, 10], "capture": "none", "video": 0}, ...]
}

Every spec is served on every server process (port = base + 100 * server + spec index); units are spread round-robin
over servers. A unit whose output already holds all its trials is skipped, so a job can simply be re-run to resume.
"""

import concurrent.futures as cf
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
SIM_PY = REPO / "envs/sim/.venv/bin/python"
POLICY_PY = REPO / "envs/policy/.venv/bin/python"
OPENPI = REPO / "third_party/libero-cf/openpi-cf"
OPENPI_PY = OPENPI / ".venv/bin/python"
CF = REPO / "third_party/libero-cf"
BASE_PORT = 9000


def unit_dir(out, u):
    return REPO / out / u["name"] / u["suite"]


def unit_done(out, u):
    d = unit_dir(out, u)
    lo, hi = u["trials"]
    for t in u["tasks"]:
        f = d / "task{:02d}_trials{:02d}-{:02d}.jsonl".format(t, lo, hi)
        if not f.exists() or len(f.read_text().splitlines()) < hi - lo:
            return False
    return True


def port_open(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_servers(job, specs, logdir):
    procs = []
    n = job["servers"]
    for j in range(n):
        jobs = ["{}@{}".format(BASE_PORT + 100 * j + i, s) for i, s in enumerate(specs)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(job.get("gpu", 0)))
        if job["model"] == "pi05":
            env.update(XLA_PYTHON_CLIENT_PREALLOCATE="false",
                       PYTHONPATH="{}:{}:{}".format(REPO, REPO / "policy_server", OPENPI / "src"))
            cmd = [str(OPENPI_PY), "-m", "pi05_cf.serve", "--jobs", *jobs]
        else:
            env.update(PYTHONPATH="{}:{}".format(REPO, REPO / "policy_server"))
            cmd = [str(POLICY_PY), "-m", "smolvla_cf.serve", "--jobs", *jobs]
        if job.get("checkpoint"):
            cmd += ["--checkpoint", job["checkpoint"]]
        log = open(logdir / "server{}.log".format(j), "a")
        procs.append(subprocess.Popen(cmd, cwd=REPO / "policy_server", env=env, stdout=log, stderr=subprocess.STDOUT))
        if j == 0:  # let the first one download / warm caches alone
            wait_ports([BASE_PORT + i for i in range(len(specs))], procs)
    wait_ports([BASE_PORT + 100 * j + i for j in range(n) for i in range(len(specs))], procs)
    return procs


def wait_ports(ports, procs, timeout=3600):
    t0 = time.time()
    while not all(port_open(p) for p in ports):
        if any(p.poll() is not None for p in procs):
            raise RuntimeError("a policy server exited during startup")
        if time.time() - t0 > timeout:
            raise TimeoutError(ports)
        time.sleep(5)


def run_unit(job, specs, k, u, logdir):
    if unit_done(job["out"], u):
        return u["name"], "skip"
    port = BASE_PORT + 100 * (k % job["servers"]) + specs.index(u["spec"])
    out = unit_dir(job["out"], u)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH="{}:{}".format(CF, REPO), LIBERO_CONFIG_PATH=str(REPO / ".libero"),
               MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(job.get("gpu", 0)), OMP_NUM_THREADS="1")
    resize = 256 if job["model"] == "smolvla" else 224
    cmd = [str(SIM_PY), str(REPO / "eval/run_cf.py"), "--suite", u["suite"], "--port", str(port),
           "--tasks", *map(str, u["tasks"]), "--trial-start", str(u["trials"][0]), "--trial-end", str(u["trials"][1]),
           "--resize-size", str(resize), "--out", str(out), "--tag", u["name"],
           "--capture", u.get("capture", "none"), "--video", str(u.get("video", 0))]
    for attempt in range(5):
        with open(logdir / "{}_{}_t{}_{}.log".format(u["name"], u["suite"], u["tasks"][0], u["trials"][0]), "a") as log:
            rc = subprocess.call(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        if unit_done(job["out"], u):
            return u["name"], "ok"
    return u["name"], "FAILED rc={}".format(rc)


def main():
    job = json.loads(pathlib.Path(sys.argv[1]).read_text())
    units = job["units"]
    todo = [u for u in units if not unit_done(job["out"], u)]
    print("{} units, {} to run".format(len(units), len(todo)), flush=True)
    if not todo:
        return
    specs = sorted({u["spec"] for u in todo})
    logdir = REPO / job["out"] / "_logs" / pathlib.Path(sys.argv[1]).stem
    logdir.mkdir(parents=True, exist_ok=True)
    servers = start_servers(job, specs, logdir)
    print("servers up", flush=True)
    try:
        with cf.ThreadPoolExecutor(job["workers"]) as pool:
            futures = [pool.submit(run_unit, job, specs, k, u, logdir) for k, u in enumerate(todo)]
            for i, f in enumerate(cf.as_completed(futures)):
                print("[{}/{}] {} {}".format(i + 1, len(todo), *f.result()), flush=True)
    finally:
        for p in servers:
            p.terminate()
        for p in servers:
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
    print("JOB_DONE", flush=True)


if __name__ == "__main__":
    main()
