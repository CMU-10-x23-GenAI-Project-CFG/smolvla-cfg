import argparse
import fcntl
import glob
import os
import re
import signal
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
CF = f"{REPO}/third_party/libero-cf"
SIM = f"{REPO}/envs/sim/.venv/bin/python"
POLICY = f"{REPO}/envs/policy/.venv/bin/python"
OPENPI = f"{CF}/openpi-cf"
PI05 = [f"{OPENPI}/.venv/bin/python", f"{REPO}/policy_server/pi05_cf/serve_base.py"]
LOCK = f"{REPO}/results/.sweep.lock"
TASK_COUNTS = {"libero_cf_spatial": 15, "libero_cf_ood": 15}
LIMIT = 3
MAX_ATTEMPTS = 10
MIN_START_GB = 10
MIN_RUN_GB = 3
STALE_SECONDS = 600

CONFIGS = {"baseline": ["--null", "none"]}
for scale in ["1.5", "2", "3", "4", "6"]:
    for null in ["mask", "negative"]:
        CONFIGS[f"{null}_w{scale}"] = ["--null", null, "--scale", scale]

ENV = dict(
    os.environ,
    HF_HUB_OFFLINE="1",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    MUJOCO_GL="egl",
    PYTHONPATH=CF,
    LIBERO_CONFIG_PATH=f"{REPO}/.libero",
)


def available_gb():
    with open("/proc/meminfo") as f:
        return int(re.search(r"MemAvailable:\s+(\d+)", f.read()).group(1)) / 1048576


def foreign_gpu_pids(running, extra=()):
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
    if result.returncode != 0:
        return ["nvidia-smi failed"]
    ours = {p.pid for job in running for p in (job.server, job.client)} | set(extra)
    return [pid for pid in result.stdout.split() if int(pid) not in ours]


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


class Job:
    def __init__(self, sweep, suite, name, flags, port):
        self.sweep, self.suite, self.name, self.flags, self.port = sweep, suite, name, flags, port
        self.tasks = TASK_COUNTS.get(suite, 10)
        self.attempt = 0
        self.server = self.client = None

    def read_logs(self):
        return "".join(open(p, errors="ignore").read() for p in sorted(glob.glob(f"{self.sweep.root}/{self.name}/attempt_*/client.log")))

    def tasks_done(self):
        return self.read_logs().count("Final results for task")

    def start(self):
        self.attempt += 1
        start_task = self.tasks_done()
        number = len(glob.glob(f"{self.sweep.root}/{self.name}/attempt_*")) + 1
        self.dir = f"{self.sweep.root}/{self.name}/attempt_{number}"
        os.makedirs(self.dir)
        if self.sweep.shared:
            self.server = self.sweep.shared
        else:
            self.server = subprocess.Popen(
                [POLICY, "-m", "smolvla_cf.serve_perstep", "--port", str(self.port), *self.flags],
                stdout=open(f"{self.dir}/server.log", "w"), stderr=subprocess.STDOUT, env=ENV, cwd=self.dir, start_new_session=True,
            )
        self.client = subprocess.Popen(
            [SIM, "-X", "faulthandler", f"{CF}/eval/main_cf.py", "--args.task_suite_name", self.suite,
             "--args.port", str(self.port), "--args.resize_size", "256", "--args.num_trials_per_task", str(self.sweep.trials),
             "--args.starting_task_id", str(start_task)],
            stdout=open(f"{self.dir}/client.log", "w"), stderr=subprocess.STDOUT, env=ENV, cwd=self.dir, start_new_session=True,
        )
        self.sweep.log(f"START {self.name} attempt={self.attempt} from_task={start_task} avail={available_gb():.0f}GB")

    def halt(self):
        stop(self.client)
        if self.server is not self.sweep.shared:
            stop(self.server)

    def problem(self):
        log_path = f"{self.dir}/client.log"
        if self.server.poll() is not None:
            return "server died"
        if open(log_path, errors="ignore").read().count("Caught exception"):
            return "caught exception"
        if time.time() - os.path.getmtime(log_path) > STALE_SECONDS:
            return "stale log"
        return None


class Sweep:
    def __init__(self, root, trials, suites, names, policy="smolvla"):
        self.root, self.trials, self.policy = root, trials, policy
        self.shared = None
        self.server_starts = 0
        pairs = [(suite, name) for suite in suites for name in names]
        self.pending = [Job(self, suite, name if len(suites) == 1 else f"{suite}-{name}", CONFIGS[name],
                            8200 + list(CONFIGS).index(name) if len(suites) == 1 else 8300 + i)
                        for i, (suite, name) in enumerate(pairs)]
        self.pending = [job for job in self.pending if job.tasks_done() < job.tasks]
        self.running = []
        self.limit = LIMIT
        self.waiting_on = None

    def log(self, message):
        with open(f"{self.root}/events.log", "a") as f:
            f.write(f"{time.strftime('%F %T')} {message}\n")

    def retire(self, job, reason):
        job.halt()
        self.running.remove(job)
        done = job.tasks_done()
        if done >= job.tasks:
            self.log(f"DONE {job.name} tasks={done}")
        elif job.attempt < MAX_ATTEMPTS:
            self.log(f"RESTART {job.name}: {reason} tasks={done}")
            self.pending.insert(0, job)
        else:
            self.log(f"GAVE_UP {job.name}: {reason} tasks={done}")

    def start_shared(self):
        jobs = self.running + self.pending
        specs = [f"{job.port}:{job.flags[1]}:{job.flags[3] if len(job.flags) > 2 else 1}" for job in jobs]
        self.server_starts += 1
        self.shared = subprocess.Popen(
            [*PI05, "--jobs", *specs], stdout=open(f"{self.root}/pi05_server_{self.server_starts}.log", "w"),
            stderr=subprocess.STDOUT, env=dict(ENV, PYTHONPATH=f"{OPENPI}/src", XLA_PYTHON_CLIENT_PREALLOCATE="false"),
            cwd=self.root, start_new_session=True,
        )
        self.log(f"SERVER start {self.server_starts} pid={self.shared.pid} jobs={specs}")

    def check_shared(self):
        if self.shared.poll() is None:
            return True
        self.log(f"SERVER died exit={self.shared.returncode}")
        for job in list(self.running):
            self.retire(job, "server died")
        if self.server_starts >= 5 or not self.pending:
            return False
        self.start_shared()
        return True

    def may_start(self):
        foreign = foreign_gpu_pids(self.running, [self.shared.pid] if self.shared else [])
        if foreign != self.waiting_on and (foreign or self.waiting_on):
            self.log(f"GPU_BUSY {foreign}" if foreign else "GPU_CLEAR")
        self.waiting_on = foreign
        return not foreign and available_gb() >= MIN_START_GB

    def run(self):
        self.log(f"QUEUE start configs={len(self.pending)} limit={self.limit} trials={self.trials}")
        if self.policy == "pi05" and self.pending:
            self.start_shared()
        while self.pending or self.running:
            if self.shared and not self.check_shared():
                self.log("QUEUE stopping: policy server keeps dying")
                break
            for job in list(self.running):
                code = job.client.poll()
                if code is not None:
                    self.retire(job, f"exit={code}")
                    continue
                problem = job.problem()
                if problem:
                    self.retire(job, problem)
            if self.running and available_gb() < MIN_RUN_GB:
                job = self.running.pop()
                job.halt()
                job.attempt -= 1
                self.pending.insert(0, job)
                self.limit = max(1, self.limit - 1)
                self.log(f"LOW_MEMORY stopped {job.name}, limit={self.limit}")
            while self.pending and len(self.running) < self.limit and self.may_start():
                job = self.pending.pop(0)
                job.start()
                self.running.append(job)
                time.sleep(30)
            time.sleep(20)
        for job in list(self.running):
            job.halt()
        if self.shared:
            stop(self.shared)
        self.log("QUEUE finished")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=f"{REPO}/results/sweep_cf_object")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--cpus", default="0-23")
    parser.add_argument("--suites", nargs="+", default=["libero_cf_object"])
    parser.add_argument("--policy", default="smolvla", choices=["smolvla", "pi05"])
    args = parser.parse_args()

    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another sweep is already running")

    os.makedirs(args.root, exist_ok=True)
    first, last = map(int, args.cpus.split("-"))
    os.sched_setaffinity(0, range(first, last + 1))
    Sweep(args.root, args.trials, args.suites, args.configs, args.policy).run()


if __name__ == "__main__":
    main()
