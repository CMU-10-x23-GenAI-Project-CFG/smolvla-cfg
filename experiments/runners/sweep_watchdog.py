import argparse
import glob
import os
import re
import signal
import subprocess
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
SERVER = f"{REPO}/envs/policy/.venv/bin/python -m smolvla_cf.serve_perstep"
CLIENT = f"{REPO}/envs/sim/.venv/bin/python -X faulthandler {REPO}/third_party/libero-cf/eval/main_cf.py"
PI05 = f"{REPO}/third_party/libero-cf/openpi-cf/.venv/bin/python {REPO}/policy_server/pi05_cf/serve_base.py"


def processes():
    out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout
    found = {"orchestrator": [], "server": [], "client": []}
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if cmd.startswith("python3 ") and "run_sweep.py" in cmd:
            found["orchestrator"].append(int(pid))
        elif cmd.startswith(SERVER) or cmd.startswith(PI05):
            found["server"].append(int(pid))
        elif cmd.startswith(CLIENT):
            found["client"].append(int(pid))
    return found


def available_gb():
    with open("/proc/meminfo") as f:
        return int(re.search(r"MemAvailable:\s+(\d+)", f.read()).group(1)) / 1048576


def gpu():
    fields = "temperature.gpu,memory.used,power.draw,utilization.gpu"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    temp, memory, power, util = [float(x) for x in out.split(",")]
    return temp, memory, power, util


def gpu_pids():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    return {int(x) for x in out.split()}


def machine_checks():
    counts = {}
    for line in open("/proc/interrupts"):
        name, _, rest = line.strip().partition(":")
        if name in ("MCE", "THR", "TRM"):
            counts[name] = sum(int(x) for x in rest.split() if x.isdigit())
    return counts


def cpu_temp():
    for hwmon in glob.glob("/sys/class/hwmon/hwmon*"):
        if open(f"{hwmon}/name").read().strip() == "coretemp":
            return max(int(open(p).read()) / 1000 for p in glob.glob(f"{hwmon}/temp*_input"))
    return 0.0


def kill_all():
    for _ in range(5):
        found = processes()
        pids = found["orchestrator"] + found["server"] + found["client"]
        if not pids:
            return
        for pid in found["orchestrator"] + pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--max-configs", type=int, default=3)
    parser.add_argument("--min-gb", type=float, default=4)
    parser.add_argument("--max-gpu-temp", type=float, default=88)
    parser.add_argument("--max-cpu-temp", type=float, default=98)
    parser.add_argument("--exit-when-idle", type=int, default=120)
    args = parser.parse_args()

    def event(message):
        line = f"{time.strftime('%F %T')} {message}"
        print(line, flush=True)
        with open(args.log, "a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    event(f"WATCHDOG start max_configs={args.max_configs} min_gb={args.min_gb}")
    idle_since = time.time()
    last_status = 0
    hot = 0
    checks = machine_checks()
    event(f"MACHINE_CHECKS {checks}")
    foreign_seen = set()
    while True:
        found = processes()
        memory = available_gb()
        reason = None
        if len(found["server"]) > args.max_configs or len(found["client"]) > args.max_configs or len(found["orchestrator"]) > 1:
            reason = f"too many processes {({k: len(v) for k, v in found.items()})}"
        elif memory < args.min_gb:
            reason = f"available RAM {memory:.1f} GB"
        try:
            temp, used, power, util = gpu()
            foreign = gpu_pids() - set(found["server"]) - set(found["client"])
        except Exception as error:
            temp, used, power, util, foreign = 0, 0, 0, 0, set()
            event(f"WARN nvidia-smi failed: {error}")
        cpu = cpu_temp()
        now_checks = machine_checks()
        if not reason and (now_checks["MCE"] > checks["MCE"] or now_checks["THR"] > checks["THR"]):
            reason = f"machine check {checks} -> {now_checks}"
        if now_checks["TRM"] > checks["TRM"]:
            event(f"THERMAL_EVENT {checks['TRM']} -> {now_checks['TRM']} gpu={temp:.0f}C cpu={cpu_temp():.0f}C")
        checks = now_checks
        hot = hot + 1 if temp >= args.max_gpu_temp or cpu >= args.max_cpu_temp else 0
        if not reason and hot >= 6:
            reason = f"sustained heat gpu={temp:.0f}C cpu={cpu:.0f}C"
        for pid in foreign - foreign_seen:
            event(f"FOREIGN_GPU_JOB pid={pid}")
        foreign_seen = foreign_seen | foreign
        if reason:
            event(f"KILL {reason}")
            kill_all()
            event(f"KILLED remaining={sum(len(v) for v in processes().values())} avail={available_gb():.1f}GB")
            return
        now = time.time()
        if now - last_status >= 30:
            last_status = now
            event(f"STATUS configs={len(found['client'])} avail={memory:.1f}GB gpu={temp:.0f}C/{used:.0f}MiB/{power:.0f}W/{util:.0f}% cpu={cpu:.0f}C load={os.getloadavg()[0]:.1f}")
        if any(found.values()):
            idle_since = now
        elif now - idle_since > args.exit_when_idle:
            event("WATCHDOG exit: sweep not running")
            return
        time.sleep(5)


if __name__ == "__main__":
    main()
