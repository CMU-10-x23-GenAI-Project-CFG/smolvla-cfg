import argparse
import json
import os
import pathlib
import shlex
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
VAST = str(pathlib.Path.home() / ".local/bin/vastai")
KEY = os.environ.get("VAST_SSH_KEY", str(pathlib.Path.home() / ".ssh/id_akshit"))
REMOTE = "/root/GenAI"
STATE = REPO / "results" / "vast_instances.json"
COSTS = REPO / "results" / "vast_costs.log"
BUDGET = 200.0
IMAGE = "nvidia/cuda:12.2.2-base-ubuntu22.04"
PROFILES = {
    "gpu": {
        "query": "num_gpus=8 gpu_name=RTX_4090 cpu_cores>=64 cpu_ram>=250 cuda_vers>=12.2 reliability>0.98 "
                 "disk_space>=250 inet_down>=300 rentable=true geolocation notin [CN]",
        "disk": 250, "label": "genai-gpu", "fetch": "tokenizer,pi05_libero,va,pi05_base",
    },
    "gpu4": {
        "query": "num_gpus=4 gpu_name=RTX_4090 gpu_ram>=40 cpu_cores>=48 cpu_ram>=250 cuda_vers>=12.2 reliability>0.98 "
                 "disk_space>=250 inet_down>=300 rentable=true geolocation notin [CN]",
        "disk": 250, "label": "genai-gpu4", "fetch": "tokenizer,pi05_libero",
    },
    "gpu8": {
        "query": "num_gpus=8 gpu_name=RTX_3090 cpu_cores>=60 cpu_ram>=200 cuda_vers>=12.2 reliability>0.98 "
                 "disk_space>=250 inet_down>=700 rentable=true verified=true geolocation in [US,CA]",
        "disk": 250, "label": "genai-gpu8", "fetch": "tokenizer,pi05_libero",
    },
    "cpu": {
        "query": "num_gpus=1 cpu_cores_effective>=8 cpu_ram>=30 cuda_vers>=12.2 reliability>0.98 disk_space>=80 "
                 "inet_down>=300 dph<0.15 rentable=true verified=true geolocation notin [CN]",
        "disk": 80, "label": "genai-cpu", "fetch": "tokenizer",
    },
}
EXCLUDES = ["/envs", "/.git", "/rollouts", "/reports", "/research_notes", "/third_party/lerobot",
            "/third_party/libero-cf/openvla-oft-cf", "/third_party/libero-cf/libero/datasets", ".venv",
            "__pycache__", "*.pyc", ".pytest_cache", "*.egg-info", "*.pdf", "/.vscode", "/.libero",
            "/PLAN.md", "/DESIGN.md", "/handover*.md", "/results_so_far.md"]
CODE_IN_RESULTS = ["analysis_v2", "pi05_probe"]
GENERATED = ["*.npz", "/results/pi05_probe/obs", "/results/pi05_probe/chunks", "/results/pi05_probe/routes",
             "/results/pi05_probe/logs", "/results/pi05_probe/*.md", "/results/pi05_probe/*.json",
             "/results/pi05_probe/transplant", "/results/pi05_probe/obs_place", "/results/pi05_probe/bind",
             "/results/pi05_probe/resid", "/results/pi05_probe/steer2", "/results/analysis_v2/figures"]
FETCH = {
    "tokenizer": "download.maybe_download('gs://big_vision/paligemma_tokenizer.model', gs={'token': 'anon'})",
    "pi05_libero": "download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero')",
    "pi05_base": "download.maybe_download('gs://openpi-assets/checkpoints/pi05_base')",
}
EXECSTACK = r"""
import pathlib, struct
for path in pathlib.Path('/root/GenAI/envs/sim/.venv/lib').rglob('*.so*'):
    if path.is_symlink() or not path.is_file():
        continue
    with open(path, 'r+b') as f:
        head = f.read(64)
        if head[:4] != b'\x7fELF' or head[4] != 2:
            continue
        phoff, = struct.unpack_from('<Q', head, 32)
        phentsize, phnum = struct.unpack_from('<HH', head, 54)
        for i in range(phnum):
            f.seek(phoff + i * phentsize)
            p_type, p_flags = struct.unpack('<II', f.read(8))
            if p_type == 0x6474E551 and p_flags & 1:
                f.seek(phoff + i * phentsize + 4)
                f.write(struct.pack('<I', p_flags & ~1))
                print('cleared execstack', path)
"""


def vast(*args, raw=True):
    out = subprocess.run([VAST, *args, *(["--raw"] if raw else [])], capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(f"vastai {' '.join(args)} failed: {out.stdout} {out.stderr}")
    return json.loads(out.stdout) if raw else out.stdout


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1) + "\n")


def spent():
    total = 0.0
    if COSTS.exists():
        for line in COSTS.read_text().splitlines():
            total += float(line.split("cost=")[1].split()[0])
    return total


def running_cost(entry):
    return (time.time() - entry["started"]) / 3600 * entry["dph"]


def instance(profile):
    state = load()
    if profile not in state:
        raise SystemExit(f"no {profile} instance; run: vast_batch.py up --profile {profile}")
    return state[profile]


def ssh_base(entry):
    return ["ssh", "-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=30",
            "-p", str(entry["port"])]


def ssh(entry, command, check=True, capture=False):
    full = [*ssh_base(entry), f"root@{entry['host']}", f"bash -lc {shlex.quote(command)}"]
    out = subprocess.run(full, capture_output=capture, text=True)
    if check and out.returncode:
        raise SystemExit(f"remote command failed ({out.returncode}): {command[:200]}")
    return out


def rsync(entry, source, target, extra=()):
    shell = " ".join(shlex.quote(part) for part in ssh_base(entry))
    subprocess.run(["rsync", "-az", "-e", shell, *extra, source, target], check=True)


def up(args):
    state = load()
    if args.profile in state:
        raise SystemExit(f"a {args.profile} instance is already recorded: {state[args.profile]['id']}")
    live = [i for i in vast("show", "instances") if i.get("label") == PROFILES[args.profile]["label"]]
    if live:
        raise SystemExit(f"vast.ai already has an instance labelled {PROFILES[args.profile]['label']}: {live[0]['id']}")
    total = spent() + sum(running_cost(e) for e in state.values())
    if total >= BUDGET:
        raise SystemExit(f"spend ${total:.2f} has reached the ${BUDGET:.0f} limit")
    profile = PROFILES[args.profile]
    offers = vast("search", "offers", profile["query"], "-o", "dph_total")
    if not offers:
        raise SystemExit("no matching offers")
    offer = offers[args.offer_index]
    print(f"offer {offer['id']}: ${offer['dph_total']:.3f}/h {offer['num_gpus']}x {offer['gpu_name']} "
          f"{offer['cpu_cores_effective']:.0f} vCPU {offer['cpu_ram'] / 1024:.0f} GB RAM {offer.get('geolocation')}")
    if args.dry:
        return
    created = vast("create", "instance", str(offer["id"]), "--image", IMAGE, "--disk", str(profile["disk"]),
                   "--ssh", "--direct", "--label", profile["label"], "--env", "-e NVIDIA_DRIVER_CAPABILITIES=all")
    entry = {"id": created["new_contract"], "dph": offer["dph_total"], "started": time.time(),
             "label": profile["label"], "gpus": offer["num_gpus"], "gpu": offer["gpu_name"]}
    state[args.profile] = entry
    save(state)
    for _ in range(90):
        info = vast("show", "instance", str(entry["id"]))
        if info.get("actual_status") == "running" and info.get("ssh_host"):
            ports = info.get("ports") or {}
            direct = ports.get("22/tcp")
            if direct and info.get("public_ipaddr"):
                entry.update(host=info["public_ipaddr"].strip(), port=int(direct[0]["HostPort"]))
            else:
                entry.update(host=info["ssh_host"], port=int(info["ssh_port"]))
            save(state)
            if ssh(entry, "true", check=False).returncode == 0:
                print(f"instance {entry['id']} is up at {entry['host']}:{entry['port']}")
                return
        time.sleep(10)
    raise SystemExit(f"instance {entry['id']} did not come up; inspect it or run down")


def sync(args):
    entry = instance(args.profile)
    rules = [f"--exclude={pattern}" for pattern in [*EXCLUDES, *GENERATED]]
    rules += ["--include=/results/", *[f"--include=/results/{name}/***" for name in CODE_IN_RESULTS],
              "--exclude=/results/*"]
    rsync(entry, f"{REPO}/", f"root@{entry['host']}:{REMOTE}/", ["--delete", *rules])


def setup(args):
    entry = instance(args.profile)
    ssh(entry, "export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq git git-lfs curl "
               "build-essential libegl1 libgl1 libglib2.0-0 libosmesa6 ffmpeg procps rsync python3-pip > /dev/null "
               "&& pip install -q uv==0.13.6 && mkdir -p /root/GenAI/results /root/jax_cache")
    sync(args)
    ssh(entry, f"cd {REMOTE} && export UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1 && bash setup/setup_sim.sh "
               f"&& VIRTUAL_ENV={REMOTE}/envs/sim/.venv uv pip install -q 'pytest<8.4' "
               f"&& python3 -c {shlex.quote(EXECSTACK)}")
    openpi = f"{REMOTE}/third_party/libero-cf/openpi-cf"
    ssh(entry, f"cd {openpi} && export UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1 "
               "&& touch -a README.md packages/openpi-client/README.md && uv sync --frozen")
    ssh(entry, "f=/usr/share/glvnd/egl_vendor.d/10_nvidia.json; [ -f $f ] || (mkdir -p $(dirname $f) && echo "
               "'{\"file_format_version\": \"1.0.0\", \"ICD\": {\"library_path\": \"libEGL_nvidia.so.0\"}}' > $f)")
    fetch(args)


def fetch(args):
    entry = instance(args.profile)
    openpi = f"{REMOTE}/third_party/libero-cf/openpi-cf"
    wanted = (args.fetch or PROFILES[args.profile]["fetch"]).split(",")
    calls = "; ".join(FETCH[name] for name in wanted if name in FETCH)
    if calls:
        ssh(entry, f"cd {openpi} && .venv/bin/python -c {shlex.quote('from openpi.shared import download; ' + calls)}")
    if "va" in wanted:
        ssh(entry, f"cd {openpi} && HF_HUB_DISABLE_XET=1 .venv/bin/python -c \"from huggingface_hub import snapshot_download; "
                   "snapshot_download('VLA-CF/pi05-libero-VA', local_dir='/root/.cache/openpi/VLA-CF/pi05-libero-VA')\"")


def remote_env():
    return (f"cd {REMOTE} && export JAX_COMPILATION_CACHE_DIR=/root/jax_cache "
            "XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 && ")


def execute(args):
    entry = instance(args.profile)
    if not args.no_sync:
        sync(args)
    out = ssh(entry, remote_env() + " ".join(args.command), check=False)
    raise SystemExit(out.returncode)


def run(args):
    entry = instance(args.profile)
    sync(args)
    log = f"results/{args.name}.out"
    command = remote_env() + f"(nohup bash -c {shlex.quote(' '.join(args.command))} > {log} 2>&1 &) ; echo started {log}"
    ssh(entry, command)


def status(args):
    state = load()
    print(f"closed instances: ${spent():.2f}; limit ${BUDGET:.0f}")
    for profile, entry in state.items():
        hours = (time.time() - entry["started"]) / 3600
        print(f"{profile}: instance {entry['id']} {entry['gpus']}x {entry['gpu']} ${entry['dph']:.3f}/h "
              f"up {hours:.2f} h, ${running_cost(entry):.2f} so far")
        if "host" not in entry:
            continue
        ssh(entry, f"cd {REMOTE}/results 2>/dev/null && for f in */cells.log; do [ -f \"$f\" ] || continue; "
                   "echo \"$f: ok=$(grep -c ' ok ' $f) failed=$(grep -cE 'exited|exception' $f) "
                   "$(grep -c FINISHED $f) finished\"; done; "
                   "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\\n' ';'; "
                   "echo; uptime; df -h /root | tail -1; pgrep -fc 'serve_|main_cf|cf_client' || true", check=False)


def pull(args):
    entry = instance(args.profile)
    for root in args.roots:
        source = f"root@{entry['host']}:{REMOTE}/results/{root}"
        (REPO / "results").mkdir(exist_ok=True)
        rsync(entry, source, f"{REPO}/results/", ["--exclude=*.mp4"])
        listing = ssh(entry, f"cd {REMOTE}/results && for d in {root}/*/attempt_*; do "
                             "find $d -name '*.mp4' | sort | head -2; done", capture=True, check=False).stdout
        if listing.strip():
            files = REPO / "results" / f".{root.replace('/', '_')}_videos.txt"
            files.write_text(listing)
            rsync(entry, f"root@{entry['host']}:{REMOTE}/results/", f"{REPO}/results/", [f"--files-from={files}"])
            files.unlink()
    if not args.keep:
        down(args)


def put(args):
    entry = instance(args.profile)
    for root in args.roots:
        rsync(entry, f"{REPO}/results/{root}", f"root@{entry['host']}:{REMOTE}/results/",
              ["--exclude=*.mp4", "--exclude=*.ply", "--exclude=server.log", "--copy-links"])


def get(args):
    entry = instance(args.profile)
    pathlib.Path(args.target).parent.mkdir(parents=True, exist_ok=True)
    rsync(entry, f"root@{entry['host']}:{REMOTE}/{args.source}", args.target)


def down(args):
    state = load()
    entry = state.pop(args.profile, None)
    if entry is None:
        raise SystemExit(f"no {args.profile} instance recorded")
    vast("destroy", "instance", str(entry["id"]), "-y", raw=False)
    for _ in range(12):
        if all(i["id"] != entry["id"] for i in vast("show", "instances")):
            break
        time.sleep(5)
    else:
        raise SystemExit(f"instance {entry['id']} is still listed after destroy; check the vast.ai console")
    hours = (time.time() - entry["started"]) / 3600
    COSTS.parent.mkdir(parents=True, exist_ok=True)
    with open(COSTS, "a") as f:
        f.write(f"{time.strftime('%F %T')} {entry['label']} id={entry['id']} {entry['gpus']}x{entry['gpu'].replace(' ', '_')} "
                f"hours={hours:.2f} dph={entry['dph']:.3f} cost={hours * entry['dph']:.2f}\n")
    save(state)
    print(f"destroyed {entry['id']}: {hours:.2f} h, ${hours * entry['dph']:.2f}; total ${spent():.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(PROFILES), default="gpu")
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("up")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--offer-index", type=int, default=0)
    p = sub.add_parser("setup")
    p.add_argument("--fetch")
    p = sub.add_parser("fetch")
    p.add_argument("--fetch")
    sub.add_parser("sync")
    p = sub.add_parser("exec")
    p.add_argument("--no-sync", action="store_true")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p = sub.add_parser("run")
    p.add_argument("name")
    p.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("status")
    p = sub.add_parser("pull")
    p.add_argument("roots", nargs="+")
    p.add_argument("--keep", action="store_true")
    p = sub.add_parser("put")
    p.add_argument("roots", nargs="+")
    p = sub.add_parser("get")
    p.add_argument("source")
    p.add_argument("target")
    sub.add_parser("down")
    args = parser.parse_args()
    if getattr(args, "command", None) and args.command[0] == "--":
        args.command = args.command[1:]
    {"up": up, "setup": setup, "fetch": fetch, "sync": sync, "exec": execute, "run": run, "status": status,
     "pull": pull, "put": put, "get": get, "down": down}[args.action](args)


if __name__ == "__main__":
    sys.exit(main())
