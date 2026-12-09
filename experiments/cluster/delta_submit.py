import argparse
import pathlib
import subprocess

REPO = pathlib.Path(__file__).resolve().parents[2]


def finished(root, config, task):
    log = REPO / "results" / root / config / f"attempt_t{task:02d}" / "client.log"
    return log.exists() and "Final results for task" in log.read_text(errors="ignore")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("configs")
    parser.add_argument("--suite", default="libero_cf_object")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--per-job", type=int, default=4)
    parser.add_argument("--time", default="03:00:00")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    cells = [f"{args.root}|{args.suite}|{args.trials}|{config}|{task}"
             for task in range(args.tasks) for config in args.configs.split(",")
             if not finished(args.root, config, task)]
    logs = REPO / "results" / args.root / "slurm"
    logs.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(cells), args.per_job):
        chunk = cells[i:i + args.per_job]
        cmd = ["sbatch", "--parsable", f"--time={args.time}", f"--job-name={args.root[-12:]}",
               "-o", str(logs / "%j.out"), str(REPO / "experiments" / "cluster" / "delta_cells.slurm"), *chunk]
        if args.dry:
            print(" ".join(cmd))
        else:
            job = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
            with open(logs / "jobs.txt", "a") as f:
                f.write(f"{job} {' '.join(chunk)}\n")
            print(job, len(chunk))
    print(f"{len(cells)} cells")


if __name__ == "__main__":
    main()
