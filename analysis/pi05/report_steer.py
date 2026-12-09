import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import load  # noqa: E402
from report import CF_FIELDS, compare, describe, get, per_task, table  # noqa: E402

STUCK = (1, 2, 4, 5, 9)
ARMS = ("residneg11_w1", "residgen11_w3", "residsae11_w0.5")
CONTROLS = ("baseline", "negative-step_w2")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steer-root", default="pi05_d_steer")
    parser.add_argument("--ctrl-root", default="pi05_d_ctrl")
    args = parser.parse_args()
    runs = {name: get(args.ctrl_root, name) for name in CONTROLS}
    runs.update({name: get(args.steer_root, name) for name in ARMS})
    runs = {name: records for name, records in runs.items() if records}
    print("### S: steering rollouts on `libero_cf_object`, 10 tasks x 20 trials, same host and trials\n")
    table("All 10 tasks", list(runs.items()), CF_FIELDS)
    stuck = {name: [r for r in records if r["task"] in STUCK] for name, records in runs.items()}
    free = {name: [r for r in records if r["task"] not in STUCK] for name, records in runs.items()}
    table("The five stuck tasks (02, 03, 05, 06, 10)", list(stuck.items()), CF_FIELDS)
    table("The five responsive tasks", list(free.items()), CF_FIELDS)
    print()
    for name, records in runs.items():
        per_task(name, records, "reach")
    print()
    for name in ARMS:
        if name not in runs:
            continue
        for control in CONTROLS:
            if control in runs:
                for field in ("reach", "instructed_placed"):
                    describe(f"{name} minus {control}, {field}", compare(runs[name], runs[control], field))
    if all(name in runs for name in CONTROLS):
        describe("negative-step_w2 minus baseline, reach", compare(runs["negative-step_w2"], runs["baseline"], "reach"))


if __name__ == "__main__":
    main()
