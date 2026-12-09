import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import load  # noqa: E402
from report import CF_FIELDS, STD_FIELDS, cell, compare, describe, get, per_task, table  # noqa: E402

STUCK = (1, 2, 4, 5, 9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--reference", default="s.neg.L11_w1")
    parser.add_argument("--also", default="negative-step_w2,baseline")
    parser.add_argument("--standard", action="store_true")
    args = parser.parse_args()
    runs = {name: get(args.root, name) for name in load.configs(load.ROOT / "results" / args.root)}
    runs = {name: records for name, records in runs.items() if records}
    fields = STD_FIELDS if args.standard else CF_FIELDS
    main_field = "success" if args.standard else "instructed_placed"
    order = sorted(runs, key=lambda name: -load.count(runs[name], main_field)[0] / max(len(runs[name]), 1))
    trials = sorted({len(records) for records in runs.values()})
    print(f"### Steering arms on `{args.root}` ({len(runs)} configs, episodes per config: {trials})\n")
    table("All tasks", [(name, runs[name]) for name in order], fields)
    if not args.standard:
        print("\n**Stuck tasks (02, 03, 05, 06, 10) and responsive tasks: first grasp on instructed, instructed placed**\n")
        print("| Config | Stuck: first grasp | Stuck: placed | Responsive: first grasp | Responsive: placed |")
        print("|---|---|---|---|---|")
        for name in order:
            stuck = [r for r in runs[name] if r["task"] in STUCK]
            free = [r for r in runs[name] if r["task"] not in STUCK]
            print(f"| {name} | {cell(stuck, 'reach')} | {cell(stuck, 'instructed_placed')} | {cell(free, 'reach')} | "
                  f"{cell(free, 'instructed_placed')} |")
        print()
        for name in order:
            per_task(name, runs[name], "reach")
    print()
    references = [name for name in [args.reference, *args.also.split(",")] if name in runs]
    for name in order:
        for reference in references:
            if name == reference:
                continue
            for field in ((main_field,) if args.standard else ("instructed_placed", "reach")):
                describe(f"{name} minus {reference}, {field}", compare(runs[name], runs[reference], field))


if __name__ == "__main__":
    main()
