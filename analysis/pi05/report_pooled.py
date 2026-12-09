import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import load  # noqa: E402
from report import CF_FIELDS, STD_FIELDS, cell, compare, describe, get, per_task, table  # noqa: E402

STUCK = (1, 2, 4, 5, 9)


def key(record):
    return record["task_key"], str(record["instructed"]), record["episode"]


def gather(roots, first, last):
    runs = {}
    for root in roots:
        if not (load.ROOT / "results" / root).exists():
            continue
        for name in load.configs(load.ROOT / "results" / root):
            seen = runs.setdefault(name, {})
            for record in get(root, name):
                if first <= record["episode"] <= last:
                    seen.setdefault(key(record), record)
    return {name: sorted(seen.values(), key=lambda r: (r["task"], str(r["instructed"]), r["episode"]))
            for name, seen in runs.items() if seen}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots")
    parser.add_argument("--trials", default="0-49")
    parser.add_argument("--configs", default="")
    parser.add_argument("--reference", default="baseline")
    parser.add_argument("--also", default="")
    parser.add_argument("--standard", action="store_true")
    parser.add_argument("--stuck", action="store_true")
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    first, last = (int(v) for v in args.trials.split("-"))
    runs = gather(args.roots.split(","), first, last)
    if args.configs:
        runs = {name: runs[name] for name in args.configs.split(",") if name in runs}
    fields = STD_FIELDS if args.standard else CF_FIELDS
    main_field = "success" if args.standard else "instructed_placed"
    order = sorted(runs, key=lambda name: -load.count(runs[name], main_field)[0] / max(len(runs[name]), 1))
    sizes = sorted({len(records) for records in runs.values()})
    print(f"### {args.title or args.roots}: trials {first}-{last} ({len(runs)} configs, episodes per config: {sizes})\n")
    table("All tasks", [(name, runs[name]) for name in order], fields)
    if args.stuck:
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
        per_task(name, runs[name], main_field)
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
