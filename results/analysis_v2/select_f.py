import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import load  # noqa: E402
from report_pooled import gather  # noqa: E402

ROOTS = ["pi05_f_screen", "pi05_e_screen", "pi05_e_cf"]
ANCHOR = "s.neg.L11.gate_w2"
FREE = ["s.gen.L11.gate_w2", "s.gen.L11.gate_w3", "s.gen.L11.gate_w4", "s.gen.L11.gate_w6"]
LABELLED = ["s.neg.L11.gate_w1.5", "s.neg.L11.gate_w3", "s.neg.L5.gate_w2", "s.neg.L8.gate_w2"]
MARGIN = 8


def placed(runs, name):
    return load.count(runs[name], "instructed_placed")[0] if name in runs and len(runs[name]) == 100 else None


def main():
    runs = gather(ROOTS, 0, 9)
    counts = {name: placed(runs, name) for name in [ANCHOR, *FREE, *LABELLED]}
    for name, count in counts.items():
        print(f"# {name}: {count}", file=sys.stderr)
    free = [name for name in FREE if counts[name] is not None]
    chosen = [max(free, key=lambda name: (counts[name], -FREE.index(name)))]
    better = [name for name in LABELLED if counts[name] is not None and counts[name] >= counts[ANCHOR] + MARGIN]
    if better:
        chosen.append(max(better, key=lambda name: counts[name]))
    print(",".join(chosen))


if __name__ == "__main__":
    main()
