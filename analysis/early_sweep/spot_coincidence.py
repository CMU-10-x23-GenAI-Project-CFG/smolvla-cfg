import ast
import collections
import json
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
POS = json.loads((ROOT / "results/sweep_cf_object/analysis/object_positions.json").read_text())
CTL = json.loads((ROOT / "policy_server/pi05_cf/controls.json").read_text())
ABSENT = json.loads((ROOT / "policy_server/pi05_cf/controls_absent.json").read_text())
SPOTS = {"A": np.array([0.05, -0.10]), "B": np.array([-0.12, -0.24])}


def body(name):
    return name.replace(" ", "_") + "_1"


def label(p):
    return min(SPOTS, key=lambda s: np.linalg.norm(np.asarray(p) - SPOTS[s]))


def trained_spots():
    return {CTL[k]["distractor"]: label(POS[str(t)][body(CTL[k]["distractor"])]) for t, k in enumerate(CTL, 1)}


def parse(path):
    out = collections.defaultdict(dict)
    config = None
    for line in pathlib.Path(path).read_text().splitlines():
        m = re.match(r"=== (\S+)", line)
        if m:
            config = m.group(1)
            continue
        m = re.match(r"\s+task (\d+) \(.*?\) n=\d+: (\{.*\})", line)
        if m:
            out[config][int(m.group(1))] = ast.literal_eval(m.group(2))
    return out


def main(paths):
    spot = trained_spots()
    rows = []
    for t, k in enumerate(CTL, 1):
        c = CTL[k]
        a = ABSENT[k]["absent_object"]
        rows.append((t, c["instructed"], c["distractor"], spot[c["distractor"]], c["wrong_object"], spot[c["wrong_object"]], a, spot[a]))
        print(f"t{t:02d} instructed {c['instructed']:18s} distractor {c['distractor']:18s}@{spot[c['distractor']]}  "
              f"wrong {c['wrong_object']:16s}@{spot[c['wrong_object']]}  absent {a:14s}@{spot[a]}")
    coincide = {t for t, _, _, ds, _, _, _, s in rows if s == ds}
    other = set(range(1, 11)) - coincide
    print(f"absent spot = distractor spot: tasks {sorted(coincide)}; otherwise {sorted(other)}")
    for path in paths:
        for config, tasks in parse(path).items():
            if len(tasks) < 10:
                continue
            hits = {t: d.get("INSTRUCTED", 0) + d.get("near INSTRUCTED", 0) for t, d in tasks.items()}
            print(f"{path.split('/')[-2][:28]:28s} {config:18s} coincide {sum(hits[t] for t in coincide):4d}/{50 * len(coincide)}  "
                  f"other {sum(hits[t] for t in other):4d}/{50 * len(other)}  per task {[hits[t] for t in range(1, 11)]}")


if __name__ == "__main__":
    main(sys.argv[1:] or [str(ROOT / "results/pi05_cf_object_n50_delta/grasp_targets.txt"),
                          str(ROOT / "results/pi05_cf_object_n50_confirm/grasp_targets.txt")])
