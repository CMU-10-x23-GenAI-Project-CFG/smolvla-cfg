import glob
import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "third_party/libero-cf/libero/libero"
COND = re.compile(r"\[Task\] Condition 'on (\S+) plate_1' - (touch|success) rate: (\d+)/(\d+)")
BOWLS = ["akita_black_bowl_1", "akita_black_bowl_2"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def two_proportion_p(k1, n1, k2, n2):
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return 1.0 if se == 0 else math.erfc(abs((k1 / n1 - k2 / n2) / se) / math.sqrt(2))


def cell(k, n, base=None):
    lo, hi = wilson(k, n)
    text = f"{k}/{n} ({100 * k / max(n, 1):.1f}%, CI {100 * lo:.1f}-{100 * hi:.1f})"
    if base is not None and n:
        text += f" p={two_proportion_p(k, n, *base):.2g}"
    return text


def spatial_roles():
    roles = {}
    for key in json.loads((BENCH / "conditions/libero_cf_spatial.json").read_text()):
        text = (BENCH / "bddl_files" / key).read_text()
        language = re.search(r":language (.*?)\)", text).group(1).lower()
        init = re.search(r"\(:init(.*?)\(:goal", text, re.S).group(1)
        where = {b: re.search(rf"\((?:On|In) {b} (\S+)\)", init).group(1) for b in BOWLS}
        if "bowl" not in language and "cookie box" in language:
            instructed = "cookies_1"
        elif "bowl" not in language and "ramekin" in language:
            instructed = "glazed_rim_porcelain_ramekin_1"
        else:
            relation = re.search(r"bowl (.*?) and place", language).group(1)
            keys = {"on the cookie box": "cookies_1", "next to the ramekin": "next_to_ramekin",
                    "next to the plate": "next_to_plate", "on the wooden cabinet": "top_side",
                    "in the top layer of the wooden cabinet": "top_region"}
            match = [b for b in BOWLS if keys[relation] in where[b]]
            assert len(match) == 1, (key, relation, where)
            instructed = match[0]
        trained = "akita_black_bowl_1" if instructed != "akita_black_bowl_1" else None
        roles[pathlib.Path(key).name[:2]] = (instructed, trained, language)
    return roles


def spatial(sweep, configs):
    roles = spatial_roles()
    data = {}
    for config in configs:
        total = {"instructed": {"touch": [0, 0], "success": [0, 0]}, "trained": {"touch": [0, 0], "success": [0, 0]}}
        per_task = {}
        for path in sorted(glob.glob(f"{sweep}/{config}/attempt_*/client.log")):
            for block in open(path, errors="ignore").read().split("Final results for task: ")[1:]:
                task = block[:2]
                instructed, trained, _ = roles[task]
                for obj, kind, k, n in COND.findall(block):
                    role = "instructed" if obj == instructed else "trained" if obj == trained else None
                    if role:
                        total[role][kind][0] += int(k)
                        total[role][kind][1] += int(n)
                        if kind == "success":
                            per_task.setdefault(task, {})[role] = f"{k}/{n}"
        data[config] = total, per_task
    base = data[configs[0]][0]
    print(f"{sweep}; instructed = object named by the instruction; trained = akita_black_bowl_1 (the scene's "
          "training target), not counted in the two tasks where the instruction names that bowl")
    print("| config | instructed touched | instructed placed | trained-object touched | trained-object placed |")
    print("|---|---|---|---|---|")
    for config in configs:
        total = data[config][0]
        cells = [cell(*total[r][k], None if config == configs[0] else tuple(base[r][k]))
                 for r in ("instructed", "trained") for k in ("touch", "success")]
        print(f"| {config} | " + " | ".join(cells) + " |")
    print("per task, instructed placed / trained-object placed:")
    for task in sorted(roles):
        row = "  ".join(f"{c}: {data[c][1].get(task, {}).get('instructed', '-')} / "
                        f"{data[c][1].get(task, {}).get('trained', '-')}" for c in configs)
        print(f"  {task} [{roles[task][0]}] {row}")


def standard(sweep, configs):
    data = {}
    for config in configs:
        k = n = 0
        per_task = []
        for path in sorted(glob.glob(f"{sweep}/{config}/attempt_*/client.log")):
            text = open(path, errors="ignore").read()
            done = len(re.findall(r"Success: (True|False)", text))
            wins = len(re.findall(r"Success: True", text))
            k += wins
            n += done
            per_task.append(f"{wins}/{done}")
        data[config] = k, n, per_task
    base = data[configs[0]][:2]
    print(f"{sweep}; task success")
    print("| config | success | per task |")
    print("|---|---|---|")
    for config in configs:
        k, n, per_task = data[config]
        print(f"| {config} | {cell(k, n, None if config == configs[0] else base)} | {' '.join(per_task)} |")


if __name__ == "__main__":
    mode, sweep, configs = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    {"spatial": spatial, "standard": standard}[mode](sweep, configs)
