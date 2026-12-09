import glob
import math
import re
import sys

PATTERN = re.compile(r"\[Task\] Condition 'in (\S+) basket_1_contain_region' - (touch|success) rate: (\d+)/(\d+)")


def counts(sweep, config):
    total = {"instructed": {"touch": [0, 0], "success": [0, 0]}, "distractor": {"touch": [0, 0], "success": [0, 0]}}
    tasks = 0
    for path in sorted(glob.glob(f"{sweep}/{config}/attempt_*/client.log")):
        for block in open(path, errors="ignore").read().split("Final results for task: ")[1:]:
            tasks += 1
            order = []
            for obj, kind, k, n in PATTERN.findall(block):
                if obj not in order:
                    order.append(obj)
                role = "instructed" if order.index(obj) == 0 else "distractor"
                total[role][kind][0] += int(k)
                total[role][kind][1] += int(n)
    return tasks, total


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def two_proportion_p(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return float("nan")
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (k1 / n1 - k2 / n2) / se
    return math.erfc(abs(z) / math.sqrt(2))


def main():
    sweep, configs = sys.argv[1], sys.argv[2].split(",")
    baseline = configs[0]
    data = {c: counts(sweep, c) for c in configs}
    print(f"{sweep}; p-values: two-sided two-proportion z-test against {baseline}")
    print(f"| config | tasks | {' | '.join(f'{r} {m}' for r in ('instructed', 'distractor') for m in ('touched', 'placed'))} |")
    print("|---|---|" + "---|" * 4)
    for c in configs:
        tasks, total = data[c]
        cells = []
        for role in ("instructed", "distractor"):
            for kind in ("touch", "success"):
                k, n = total[role][kind]
                lo, hi = wilson(k, n)
                cell = f"{k}/{n} ({100 * k / max(n, 1):.1f}%, CI {100 * lo:.1f}-{100 * hi:.1f})"
                if c != baseline:
                    bk, bn = data[baseline][1][role][kind]
                    cell += f" p={two_proportion_p(k, n, bk, bn):.2g}"
                cells.append(cell)
        print(f"| {c} | {tasks} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
