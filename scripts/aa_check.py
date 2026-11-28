import glob
import json
import re
import sys

EPISODE = re.compile(r"rollout_(.+)_(\d{3})_(success|failure)")


def episodes(root):
    out = {}
    for path in sorted(glob.glob(f"{root}/*/attempt_t*/rollouts/*/trajectories/*.json")):
        config, attempt = path.split("/")[-6], path.split("/")[-5]
        stem, episode, _ = EPISODE.search(path).groups()
        out.setdefault((config, attempt, stem, int(episode)), json.load(open(path))["steps"])
    return out


def main(first, second):
    a, b = episodes(first), episodes(second)
    keys = sorted(set(a) & set(b))
    diverged = 0
    for key in keys:
        x, y = a[key], b[key]
        step = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
        if step is None and len(x) == len(y):
            continue
        diverged += 1
        print(f"DIVERGED {key[0]} {key[1]} episode {key[3]}: first difference at step {step}, lengths {len(x)} {len(y)}")
    print(f"{len(keys)} matched episodes, {diverged} diverged, {len(set(a) ^ set(b))} unmatched")
    return 1 if diverged or not keys or set(a) ^ set(b) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
