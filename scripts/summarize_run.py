import collections
import json
import pathlib
import sys

run_dir = pathlib.Path(sys.argv[1])
episodes = [json.loads(p.read_text()) for p in sorted(run_dir.glob("task_*/rollouts/*/trajectories/*.json"))]

touches, successes = collections.Counter(), collections.Counter()
for ep in episodes:
    for c in ep.get("per_condition", []):
        touches[c["condition"]] += c["touched"]
        successes[c["condition"]] += c["success"]

print(f"episodes: {len(episodes)}   upstream success (any condition): {sum(ep['result'] == 'success' for ep in episodes)}")
for cond in touches:
    print(f"  {cond:55s} touch {touches[cond]:4d}   success {successes[cond]:4d}")
