import argparse
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "policy_server" / "pi05_cf"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import conceptor  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
V2 = json.loads((ROOT / "policy_server/pi05_cf/controls_v2.json").read_text())
B3 = {(p["task_id"], p["object"]): p for p in
      json.loads((ROOT / "analysis/pi05/b3_pairs.json").read_text())["pairs"]}
OBJECTS = sorted(V2["trained_spot"])
SPOTS = {k: np.array(v) for k, v in V2["spots"].items()}
GROUP_A = np.array([V2["trained_spot"][obj] == "A" for obj in OBJECTS])
GENERIC = "pick up the object and place it in the basket"
LAYER = 11
REAL_IMAGE = slice(0, 512)
APERTURES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SUCCESS, FAILURE = 10, 1


def instruction(obj):
    return f"pick up the {obj} and place it in the basket"


def observation(data, i, prompt):
    return {"observation/image": data["image"][i], "observation/wrist_image": data["wrist"][i],
            "observation/state": data["state"][i], "prompt": prompt}


@jax.jit
def pair_sums(y, group):
    a, b = group.astype(jnp.float32), 1.0 - group.astype(jnp.float32)
    width = y.shape[-1]
    gram_a, gram_b = jnp.zeros((width, width)), jnp.zeros((width, width))
    for n in range(y.shape[0]):
        gram = y[n].T @ y[n]
        gram_a, gram_b = gram_a + a[n] * gram, gram_b + b[n] * gram
    sum_a, sum_b = jnp.einsum("n,ntd->td", a, y), jnp.einsum("n,ntd->td", b, y)
    count_a, count_b = a.sum(), b.sum()
    mixed = sum_a.T @ sum_b
    cross = count_b * gram_a + count_a * gram_b - mixed - mixed.T
    same = count_a * gram_a - sum_a.T @ sum_a + count_b * gram_b - sum_b.T @ sum_b
    return cross, same


@jax.jit
def gram(d):
    return d.T @ d


def labelled(entry):
    out = {}
    for obj, xy in entry["positions"].items():
        pair = B3.get((entry["task_id"], obj))
        if pair is None or np.linalg.norm(np.array(xy) - SPOTS[V2["trained_spot"][obj]]) < 0.03:
            continue
        if pair["guided"] >= SUCCESS:
            out[obj] = True
        elif pair["guided"] <= FAILURE:
            out[obj] = False
    return out


def collect(policy, tool, paths, out, limit):
    width = tool.width
    cross, same = np.zeros((width, width)), np.zeros((width, width))
    good, bad = np.zeros((10, width, width)), np.zeros((10, width, width))
    counts = {"states": 0, "success": np.zeros(10, dtype=int), "failure": np.zeros(10, dtype=int)}
    pairs = {}
    prompts = [GENERIC] + [instruction(obj) for obj in OBJECTS]
    for path in paths:
        data = np.load(path)
        entry = V2["tasks"][str(data["task_key"])]
        labels = labelled(entry) if entry["suite"] == "libero_cf_object" else {}
        keep = [i for i in range(len(data["episode"])) if data["episode"][i] < limit and data["phase"][i] == 0]
        for i in keep:
            prefix = tool.prefix([policy.prepare(observation(data, i, prompt)) for prompt in prompts])
            _, states = tool.states(prefix, taps=(LAYER,), stop=LAYER)
            x = states[LAYER][:, REAL_IMAGE].astype(jnp.float32)
            y = x[1:] - x[:1]
            c, s = pair_sums(y, jnp.asarray(GROUP_A))
            cross += np.asarray(c, dtype=np.float64)
            same += np.asarray(s, dtype=np.float64)
            counts["states"] += 1
            for obj, success in labels.items():
                d = y[OBJECTS.index(obj)] - y[OBJECTS.index(entry["scene_target"])]
                (good if success else bad)[entry["task_id"]] += np.asarray(gram(d), dtype=np.float64)
                counts["success" if success else "failure"][entry["task_id"]] += 1
        if labels:
            pairs[str(entry["task_id"])] = labels
        print(f"{path.name}: {len(keep)} states, labelled pairs {labels}", flush=True)
    np.savez(out / "moments.npz", cross=cross.astype(np.float32), same=same.astype(np.float32),
             good=good.astype(np.float32), bad=bad.astype(np.float32), states=counts["states"],
             success=counts["success"], failure=counts["failure"])
    (out / "pairs.json").write_text(json.dumps(pairs, indent=1) + "\n")


def fit(out):
    moments = np.load(out / "moments.npz")
    cross, same = moments["cross"].astype(np.float64), moments["same"].astype(np.float64)
    good, bad = moments["good"].astype(np.float64), moments["bad"].astype(np.float64)
    report = {"spot": [], "outcome": [], "held_out": []}
    best = None
    for aperture in APERTURES:
        c_cross, c_same = conceptor.conceptor(cross, aperture), conceptor.conceptor(same, aperture)
        keep = conceptor.negate(c_cross)
        row = {"aperture": aperture, "quota": conceptor.quota(c_cross), "overlap_with_same": conceptor.overlap(c_cross, c_same),
               "kept_same": conceptor.kept(keep, same), "kept_cross": conceptor.kept(keep, cross)}
        row["score"] = row["kept_same"] - row["kept_cross"]
        report["spot"].append(row)
        if best is None or row["score"] > best[0]:
            best = (row["score"], aperture, keep)
    report["spot_aperture"] = best[1]
    k1 = best[2]
    total_good, total_bad = good.sum(0), bad.sum(0)
    chosen = None
    for aperture in APERTURES:
        c_good, c_bad = conceptor.conceptor(total_good, aperture), conceptor.conceptor(total_bad, aperture)
        steer = conceptor.both(c_good, conceptor.negate(c_bad))
        row = {"aperture": aperture, "quota_success": conceptor.quota(c_good), "quota_failure": conceptor.quota(c_bad),
               "overlap": conceptor.overlap(c_good, c_bad), "quota_steer": conceptor.quota(steer),
               "kept_success": conceptor.kept(steer, total_good), "kept_failure": conceptor.kept(steer, total_bad)}
        row["score"] = row["kept_success"] - row["kept_failure"]
        report["outcome"].append(row)
        if chosen is None or row["score"] > chosen[0]:
            chosen = (row["score"], aperture, steer)
        print(json.dumps(row), flush=True)
    report["outcome_aperture"] = chosen[1]
    k2 = [None] * 10 + [chosen[2]]
    for scene in range(10):
        c_good = conceptor.conceptor(total_good - good[scene], chosen[1])
        c_bad = conceptor.conceptor(total_bad - bad[scene], chosen[1])
        k2[scene] = conceptor.both(c_good, conceptor.negate(c_bad))
        row = {"scene": scene + 1, "success_states": int(moments["success"][scene]), "failure_states": int(moments["failure"][scene])}
        if moments["success"][scene]:
            row["kept_success"] = conceptor.kept(k2[scene], good[scene])
        if moments["failure"][scene]:
            row["kept_failure"] = conceptor.kept(k2[scene], bad[scene])
        report["held_out"].append(row)
        print(json.dumps(row), flush=True)
    np.savez(out / "conceptors.npz", k1=k1.astype(np.float32), k2=np.stack(k2).astype(np.float32), layer=LAYER)
    (out / "conceptors.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"spot_aperture": best[1], "outcome_aperture": chosen[1]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["collect", "fit"])
    parser.add_argument("--out", default=str(HERE / "steer2"))
    parser.add_argument("--obs", default=str(HERE / "obs_place"))
    parser.add_argument("--standard", default=str(HERE / "obs"))
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.action == "fit":
        fit(out)
        return
    import resid
    import serve_multi

    policy = serve_multi.Pi05Multi()
    tool = resid.Resid(policy)
    paths = sorted(pathlib.Path(args.standard).glob("libero_object_t*.npz")) + sorted(pathlib.Path(args.obs).glob("*@plain.npz"))
    collect(policy, tool, paths, out, args.limit)


if __name__ == "__main__":
    main()
