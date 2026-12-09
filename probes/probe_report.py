import argparse
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1] / "results/pi05_probe"
ROOT = HERE.parents[1]
V2 = json.loads((ROOT / "policy_server/pi05_cf/controls_v2.json").read_text())
STUCK = {"02", "03", "05", "06", "10"}


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def plan(chunks, steps):
    return chunks[..., :steps, :3].sum(axis=-2)


def cosine(chunks, target, steps):
    return (unit(plan(chunks, steps)) * unit(target)[:, None, :]).sum(-1)


def load(folder):
    tasks = []
    for path in sorted(pathlib.Path(folder).glob("*.npz")):
        data = np.load(path)
        entry = V2["tasks"][str(data["task_key"])]
        tasks.append((path.stem, entry, data))
    return tasks


def body(obj):
    return obj.replace(" ", "_") + "_1"


def gains(tasks, steps, phase):
    table = {}
    for stem, entry, data in tasks:
        if entry["suite"] != "libero_cf_object":
            continue
        names = [str(n) for n in data["names"]]
        rows = data["phase"] == phase
        if not rows.any():
            continue
        target = data["positions"][rows][:, names.index(body(entry["instructed"]))] - data["eef"][rows]
        base = cosine(data["raw/baseline"][rows], target, steps)
        for key in data.files:
            if key.startswith("raw/") and key.endswith("-step"):
                gain = cosine(data[key][rows], target, steps) - base
                table.setdefault(key[4:], {})[stem[-2:]] = float(gain.mean())
        table.setdefault("baseline cosine", {})[stem[-2:]] = float(base.mean())
    return table


def print_gains(tasks, steps, phase):
    table = gains(tasks, steps, phase)
    if not table:
        return
    cells = sorted({t for row in table.values() for t in row})
    print(f"\n**Cosine gain toward the instructed object, {steps}-step plan, phase +{phase}** "
          "(task index 00–09 is CF task 01–10; mean over states and seeds)\n")
    print("| Method | all | stuck tasks | " + " | ".join(cells) + " |")
    print("|---|---|---|" + "---|" * len(cells))
    for name, row in sorted(table.items()):
        stuck = [row[t] for t in cells if f"{int(t) + 1:02d}" in STUCK and t in row]
        print(f"| {name} | {np.mean(list(row.values())):+.3f} | {np.mean(stuck):+.3f} | " +
              " | ".join(f"{row.get(t, float('nan')):+.2f}" for t in cells) + " |")
    return table


def gate_g7(table):
    for name in ("did-step", "objev-step"):
        if name not in table:
            continue
        row = table[name]
        overall = float(np.mean(list(row.values())))
        stuck = [v for t, v in row.items() if f"{int(t) + 1:02d}" in STUCK]
        passed = overall >= 0.2 or sum(v >= 0.3 for v in stuck) >= 3
        print(f"- G7 {name}: overall {overall:+.3f}, stuck tasks at or above 0.3: {sum(v >= 0.3 for v in stuck)}/5 "
              f"-> {'PASS' if passed else 'FAIL'}")


def habit(data, reference, steps):
    candidates = sorted(k[len("norm/only:"):] for k in data.files if k.startswith("norm/only:"))
    ref = data[f"norm/{reference}"][..., :steps, :]
    gaps = np.stack([np.linalg.norm((data[f"norm/only:{c}"][..., :steps, :] - ref).reshape(*ref.shape[:2], -1), axis=-1)
                     for c in candidates], axis=-1)
    return candidates, gaps.argmin(-1)


def gate_g3(tasks, phase=0):
    print("\n**G3: self-selected negative** (habit = training instruction whose chunk is nearest to the reference chunk)\n")
    print("| Reference | Steps | CF: habit spot = distractor spot | CF: habit = scene instruction | Standard: no-op |")
    print("|---|---|---|---|---|")
    best = None
    for reference in ("mask_only", "generic_only"):
        for steps in (5, 10):
            spot, exact, noop = [], [], []
            for stem, entry, data in tasks:
                rows = data["phase"] == phase
                candidates, pick = habit(data, reference, steps)
                pick = pick[rows]
                if entry["suite"] == "libero_cf_object":
                    spots = np.array([V2["trained_spot"][c[len("pick up the "):-len(" and place it in the basket")]]
                                      for c in candidates])
                    spot.append((spots[pick] == entry["target_spot"]).mean())
                    exact.append((np.array(candidates)[pick] == entry["scene_prompt"]).mean())
                elif entry["suite"] == "libero_object":
                    noop.append((np.array(candidates)[pick] == entry["prompt"]).mean())
            row = (np.mean(spot) if spot else float("nan"), np.mean(exact) if exact else float("nan"),
                   np.mean(noop) if noop else float("nan"))
            print(f"| {reference} | {steps} | {100 * row[0]:.1f}% | {100 * row[1]:.1f}% | {100 * row[2]:.1f}% |")
            if best is None or min(row[0], row[2]) > min(best[2][0], best[2][2]):
                best = (reference, steps, row)
    passed = best[2][0] >= 0.8 and best[2][2] >= 0.8
    print(f"- G3 best rule: reference {best[0]}, {best[1]} steps -> {'PASS' if passed else 'FAIL'}")


def binding(tasks, k=8, phase=0):
    print(f"\n**Binding map precision@{k}** (ΔK at base-camera patches, instructed prompt vs generic)\n")
    print("| Task | on instructed | chance | on distractor | chance | on object at the instructed spot | chance |")
    print("|---|---|---|---|---|---|---|")
    ratios = []
    for stem, entry, data in tasks:
        if entry["suite"] != "libero_cf_object":
            continue
        names = [str(n) for n in data["names"]]
        rows = data["phase"] == phase
        top = np.argsort(-data["binding"][rows], axis=-1)[:, :k]
        spot = V2["trained_spot"][entry["instructed"]]
        at_spot = [o for o, s in entry["objects"].items() if s == spot]
        cells = []
        for obj in (entry["instructed"], entry["distractor"], at_spot[0] if at_spot else None):
            if obj is None:
                cells += ["-", "-"]
                continue
            cover = data["patches"][rows][:, names.index(body(obj))].reshape(rows.sum(), -1)
            peak = cover.max(axis=1, keepdims=True)
            mask = (cover >= np.minimum(0.25, 0.5 * peak)) & (peak > 0)
            hit = np.take_along_axis(mask, top, axis=1).mean()
            cells += [f"{100 * hit:.1f}%", f"{100 * mask.mean():.1f}%"]
            if obj == entry["instructed"]:
                ratios.append(hit / max(mask.mean(), 1e-9))
        print(f"| {stem[-2:]} | " + " | ".join(cells) + " |")
    if ratios:
        print(f"- precision@{k} on the instructed object is {np.mean(ratios):.1f}x chance on average "
              f"(G-R3 needs 2x and a direction gain of 0.2)")


def routes(folder):
    files = sorted(pathlib.Path(folder).glob("*.npz"))
    if not files:
        return
    rows = {}
    for path in files:
        data = np.load(path)
        start = data["phase"] == 0
        for label, column in zip(data["labels"], data["transfer"][start].T):
            rows.setdefault(str(label), []).append(float(column.mean()))
    print("\n**R1 route localisation** (fraction of the full prompt-swap effect transferred by splicing Y into X; "
          "start states; mean over tasks)\n")
    print("| Tokens | Layers | K | V | K+V |")
    print("|---|---|---|---|---|")
    table = {}
    for label, values in rows.items():
        kind, tokens, band, *part = label.split("|") + [""]
        if kind == "other_spot" and tokens != "effect_norm":
            table.setdefault((tokens, band), {})[part[0]] = np.mean(values)
    for (tokens, band), parts in sorted(table.items()):
        print(f"| {tokens} | {band} | " + " | ".join(f"{parts[p]:.2f}" if p in parts else "-" for p in ("K", "V", "KV")) + " |")
    control = {l.split("|", 1)[1]: np.mean(v) for l, v in rows.items() if l.startswith("same_spot") and "effect" not in l}
    for key in ("text|all|KV", "image|all|KV", "name|all|KV"):
        if key in control:
            print(f"- same-spot control, {key}: {control[key]:.2f}")
    for kind in ("other_spot", "same_spot"):
        key = f"{kind}|effect_norm"
        if key in rows:
            print(f"- {kind}: size of the full prompt-swap effect {np.mean(rows[key]):.3f} (normalised action units)")
    text, image = table.get(("text", "all"), {}).get("KV"), table.get(("image", "all"), {}).get("KV")
    if text is not None and image is not None:
        split = (text >= 0.7 and image < 0.3) or (image >= 0.7 and text < 0.3)
        print(f"- G-R2 route split: text {text:.2f}, image {image:.2f} -> {'PASS' if split else 'no clean split'}")


def ridge_accuracy(train_x, train_y, test_x, test_y, classes, alpha=10.0):
    mean, std = train_x.mean(0), train_x.std(0) + 1e-6
    a, b = (train_x - mean) / std, (test_x - mean) / std
    target = (train_y[:, None] == classes[None]).astype(np.float64)
    target -= target.mean(0)
    weights = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ target)
    return float((classes[(b @ weights).argmax(1)] == test_y).mean())


def probes(path):
    data = np.load(path)
    features = data["features"].astype(np.float64)
    scenes, objects, spots = features.shape[0], data["objects"], data["spots"]
    names = ["name-token K", "name-token V", "image-token K", "image-token V"]
    block = (spots[:, None] == spots[None]).astype(float)
    upper = np.triu_indices(len(objects), 1)
    print(f"\n**R5 probes, `{pathlib.Path(path).name}`** ({scenes} scenes x {len(objects)} names; identity: 10-way, "
          "half the scenes held out; spot: 2-way, one object held out; RSA: correlation with the same-spot block)\n")
    print("| Layer | " + " | ".join(f"{n}: identity / spot / RSA" for n in names) + " |")
    print("|---|" + "---|" * len(names))
    ids = np.tile(np.arange(len(objects)), scenes)
    scene_of = np.repeat(np.arange(scenes), len(objects))
    for layer in range(features.shape[2]):
        cells = []
        for part in range(len(names)):
            x = features[:, :, layer, part].reshape(scenes * len(objects), -1)
            held = scene_of % 2 == 1
            identity = ridge_accuracy(x[~held], ids[~held], x[held], ids[held], np.arange(len(objects)))
            hits = []
            for obj in range(len(objects)):
                out = ids == obj
                hits.append(ridge_accuracy(x[~out], spots[ids[~out]], x[out], spots[ids[out]], np.unique(spots)))
            mean = features[:, :, layer, part].mean(0)
            centred = mean - mean.mean(0)
            unit_rows = centred / (np.linalg.norm(centred, axis=1, keepdims=True) + 1e-9)
            rsa = float(np.corrcoef((unit_rows @ unit_rows.T)[upper], block[upper])[0, 1])
            cells.append(f"{100 * identity:.0f}% / {100 * np.mean(hits):.0f}% / {rsa:+.2f}")
        print(f"| {layer} | " + " | ".join(cells) + " |")


def procrustes(base_path, libero_path):
    base, tuned = np.load(base_path)["vocabulary"].astype(np.float64), np.load(libero_path)["vocabulary"].astype(np.float64)
    if base.size == 0 or tuned.size == 0:
        return
    rank = min(32, base.shape[0] // 4)
    print(f"\n**Base to LIBERO name-token K and V** ({base.shape[0]} nouns; linear CKA over all nouns, and R² of an "
          f"orthogonal Procrustes map in the top-{rank} principal subspace, fitted on half the nouns and scored on the "
          "other half)\n")
    print("| Layer | K: CKA / Procrustes R² | V: CKA / Procrustes R² |")
    print("|---|---|---|")
    half = np.arange(base.shape[0]) % 2 == 0
    for layer in range(base.shape[1]):
        cells = []
        for part in range(2):
            a, b = base[:, layer, part], tuned[:, layer, part]
            ac, bc = a - a.mean(0), b - b.mean(0)
            cka = np.linalg.norm(ac.T @ bc) ** 2 / (np.linalg.norm(ac.T @ ac) * np.linalg.norm(bc.T @ bc))
            ma, mb = a[half].mean(0), b[half].mean(0)
            pa = np.linalg.svd(a[half] - ma, full_matrices=False)[2][:rank].T
            pb = np.linalg.svd(b[half] - mb, full_matrices=False)[2][:rank].T
            xa, xb = (a - ma) @ pa, (b - mb) @ pb
            u, _, vt = np.linalg.svd(xa[half].T @ xb[half])
            scale = np.trace((xa[half] @ u @ vt).T @ xb[half]) / np.trace(xa[half].T @ xa[half])
            predicted = scale * xa[~half] @ (u @ vt)
            residual = ((xb[~half] - predicted) ** 2).sum()
            total = ((xb[~half] - xb[~half].mean(0)) ** 2).sum()
            cells.append(f"{cka:.3f} / {1 - residual / total:.3f}")
        print(f"| {layer} | " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default=str(HERE / "chunks"))
    parser.add_argument("--routes", default=str(HERE / "routes"))
    args = parser.parse_args()
    tasks = load(args.chunks)
    for phase in (0, 20, 40):
        for steps in (5, 10):
            table = print_gains(tasks, steps, phase)
            if table and phase == 0 and steps == 10:
                gate_g7(table)
    if tasks:
        gate_g3(tasks)
        binding(tasks)
    routes(args.routes)
    for name in ("libero", "base"):
        if (HERE / f"features_{name}.npz").exists():
            probes(HERE / f"features_{name}.npz")
    if (HERE / "features_base.npz").exists() and (HERE / "features_libero.npz").exists():
        procrustes(HERE / "features_base.npz", HERE / "features_libero.npz")


if __name__ == "__main__":
    main()
