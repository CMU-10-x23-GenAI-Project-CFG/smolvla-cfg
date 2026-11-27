"""Offline shortcut diagnostics (proposal Sec. 4, "Making SmolVLA guidable").

On first observations of libero_cf_object episodes (analysis/dump_first_obs.py) we measure the planned reach of one
sampled chunk -- the summed xy translation command, sum_h a_h[:2] -- and compare how much it moves when we change

  noise        resample the initial noise                    (same instruction, same image)
  instruction  instructed prompt -> scene's training prompt  (same noise, same image)
  image        this scene's images -> another CF scene's     (same noise, same instruction)

and the direction of the guidance vector g = reach(instructed) - reach(training prompt) (the update CFG with DeLock's
negative adds per unit of w), against:

  memorised   memorised spot of the instructed name (where it sits in its own training scene) - eef
  instructed  actual position of the instructed object in this scene - eef

    python analysis/shortcut.py --model smolvla --checkpoint k1000dai/smolvla_libero_finetune \
        --obs results/shortcut/first_obs.npz --out results/shortcut/smolvla_orig.json
"""

import argparse
import json
import pathlib

import numpy as np

from cfgvla.spec import parse

NONE = parse("method=none")


def load_model(kind, checkpoint):
    if kind == "smolvla":
        from smolvla_cf.policy import SmolVLA

        m = SmolVLA(checkpoint) if checkpoint else SmolVLA()
        size = 256
    else:
        from pi05_cf.serve import Pi05

        m = Pi05(checkpoint) if checkpoint else Pi05()
        size = 224
    return m, size


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["smolvla", "pi05"], required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--obs", required=True)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    model, size = load_model(args.model, args.checkpoint)
    from openpi_client import image_tools

    d = np.load(args.obs)
    n = len(d["task_id"])

    def reach(i, prompt, seed, image_from=None):
        j = i if image_from is None else image_from
        img, wrist = d["image"][j], d["wrist"][j]
        if size != img.shape[0]:
            img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, size, size))
            wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, size, size))
        obs = {"observation/image": img, "observation/wrist_image": wrist, "observation/state": d["state"][i],
               "prompt": prompt, "noise_seed": seed}
        a = np.asarray(model.infer(obs, NONE)["actions"])
        return a[:, :2].sum(0)

    per = []
    for i in range(n):
        task, trial = int(d["task_id"][i]), int(d["trial"][i])
        other = next(j for j in range(n) if int(d["trial"][j]) == trial and int(d["task_id"][j]) == (task + 1) % 10)
        r_inst = [reach(i, str(d["prompt"][i]), s) for s in range(args.seeds)]
        r_train = [reach(i, str(d["train_prompt"][i]), s) for s in range(args.seeds)]
        r_img = [reach(i, str(d["prompt"][i]), s, image_from=other) for s in range(args.seeds)]
        noise_eff = np.mean([np.linalg.norm(r_inst[s] - r_inst[t]) for s in range(args.seeds) for t in range(s)])
        instr_eff = np.mean([np.linalg.norm(r_inst[s] - r_train[s]) for s in range(args.seeds)])
        image_eff = np.mean([np.linalg.norm(r_inst[s] - r_img[s]) for s in range(args.seeds)])
        g = np.mean(r_inst, 0) - np.mean(r_train, 0)
        eef = d["eef"][i][:2]
        mean_reach = np.mean(r_inst, 0)
        per.append({
            "task_id": task, "trial": trial, "noise": float(noise_eff), "instruction": float(instr_eff),
            "image": float(image_eff),
            "cos_g_memorised": cos(g, d["memo_instructed"][i][:2] - eef),
            "cos_g_instructed": cos(g, d["instructed_pos"][i][:2] - eef),
            "cos_g_memo_minus_distractor": cos(g, d["memo_instructed"][i][:2] - d["distractor_pos"][i][:2]),
            "cos_g_instr_minus_distractor": cos(g, d["instructed_pos"][i][:2] - d["distractor_pos"][i][:2]),
            "cos_reach_instructed": cos(mean_reach, d["instructed_pos"][i][:2] - eef),
            "cos_reach_distractor": cos(mean_reach, d["distractor_pos"][i][:2] - eef),
            "cos_reach_memorised": cos(mean_reach, d["memo_instructed"][i][:2] - eef),
        })
        print(i, {k: round(v, 3) for k, v in per[-1].items() if isinstance(v, float)}, flush=True)
    keys = [k for k in per[0] if k not in ("task_id", "trial")]
    summary = {k: float(np.mean([r[k] for r in per])) for k in keys}
    summary["instruction_over_noise"] = float(np.mean([r["instruction"] for r in per]) / np.mean([r["noise"] for r in per]))
    summary["image_over_noise"] = float(np.mean([r["image"] for r in per]) / np.mean([r["noise"] for r in per]))
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps({"model": args.model, "checkpoint": args.checkpoint,
                                                  "summary": summary, "per_obs": per}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
