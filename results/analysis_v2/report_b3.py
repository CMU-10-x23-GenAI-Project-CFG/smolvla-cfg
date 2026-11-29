import argparse
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import load  # noqa: E402
import stats  # noqa: E402
from report import cell, compare, describe, get, table  # noqa: E402

TEST, SUPPORT = range(0, 20), range(20, 30)


def pick(records, entry, episodes):
    return [r for r in records if r["task_key"] == entry["task_key"] and str(r["instructed"]).replace("_", " ") == entry["object"]
            and r["episode"] in episodes]


def fisher(a, b, c, d):
    def p(x):
        return math.comb(a + b, x) * math.comb(c + d, a + c - x) / math.comb(a + b + c + d, a + c)

    low, high = max(0, a + c - (c + d)), min(a + b, a + c)
    observed = p(a)
    return sum(p(x) for x in range(low, high + 1) if p(x) <= observed * (1 + 1e-9))


def gather(args):
    rows = []
    for entry in load.V2["matrix"]:
        if entry["existing"]:
            base = get(args.b1_root, "baseline")
            guided = get(args.b1_root, "negative-step_w2")
            support = base
        else:
            base = get(args.matrix_root, "baseline")
            guided = get(args.matrix_root, "negative-step_w2")
            support = get(args.support_root, "baseline")
        row = {"entry": entry, "base": pick(base, entry, TEST), "guided": pick(guided, entry, TEST),
               "support": pick(support, entry, SUPPORT)}
        if row["base"] and row["guided"] and row["support"]:
            rows.append(row)
    return rows


def k(records, field):
    return load.count(records, field)[0]


def b3(args):
    rows = gather(args)
    print(f"### B3: support law on the (scene, object) matrix, {len(rows)} pairs\n")
    print("Support is the unguided first-grasp count on trials 20-29. Baseline and guided columns use trials 0-19. "
          "`same spot` means the instructed object was trained at the spot the scene's own target occupies.\n")
    print("| Scene | Instructed object | New pair | Same spot | Support /10 | Baseline reach /20 | Guided reach /20 | "
          "Baseline placed /20 | Guided placed /20 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        entry = row["entry"]
        row["s"], row["b"], row["g"] = k(row["support"], "reach"), k(row["base"], "reach"), k(row["guided"], "reach")
        row["same"] = entry["object_spot"] == entry["target_spot"]
        print(f"| {entry['task_id'] + 1:02d} | {entry['object']} | {'no' if entry['existing'] else 'yes'} | "
              f"{'yes' if row['same'] else 'no'} | {row['s']}/{len(row['support'])} | {row['b']}/{len(row['base'])} | "
              f"{row['g']}/{len(row['guided'])} | {k(row['base'], 'instructed_placed')}/{len(row['base'])} | "
              f"{k(row['guided'], 'instructed_placed')}/{len(row['guided'])} |")
    for label, subset in (("all pairs", rows), ("new pairs", [r for r in rows if not r["entry"]["existing"]])):
        zero = [r for r in subset if r["s"] == 0]
        some = [r for r in subset if r["s"] > 0]
        a, c = sum(r["g"] > 0 for r in some), sum(r["g"] > 0 for r in zero)
        print(f"\n**Support law, {label}**\n")
        print(f"- support > 0: guided reach > 0 in {a}/{len(some)} pairs; support = 0: in {c}/{len(zero)} pairs; "
              f"Fisher exact p = {fisher(a, len(some) - a, c, len(zero) - c):.2g}" if some and zero else
              f"- support > 0 in {len(some)} pairs, support = 0 in {len(zero)} pairs")
        gains = [(r["g"] - r["b"]) / 20 for r in subset]
        print(f"- Spearman rho(support, guided reach minus baseline reach) = {stats.spearman([r['s'] for r in subset], gains):.2f}; "
              f"rho(support, guided reach) = {stats.spearman([r['s'] for r in subset], [r['g'] for r in subset]):.2f}")
        print(f"- a pair with 0/20 guided reaches has a 95% upper bound of {100 * stats.upper_bound_zero(20):.0f}% on its rate")
        for name, part in (("same spot", [r for r in subset if r["same"]]), ("different spot", [r for r in subset if not r["same"]])):
            base = [x for r in part for x in r["base"]]
            guided = [x for r in part for x in r["guided"]]
            print(f"- {name}, {len(part)} pairs: baseline reach {cell(base, 'reach')}, guided reach {cell(guided, 'reach')}; "
                  f"baseline placed {cell(base, 'instructed_placed')}, guided placed {cell(guided, 'instructed_placed')}; "
                  f"pairs with support 0: {sum(r['s'] == 0 for r in part)}")
    new = [r for r in rows if not r["entry"]["existing"]]
    base = [x for r in new for x in r["base"]]
    guided = [x for r in new for x in r["guided"]]
    table("New pairs pooled", [("baseline", base), ("negative-step_w2", guided)],
          [("instructed_placed", "Instructed placed"), ("reach", "First grasp on instructed"),
           ("distractor_placed", "Distractor placed"), ("empty_grasp", "Empty or never closed")])
    for field in ("reach", "instructed_placed"):
        describe(f"negative-step_w2 minus baseline on the new pairs, {field}", compare(guided, base, field))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-root", default="pi05_b3_matrix")
    parser.add_argument("--support-root", default="pi05_b3_support")
    parser.add_argument("--b1-root", default="pi05_b1_cf_object")
    b3(parser.parse_args())


if __name__ == "__main__":
    main()
