import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import load  # noqa: E402
import stats  # noqa: E402

RESULTS = HERE.parents[1] / "results"
CF_FIELDS = [("instructed_placed", "Instructed placed"), ("reach", "First grasp on instructed"),
             ("distractor_placed", "Distractor placed"), ("empty_grasp", "Empty or never closed")]
STD_FIELDS = [("success", "Success"), ("empty_grasp", "Empty or never closed")]
_cache = {}


def get(root, config):
    key = (root, config)
    if key not in _cache:
        _cache[key] = load.episodes(RESULTS / root, config)
    return _cache[key]


def pooled(root, configs):
    out = []
    for config in configs:
        out += [{**r, "episode": (config, r["episode"])} for r in get(root, config)]
    return out


def cell(records, field):
    k, n = load.count(records, field)
    if n == 0:
        return "-"
    lo, hi = stats.wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.1f}%, CI {100 * lo:.1f}–{100 * hi:.1f})"


def table(title, rows, fields):
    print(f"\n**{title}**\n")
    print("| Config | " + " | ".join(label for _, label in fields) + " |")
    print("|---|" + "---|" * len(fields))
    for name, records in rows:
        print(f"| {name} | " + " | ".join(cell(records, field) for field, _ in fields) + " |")


def per_task(name, records, field):
    tasks = sorted({load.stratum(r) for r in records})
    counts = [load.count([r for r in records if load.stratum(r) == t], field) for t in tasks]
    print(f"- {name}, {field} per task: " + " ".join(f"{k}/{n}" for k, n in counts))


def compare(first, second, field):
    tables = load.strata(first, second, field)
    rd, lo, hi = stats.risk_difference_ci(tables)
    se = stats.mh_risk_difference(tables)[1]
    out = {"rd": rd, "lo": lo, "hi": hi, "se": se, "cmh_p": stats.cmh(tables)[1],
           "perm_p": stats.permutation_exact(tables), "boot": stats.cluster_bootstrap(tables),
           "strata": len(tables)}
    pairs = stats.paired(load.matched(first, field), load.matched(second, field))
    if pairs["pairs"]:
        out["paired"] = pairs
    return out


def describe(label, result):
    text = (f"- {label}: risk difference {100 * result['rd']:+.1f} points (MH over {result['strata']} tasks, "
            f"CI {100 * result['lo']:+.1f} to {100 * result['hi']:+.1f}), CMH p={result['cmh_p']:.2g}, exact permutation "
            f"p={result['perm_p']:.2g}, task-cluster bootstrap CI {100 * result['boot'][0]:+.1f} to "
            f"{100 * result['boot'][1]:+.1f}")
    if "paired" in result:
        p = result["paired"]
        text += (f"; matched pairs {p['pairs']}: {p['first_only']} vs {p['second_only']} discordant, "
                 f"McNemar p={p['p']:.2g}, phi={p['phi']:.2f}")
    print(text)
    return result


def spots(records):
    counts = {}
    for r in records:
        label = r["first_close"]["spot"] or ("never closed" if r["first_close"]["label"] == "never closed" else "elsewhere")
        target = load.TASKS[r["task_key"]]["target_spot"]
        key = label if label in ("never closed", "elsewhere") else ("target spot" if label == target else "other spot")
        counts[key] = counts.get(key, 0) + 1
    return counts


def b1(args):
    cf, std = args.cf_root, args.std_root
    primaries = []
    print(f"### B1 report: `{cf}`, `{std}`")

    anchors = [("baseline", "pi05_cf_object_n50_delta", "baseline"),
               ("negative-step_w2", "pi05_cf_object_n50_delta", "negative-step_w2")]
    table("Anchors on libero_cf_object", [(f"{c} (this host)", get(cf, c)) for c, _, _ in anchors] +
          [(f"{c} (Delta)", get(root, old)) for c, root, old in anchors], CF_FIELDS)
    for config, root, old in anchors:
        for field in ("instructed_placed", "reach"):
            describe(f"{config} {field}, this host minus Delta", compare(get(cf, config), get(root, old), field))
    table("Anchor on libero_object", [("baseline (this host)", get(std, "baseline")),
                                      ("baseline (Delta)", get("pi05_libero_object_n50_delta", "baseline"))], STD_FIELDS)
    describe("baseline success, this host minus Delta",
             compare(get(std, "baseline"), get("pi05_libero_object_n50_delta", "baseline"), "success"))

    same = pooled(cf, ["absentsame1-step_w2", "absentsame2-step_w2"])
    other = pooled(cf, ["absentother1-step_w2", "absentother2-step_w2"])
    rows = [(c, get(cf, c)) for c in ("baseline", "negative-step_w2", "absentsame1-step_w2", "absentsame2-step_w2",
                                      "absentother1-step_w2", "absentother2-step_w2", "oov-step_w2")]
    table("Idea 1: where the negative points", rows + [("absent, same spot (pooled)", same),
                                                      ("absent, other spot (pooled)", other)], CF_FIELDS)
    for name, records in rows:
        per_task(name, records, "reach")
    result = describe("same spot minus oracle per-step w2, first grasp on instructed", compare(same, get(cf, "negative-step_w2"), "reach"))
    p = stats.tost(result["rd"], result["se"], 0.08)
    print(f"  - TOST, margin 8 points: p={p:.2g} ({'equivalent' if p < 0.05 else 'not shown equivalent'})")
    primaries.append(("idea 1 same-spot equivalence", p))
    result = describe("other spot minus baseline, first grasp on instructed", compare(other, get(cf, "baseline"), "reach"))
    p = stats.non_superiority(result["rd"], result["se"], 0.03)
    print(f"  - non-superiority, margin 3 points: p={p:.2g} ({'no gain' if p < 0.05 else 'a gain is not excluded'})")
    primaries.append(("idea 1 other-spot non-superiority", p))
    describe("oov minus generic w2 (Delta, final chunk), instructed placed",
             compare(get(cf, "oov-step_w2"), get("pi05_cf_object_n50_delta", "generic_w2"), "instructed_placed"))

    swaps = ["swapsame1_w1", "swapsame2_w1", "swapother1_w1", "swapother2_w1"]
    table("E1: name swap on libero_object, no guidance (success = the scene's own target placed)",
          [("baseline", get(std, "baseline"))] + [(c, get(std, c)) for c in swaps], STD_FIELDS)
    for config in ["baseline", *swaps]:
        print(f"- {config} first close: {spots(get(std, config))}")
    result = describe("same-spot swaps minus baseline, success",
                      compare(pooled(std, swaps[:2]), get(std, "baseline"), "success"))
    primaries.append(("E1 same-spot swap vs baseline (difference)", result["cmh_p"]))

    table("Idea 6: controls on libero_cf_object", [(c, get(cf, c)) for c in ("baseline", "negation_w1", "baseline20_w1")],
          CF_FIELDS)
    for config in ("negation_w1", "baseline20_w1"):
        result = describe(f"{config} minus baseline, instructed placed",
                          compare(get(cf, config), get(cf, "baseline"), "instructed_placed"))
        primaries.append((f"idea 6 {config} vs baseline (difference)", result["cmh_p"]))

    extra = [(c, get(cf, c)) for c in ("negative-gate_w3", "opgmask_w2", "va_w1.5") if get(cf, c)]
    table("Idea 4 on libero_cf_object", [("baseline", get(cf, "baseline")), ("negative-step_w2", get(cf, "negative-step_w2")),
                                         ("negative-step_w3 (Modal L4)", get("pi05_cf_object_n50_confirm", "negative-step_w3")),
                                         ("mask_w2 (Delta, final chunk)", get("pi05_cf_object_n50_delta", "mask_w2"))] + extra,
          CF_FIELDS)
    result = describe("gated w3 minus ungated per-step w3 (Modal), instructed placed",
                      compare(get(cf, "negative-gate_w3"), get("pi05_cf_object_n50_confirm", "negative-step_w3"),
                              "instructed_placed"))
    p = stats.non_inferiority(result["rd"], result["se"], 0.05)
    print(f"  - non-inferiority, margin 5 points: p={p:.2g} ({'non-inferior' if p < 0.05 else 'not shown'})")
    primaries.append(("idea 4 gate non-inferiority on CF", p))
    table("Idea 4 on libero_object", [("baseline", get(std, "baseline"))] +
          [(c, get(std, c)) for c in ("negative-gate_w3", "opgmask_w2") if get(std, c)] +
          [("negative-step_w2 (Delta)", get("pi05_libero_object_n50_delta", "negative-step_w2")),
           ("negative-step_w3 (Delta)", get("pi05_libero_object_n50_delta", "negative-step_w3"))], STD_FIELDS)
    k, n = load.count(get(std, "negative-gate_w3"), "success")
    print(f"- gate on standard tasks: {k}/{n}; the 90% bar is {'met' if n and k / n >= 0.9 else 'not met'}")

    print("\n**Holm over the primary endpoints**\n")
    adjusted = stats.holm([p for _, p in primaries])
    for (name, p), q in zip(primaries, adjusted):
        print(f"- {name}: p={p:.2g}, Holm-adjusted {q:.2g}")


def summary(args):
    fields = STD_FIELDS if args.standard else CF_FIELDS
    configs = args.configs.split(",") if args.configs else load.configs(RESULTS / args.root)
    table(args.root, [(c, get(args.root, c)) for c in configs], fields)
    for config in configs[1:]:
        describe(f"{config} minus {configs[0]}, {fields[0][0]}",
                 compare(get(args.root, config), get(args.root, configs[0]), fields[0][0]))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("b1")
    p.add_argument("--cf-root", default="pi05_b1_cf_object")
    p.add_argument("--std-root", default="pi05_b1_libero_object")
    p = sub.add_parser("summary")
    p.add_argument("root")
    p.add_argument("--configs")
    p.add_argument("--standard", action="store_true")
    args = parser.parse_args()
    {"b1": b1, "summary": summary}[args.action](args)


if __name__ == "__main__":
    main()
