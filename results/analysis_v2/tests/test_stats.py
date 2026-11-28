import json
import math
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import load  # noqa: E402
import stats  # noqa: E402

AGRESTI = [(11, 36, 10, 37), (16, 20, 22, 32), (14, 19, 7, 19), (2, 16, 1, 17),
           (6, 17, 0, 12), (1, 11, 0, 10), (1, 5, 1, 9), (4, 6, 6, 7)]


def test_cmh_on_the_multicentre_trial_table():
    stat, p = stats.cmh(AGRESTI)
    assert stat == pytest.approx(6.38, abs=0.01)
    assert p == pytest.approx(0.0115, abs=0.001)
    assert stats.mh_odds_ratio(AGRESTI) == pytest.approx(2.13, abs=0.01)


def test_cmh_single_stratum_is_scaled_pearson():
    a, n1, c, n2 = 30, 50, 18, 50
    total = n1 + n2
    expected = np.array([[n1 * (a + c) / total, n1 * (total - a - c) / total],
                         [n2 * (a + c) / total, n2 * (total - a - c) / total]])
    observed = np.array([[a, n1 - a], [c, n2 - c]])
    pearson = ((observed - expected) ** 2 / expected).sum()
    assert stats.cmh([(a, n1, c, n2)])[0] == pytest.approx(pearson * (total - 1) / total)


def test_mh_risk_difference_single_stratum():
    rd, se = stats.mh_risk_difference([(30, 50, 18, 50)])
    assert rd == pytest.approx(0.24)
    assert se == pytest.approx(math.sqrt(0.6 * 0.4 / 50 + 0.36 * 0.64 / 50))


def test_mh_risk_difference_weights_strata():
    tables = [(10, 50, 5, 50), (40, 50, 20, 50)]
    rd, se = stats.mh_risk_difference(tables)
    assert rd == pytest.approx((0.1 + 0.4) / 2)
    unequal = [(10, 100, 5, 50), (8, 10, 2, 10)]
    weights = [100 * 50 / 150, 10 * 10 / 20]
    expected = (weights[0] * (0.1 - 0.1) + weights[1] * (0.8 - 0.2)) / sum(weights)
    assert stats.mh_risk_difference(unequal)[0] == pytest.approx(expected)
    lo, hi = stats.risk_difference_ci(tables)[1:]
    assert lo < rd < hi and hi - lo == pytest.approx(2 * 1.96 * se)


def test_mh_handles_all_or_nothing_strata():
    rd, se = stats.mh_risk_difference([(0, 50, 0, 50), (50, 50, 0, 50)])
    assert rd == pytest.approx(0.5) and se == 0


def test_mcnemar_exact():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(5, 5) == 1.0
    assert stats.mcnemar_exact(10, 0) == pytest.approx(2 * 0.5 ** 10)
    assert stats.mcnemar_exact(1, 9) == pytest.approx(2 * (1 + 10) * 0.5 ** 10)


def test_paired_counts_and_correlation():
    first = {("t", i): i < 6 for i in range(10)}
    second = {("t", i): 2 <= i < 8 for i in range(10)}
    out = stats.paired(first, second)
    assert (out["pairs"], out["both"], out["first_only"], out["second_only"]) == (10, 4, 2, 2)
    assert out["p"] == 1.0 and out["phi"] == pytest.approx(1 / 6)
    assert stats.paired(first, first)["phi"] == pytest.approx(1.0)


def test_permutation_exact_matches_fisher_for_one_stratum():
    a, n1, c, n2 = 7, 10, 2, 10
    low, pmf = stats.hypergeom_pmf(20, 9, 10)
    observed = pmf[a - low]
    fisher = sum(p for p in pmf if p <= observed + 1e-12)
    assert stats.permutation_exact([(a, n1, c, n2)]) == pytest.approx(fisher)
    assert stats.permutation_exact([(5, 10, 5, 10), (3, 10, 3, 10)]) == 1.0


def test_permutation_exact_matches_monte_carlo():
    tables = [(9, 12, 4, 12), (3, 10, 2, 10), (6, 8, 5, 8)]
    exact = stats.permutation_exact(tables)
    rng = np.random.default_rng(0)
    centre = sum(n1 * (a + c) / (n1 + n2) for a, n1, c, n2 in tables)
    observed = abs(sum(a for a, _, _, _ in tables) - centre)
    hits = 0
    for _ in range(20000):
        total = 0
        for a, n1, c, n2 in tables:
            pool = np.array([1] * (a + c) + [0] * (n1 + n2 - a - c))
            total += rng.permutation(pool)[:n1].sum()
        hits += abs(total - centre) >= observed - 1e-9
    assert exact == pytest.approx(hits / 20000, abs=0.01)


def test_cluster_bootstrap_is_seeded_and_brackets_the_estimate():
    clusters = [(a, 50, c, 50) for a, c in [(46, 2), (0, 0), (25, 14), (31, 0), (0, 0), (11, 4), (30, 20)]]
    lo, hi = stats.cluster_bootstrap(clusters, draws=2000, seed=3)
    assert (lo, hi) == stats.cluster_bootstrap(clusters, draws=2000, seed=3)
    estimate = sum(c[0] for c in clusters) / 350 - sum(c[2] for c in clusters) / 350
    assert lo < estimate < hi
    assert stats.cluster_bootstrap([(10, 50, 10, 50)] * 5, draws=200) == (0.0, 0.0)


def test_tost_and_one_sided_margins():
    assert stats.tost(0.0, 0.02, 0.08) < 0.001
    assert stats.tost(0.07, 0.02, 0.08) > 0.3
    assert stats.tost(0.0, 0.02, 0.08) == pytest.approx(stats.normal_sf(4.0))
    assert stats.non_inferiority(-0.01, 0.02, 0.05) == pytest.approx(stats.normal_sf(2.0))
    assert stats.non_superiority(0.01, 0.01, 0.03) == pytest.approx(stats.normal_sf(2.0))
    assert stats.non_superiority(0.05, 0.01, 0.03) > 0.9


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_wilson_two_proportion_spearman_and_zero_bound():
    lo, hi = stats.wilson(23, 500)
    assert lo == pytest.approx(0.031, abs=0.001) and hi == pytest.approx(0.068, abs=0.001)
    assert stats.two_proportion_p(82, 500, 23, 500) == pytest.approx(1e-9, rel=0.6)
    assert stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert stats.spearman([1, 2, 2, 4], [4, 3, 3, 1]) == pytest.approx(-1.0)
    assert stats.upper_bound_zero(20) == pytest.approx(0.139, abs=0.001)


def step(t, close, eef):
    return {"timestep": t, "action": [0, 0, 0, 0, 0, 0, 1.0 if close else -1.0], "eef_pos": list(eef),
            "eef_quat": [0, 0, 0, 1], "gripper_qpos": [0.02, -0.02] if close else [0.039, -0.039]}


def write_episode(folder, stem, index, result, per_condition, steps, extra=None):
    suffix = result if result == "failure" or not per_condition else "success_(x)"
    data = {"task_description": stem.split("-")[-1].replace("_", " "), "episode_index": index, "result": result,
            "steps": steps}
    if per_condition is not None:
        data["conditions"] = [c["condition"] for c in per_condition]
        data["per_condition"] = per_condition
    data.update(extra or {})
    (folder / f"rollout_{stem}_{index:03d}_{suffix}.json").write_text(json.dumps(data))


@pytest.fixture()
def run_root(tmp_path):
    stem = "01-pick_up_the_cream_cheese_and_place_it_in_the_basket"
    cell = tmp_path / "run" / "negative-step_w2" / "attempt_t00" / "rollouts" / "libero_cf_object-1" / "trajectories"
    cell.mkdir(parents=True)
    cream = "in cream_cheese_1 basket_1_contain_region"
    soup = "in alphabet_soup_1 basket_1_contain_region"
    reach = [step(10, False, (-0.15, 0.0, 0.2)), step(11, True, (-0.15, 0.06, 0.02))]
    wrong = [step(10, False, (-0.15, 0.0, 0.2)), step(11, True, (-0.12, -0.24, 0.02))]
    write_episode(cell, stem, 0, "success", [{"condition": soup, "touched": False, "success": False},
                                              {"condition": cream, "touched": True, "success": True}], reach)
    write_episode(cell, stem, 1, "success", [{"condition": cream, "touched": False, "success": False},
                                              {"condition": soup, "touched": True, "success": True}], wrong)
    write_episode(cell, stem, 2, "failure", [{"condition": cream, "touched": True, "success": False},
                                              {"condition": soup, "touched": False, "success": False}],
                  [step(10, False, (-0.15, 0.0, 0.2))])
    write_episode(cell, stem, 2, "failure", [{"condition": cream, "touched": True, "success": False},
                                              {"condition": soup, "touched": False, "success": False}],
                  [step(10, False, (-0.15, 0.0, 0.2))])
    standard = tmp_path / "run" / "baseline" / "attempt_t00" / "rollouts" / "libero_object-1" / "trajectories"
    standard.mkdir(parents=True)
    write_episode(standard, "pick_up_the_alphabet_soup_and_place_it_in_the_basket", 0, "success", None, wrong)
    write_episode(standard, "pick_up_the_alphabet_soup_and_place_it_in_the_basket", 1, "failure", None, reach)
    return tmp_path / "run"


def test_load_reads_roles_from_condition_names_not_order(run_root):
    records = load.episodes(run_root, "negative-step_w2")
    assert [r["episode"] for r in records] == [0, 1, 2]
    assert [r["instructed_placed"] for r in records] == [True, False, False]
    assert [r["distractor_placed"] for r in records] == [False, True, False]
    assert [r["instructed_touched"] for r in records] == [True, False, True]
    assert all(r["suite"] == "libero_cf_object" and r["task"] == 0 and r["instructed"] == "cream cheese"
               for r in records)
    assert records[0]["task_key"] == "libero_cf_object/01-pick_up_the_cream_cheese_and_place_it_in_the_basket"


def test_load_labels_the_first_close(run_root):
    records = load.episodes(run_root, "negative-step_w2")
    assert [r["first_close"]["label"] for r in records] == ["instructed", "distractor", "never closed"]
    assert records[1]["first_close"]["spot"] == "B" and records[0]["first_close"]["spot"] is None
    assert records[0]["reach"] and not records[1]["reach"] and not records[2]["reach"]
    assert records[1]["grasp_any"] and not records[2]["grasp_any"]


def test_load_standard_suite_and_strata(run_root):
    records = load.episodes(run_root, "baseline")
    assert [r["success"] for r in records] == [True, False]
    assert records[0]["suite"] == "libero_object" and records[0]["instructed"] == "alphabet soup"
    assert records[0]["first_close"]["label"] == "instructed" and records[0]["first_close"]["spot"] == "B"
    guided = load.episodes(run_root, "negative-step_w2")
    tables = load.strata(guided, guided, "instructed_placed")
    assert tables == [(1, 3, 1, 3)]
    assert load.count(guided, "reach") == (1, 3)


def test_spatial_roles_follow_the_filename():
    roles = load.roles("libero_cf_spatial/14-pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate")
    assert roles == {"instructed": "akita_black_bowl_2", "trained": "akita_black_bowl_1"}
    roles = load.roles("libero_cf_spatial/15-pick_up_the_ramekin_and_place_it_on_the_plate")
    assert roles["instructed"] == "glazed_rim_porcelain_ramekin_1"
    roles = load.roles("libero_cf_object/01-pick_up_the_cream_cheese_and_place_it_in_the_basket", "salad dressing")
    assert roles == {"instructed": "salad_dressing_1", "trained": "alphabet_soup_1"}
