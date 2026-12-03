"""Cluster paired bootstrap (final Alg. 13) and the decision rules (final Sec. 7)."""

import itertools
import json

import numpy as np
import pytest

from diff_dist.analysis import (
    ClusterMean,
    Statistic,
    TrialTable,
    action_gap_analysis,
    analyze,
    bootstrap_counts,
    cluster_bootstrap,
    conjunction,
    difference,
    merge_recovery,
    milestone_rule,
    percentile_bounds,
    three_way_label,
    unperturbed_seed_contrasts,
    write_analysis,
)
from diff_dist.config import Config, to_dict

LEVELS = (0.0, 10.0, 20.0, 40.0)
MAX_STEPS = 250
STUDENT, TEACHER = "S-1", "T-H18"


def grid(seeds, levels=LEVELS, invalid=frozenset()):
    """Perturbation records: one direction at 0, four otherwise; some invalid."""
    records = []
    for seed in seeds:
        for level_index, delta in enumerate(levels):
            for direction in range(4 if delta > 0 else 1):
                valid = (seed, level_index, direction) not in invalid
                records.append(
                    {
                        "seed": seed,
                        "level_index": level_index,
                        "delta": delta,
                        "direction": direction,
                        "valid": valid,
                        "failed_conditions": [] if valid else ["penetration"],
                    }
                )
    return records


def trials_for(arm, timing, perturbations, success_fn, latency=0):
    """One trial per valid perturbation with ``success_fn(seed, level, direction)``."""
    trials = []
    for p in perturbations:
        if not p["valid"]:
            continue
        success = bool(success_fn(p["seed"], p["level_index"], p["direction"]))
        trials.append(
            {
                "arm": arm,
                "timing": timing,
                "latency_steps": latency,
                "seed": p["seed"],
                "level_index": p["level_index"],
                "delta": p["delta"],
                "direction": p["direction"],
                "success": success,
                "t_rec": 100 if success else MAX_STEPS,
                "censored": not success,
                "cov_max": 0.97 if success else 0.4,
                "cov_final": 0.9 if success else 0.3,
            }
        )
    return trials


def table_of(perturbations, *trial_lists, levels=LEVELS):
    trials = [t for trial_list in trial_lists for t in trial_list]
    return TrialTable(trials, perturbations, levels, MAX_STEPS)


def recovery_payload(perturbations, *trial_lists, levels=LEVELS):
    cfg = Config()
    cfg.recovery.levels = tuple(levels)
    cfg.recovery.bootstrap_samples = 300
    return {
        "config": to_dict(cfg),
        "teacher_config": to_dict(cfg),
        "teacher_checkpoint": {"sha256": "teacher"},
        "student_checkpoint": {"sha256": "student"},
        "snapshots": {"sha256": "snapshots"},
        "stale_rule": "skip",
        "train_seeds": {"teacher": 42, "student": 42},
        "arms": [],
        "perturbations": perturbations,
        "trials": [t for trial_list in trial_lists for t in trial_list],
    }


# ----- bootstrap ---------------------------------------------------------------------
def test_bootstrap_counts_draw_whole_clusters_with_replacement():
    counts = bootstrap_counts(7, 500, np.random.default_rng(0))
    assert counts.shape == (500, 7)
    assert (counts.sum(axis=1) == 7).all() and (counts >= 0).all()
    assert counts.max() > 1 and (counts == 0).any()  # with replacement
    assert np.array_equal(counts, bootstrap_counts(7, 500, np.random.default_rng(0)))
    assert counts.mean(axis=0) == pytest.approx(np.ones(7), abs=0.15)


def test_directions_of_a_snapshot_are_never_separated():
    seeds = list(range(100000, 100012))
    perturbations = grid(seeds)
    rng = np.random.default_rng(3)
    # In every snapshot exactly two of the four directions succeed (which two
    # varies), so any resample of whole snapshots has a success rate of exactly 1/2.
    winners = {seed: set(rng.choice(4, size=2, replace=False)) for seed in seeds}
    trials = trials_for(
        TEACHER, "paused", perturbations, lambda s, level, k: k in winners[s]
    )
    table = table_of(perturbations, trials)
    counts = bootstrap_counts(table.n_clusters, 2000, np.random.default_rng(1))
    mean = table.cell_mean(TEACHER, "paused", "success", [3])
    assert (mean.count == 4).all() and (mean.total == 2).all()
    result = cluster_bootstrap(Statistic([(1.0, mean)]), counts)
    assert result["estimate"] == 0.5 and result["ci95"] == [0.5, 0.5]
    # A per-trial resample would separate the directions and give a real interval.
    outcomes = np.array([t["success"] for t in trials if t["level_index"] == 3], float)
    per_trial = outcomes[rng.integers(0, len(outcomes), (2000, len(outcomes)))].mean(1)
    assert np.percentile(per_trial, 97.5) - np.percentile(per_trial, 2.5) > 0.1


def test_identical_arms_give_a_zero_width_interval_at_zero():
    seeds = list(range(100000, 100020))
    perturbations = grid(seeds)
    rng = np.random.default_rng(5)
    outcome = {
        (p["seed"], p["level_index"], p["direction"]): rng.random() < 0.4
        for p in perturbations
    }
    lookup = lambda s, level, k: outcome[(s, level, k)]  # noqa: E731
    table = table_of(
        perturbations,
        trials_for(STUDENT, "paused", perturbations, lookup),
        trials_for(TEACHER, "paused", perturbations, lookup),
    )
    counts = bootstrap_counts(table.n_clusters, 1000, np.random.default_rng(2))
    for level_index in range(len(LEVELS)):
        contrast = difference(
            table.cell_mean(STUDENT, "paused", "success", [level_index]),
            table.cell_mean(TEACHER, "paused", "success", [level_index]),
        )
        result = cluster_bootstrap(contrast, counts, predicted_sign="negative")
        assert result["estimate"] == 0.0 and result["ci95"] == [0.0, 0.0]
        assert result["label"] == "inconclusive"  # zero is contained, not excluded


def test_paired_interval_covers_a_known_difference_at_the_nominal_rate():
    rng = np.random.default_rng(11)
    n_snapshots, n_directions, true_difference = 40, 4, -0.2
    n_datasets, n_resamples = 400, 400
    covered = 0
    widths = []
    for _ in range(n_datasets):
        # Snapshot-level success propensity shared by both arms and all directions.
        propensity = rng.uniform(0.3, 0.8, size=(n_snapshots, 1))
        teacher = rng.random((n_snapshots, n_directions)) < propensity
        student = rng.random((n_snapshots, n_directions)) < propensity + true_difference
        ones = np.full(n_snapshots, float(n_directions))
        contrast = difference(
            ClusterMean(student.sum(axis=1).astype(float), ones),
            ClusterMean(teacher.sum(axis=1).astype(float), ones),
        )
        counts = bootstrap_counts(n_snapshots, n_resamples, rng)
        result = cluster_bootstrap(contrast, counts, predicted_sign="negative")
        lower, upper = result["ci95"]
        covered += lower <= true_difference <= upper
        widths.append(upper - lower)
    coverage = covered / n_datasets
    # Nominal 0.95; binomial noise over 400 data sets is about +-0.011 (1 sd) and
    # the percentile bootstrap is slightly liberal at 40 clusters.
    assert 0.90 <= coverage <= 0.985, coverage
    assert 0.1 < np.mean(widths) < 0.35


def test_statistic_is_evaluated_on_the_same_resample_for_every_term():
    # Two perfectly dependent means: a paired difference that is constant in every
    # resample only if both terms see the same multiplicities.
    values = np.array([0.0, 1.0, 2.0, 5.0, 9.0])
    ones = np.ones(5)
    contrast = difference(ClusterMean(values + 1.5, ones), ClusterMean(values, ones))
    counts = bootstrap_counts(5, 300, np.random.default_rng(0))
    samples = contrast.evaluate(counts.astype(float))
    assert np.allclose(samples, 1.5)
    result = cluster_bootstrap(contrast, counts, predicted_sign="positive")
    assert (
        result["ci95"] == pytest.approx([1.5, 1.5]) and result["label"] == "supported"
    )


def test_undefined_resamples_are_counted_and_an_empty_statistic_is_not_evaluated():
    # Only cluster 0 has trials, so resamples that miss it are undefined.
    mean = ClusterMean(np.array([1.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0]))
    counts = bootstrap_counts(3, 400, np.random.default_rng(0))
    result = cluster_bootstrap(Statistic([(1.0, mean)]), counts)
    missed = int((counts[:, 0] == 0).sum())
    assert missed > 0 and result["n_undefined_resamples"] == missed
    assert result["estimate"] == 0.5 and result["ci95"] == [0.5, 0.5]
    empty = ClusterMean(np.zeros(3), np.zeros(3))
    result = cluster_bootstrap(Statistic([(1.0, empty)]), counts, "positive")
    assert result["estimate"] is None and result["label"] == "not_evaluated"


# ----- labels and simultaneous intervals -----------------------------------------------
def test_three_way_label_separates_support_contradiction_and_inconclusive():
    assert three_way_label(-0.3, -0.1, "negative") == "supported"
    assert three_way_label(-0.3, -0.1, "positive") == "contradicted"
    assert three_way_label(0.1, 0.3, "positive") == "supported"
    assert three_way_label(0.1, 0.3, "negative") == "contradicted"
    assert three_way_label(-0.1, 0.2, "negative") == "inconclusive"
    assert three_way_label(-0.1, 0.2, "positive") == "inconclusive"
    # An end point at zero contains zero.
    assert three_way_label(0.0, 0.2, "positive") == "inconclusive"
    assert three_way_label(-0.2, 0.0, "negative") == "inconclusive"
    with pytest.raises(ValueError):
        three_way_label(0.2, 0.1, "positive")
    with pytest.raises(ValueError):
        three_way_label(0.1, 0.2, "upward")


def test_bonferroni_percentiles_and_simultaneous_interval():
    assert percentile_bounds() == (2.5, 97.5)
    assert percentile_bounds(4) == pytest.approx((0.625, 99.375))
    with pytest.raises(ValueError):
        percentile_bounds(0)
    rng = np.random.default_rng(4)
    values = rng.normal(0.3, 1.0, size=30)
    statistic = Statistic([(1.0, ClusterMean(values, np.ones(30)))])
    counts = bootstrap_counts(30, 4000, np.random.default_rng(5))
    result = cluster_bootstrap(statistic, counts, "positive", family_size=4)
    samples = statistic.evaluate(counts.astype(float))
    # Both intervals are percentiles of the same resamples.
    assert result["ci95"] == pytest.approx(np.percentile(samples, [2.5, 97.5]).tolist())
    assert result["ci_simultaneous"] == pytest.approx(
        np.percentile(samples, [0.625, 99.375]).tolist()
    )
    assert result["simultaneous_percentiles"] == pytest.approx([0.625, 99.375])
    assert result["ci_simultaneous"][0] < result["ci95"][0]
    assert result["ci_simultaneous"][1] > result["ci95"][1]
    assert result["family_size"] == 4
    assert "ci_simultaneous" not in cluster_bootstrap(statistic, counts, "positive")


def test_milestone_rule_and_its_simultaneous_check_on_synthetic_intervals():
    def row(ci, simultaneous):
        return {"estimate": 0.0, "ci95": ci, "ci_simultaneous": simultaneous}

    all_contain = [row([-0.2, 0.1], [-0.3, 0.2])] * 4
    rule = milestone_rule(all_contain)
    assert rule["rejected_pointwise"] and rule["rejected_simultaneous"]
    assert rule["rules_agree"]
    # One pointwise interval excludes zero, but its simultaneous interval does not:
    # the milestone rule does not reject, the simultaneous check does.
    one_excludes = all_contain[:3] + [row([-0.3, -0.01], [-0.35, 0.02])]
    rule = milestone_rule(one_excludes)
    assert not rule["rejected_pointwise"] and rule["rejected_simultaneous"]
    assert not rule["rules_agree"]
    # An interval entirely above zero also prevents rejection (the label reports
    # it as contradicting H1's direction).
    above = all_contain[:3] + [row([0.05, 0.3], [0.01, 0.35])]
    rule = milestone_rule(above)
    assert not rule["rejected_pointwise"] and not rule["rejected_simultaneous"]
    assert three_way_label(0.05, 0.3, "negative") == "contradicted"


# ----- growth contrast ---------------------------------------------------------------
def test_growth_contrast_pairs_each_displaced_trial_with_its_own_baseline():
    levels = (0.0, 40.0)
    seeds = [1, 2, 3]
    # At the displaced level snapshot 1 keeps directions 0 and 1, snapshot 2 all
    # four, snapshot 3 none.
    invalid = {(1, 1, 2), (1, 1, 3)} | {(3, 1, k) for k in range(4)}
    perturbations = grid(seeds, levels, invalid)
    student = {
        (1, 0, 0): 1, (2, 0, 0): 0, (3, 0, 0): 0,
        (1, 1, 0): 0, (1, 1, 1): 0,
        (2, 1, 0): 0, (2, 1, 1): 1, (2, 1, 2): 0, (2, 1, 3): 0,
    }  # fmt: skip
    teacher = {
        (1, 0, 0): 1, (2, 0, 0): 1, (3, 0, 0): 0,
        (1, 1, 0): 1, (1, 1, 1): 0,
        (2, 1, 0): 1, (2, 1, 1): 1, (2, 1, 2): 1, (2, 1, 3): 0,
    }  # fmt: skip
    table = table_of(
        perturbations,
        trials_for(
            STUDENT, "paused", perturbations, lambda s, i, k: student[(s, i, k)]
        ),
        trials_for(
            TEACHER, "paused", perturbations, lambda s, i, k: teacher[(s, i, k)]
        ),
        levels=levels,
    )
    mean = table.growth_mean(STUDENT, TEACHER, "paused", "success", 1, 0)
    # Per snapshot: valid pairs and the sum of (D(s, 40, k) - D(s, 0, 0)), with
    # D = Y_student - Y_teacher. Snapshot 1: D0 = 0, D = (-1, 0) -> -1 over 2
    # pairs. Snapshot 2: D0 = -1, D = (-1, 0, -1, 0) -> (0 + 1 + 0 + 1) = 2 over 4.
    assert mean.count.tolist() == [2.0, 4.0, 0.0]
    assert mean.total.tolist() == [-1.0, 2.0, 0.0]
    gamma = Statistic([(1.0, mean)]).evaluate(np.ones(3))
    assert gamma == pytest.approx((-1.0 + 2.0) / 6.0)
    # v0.1's Delta_1(40) - Delta_1(0) averages the baseline over all three
    # snapshots, including the one with no valid displaced trial: a different number.
    delta_40 = (-1 + 0 - 1 + 0 - 1 + 0) / 6
    delta_0 = (0 - 1 + 0) / 3
    assert gamma != pytest.approx(delta_40 - delta_0)

    result = analyze(recovery_payload(perturbations, *[
        trials_for(STUDENT, "paused", perturbations, lambda s, i, k: student[(s, i, k)]),
        trials_for(TEACHER, "paused", perturbations, lambda s, i, k: teacher[(s, i, k)]),
    ], levels=levels))  # fmt: skip
    (row,) = result["h1"]["growth"]["success"]
    assert row["delta"] == 40.0 and row["is_growth_contrast"]
    assert row["n_pairs"] == 6 and row["estimate"] == pytest.approx(1.0 / 6.0)
    assert row["predicted_sign"] == "negative"
    # RMST version: successes take 100 steps, failures count 250.
    (rmst_row,) = result["h1"]["growth"]["rmst"]
    assert rmst_row["estimate"] == pytest.approx(-150.0 / 6.0)
    assert rmst_row["predicted_sign"] == "positive"


# ----- H1-H3 on synthetic studies -----------------------------------------------------
def synthetic_study(n_snapshots=30, seed=0, with_live=True, extra_arms=()):
    rng = np.random.default_rng(seed)
    seeds = list(range(100000, 100000 + n_snapshots))
    invalid = {(seeds[0], 3, 1), (seeds[1], 2, 0)}
    perturbations = grid(seeds, invalid=invalid)
    rates = {
        (TEACHER, "paused"): 0.7,
        (STUDENT, "paused"): 0.3,
        (TEACHER, "live"): 0.5,
        (STUDENT, "live"): 0.3,
    }
    lists = []
    for (arm, timing), rate in rates.items():
        if timing == "live" and not with_live:
            continue
        latency = 0 if timing == "paused" else (5 if arm == TEACHER else 1)
        lists.append(
            trials_for(
                arm,
                timing,
                perturbations,
                lambda s, i, k, rate=rate: rng.random() < rate,
                latency,
            )
        )
    for arm, rate in extra_arms:
        lists.append(
            trials_for(
                arm, "paused", perturbations, lambda s, i, k: rng.random() < rate
            )
        )
    return perturbations, lists


def test_h1_and_h2_contrasts_have_the_predicted_structure():
    perturbations, lists = synthetic_study()
    payload = recovery_payload(perturbations, *lists)
    result = analyze(payload, n_resamples=500, bootstrap_seed=1)
    table = table_of(perturbations, *lists)
    h1 = result["h1"]
    assert [row["delta"] for row in h1["success_rate"]] == list(LEVELS)
    for index, row in enumerate(h1["success_rate"]):
        student = table.cell_mean(STUDENT, "paused", "success", [index])
        teacher = table.cell_mean(TEACHER, "paused", "success", [index])
        by_hand = student.total.sum() / student.count.sum() - (
            teacher.total.sum() / teacher.count.sum()
        )
        assert row["estimate"] == pytest.approx(by_hand)
        assert row["predicted_sign"] == "negative"
        assert row["simultaneous_percentiles"] == pytest.approx([0.625, 99.375])
        assert row["ci_simultaneous"][0] <= row["ci95"][0]
    # A 0.4 deficit with 30 snapshots is supported at the displaced levels.
    assert h1["success_rate"][3]["label"] == "supported"
    assert not h1["milestone_rule"]["rejected_pointwise"]
    assert all(row["predicted_sign"] == "positive" for row in h1["rmst"])
    assert h1["rmst"][3]["label"] == "supported"
    assert all(row["label"] is None for row in h1["cov_max"])  # descriptive only

    h2 = result["h2"]
    pooled = [1, 2, 3]
    sr = {
        key: table.cell_mean(key[0], key[1], "success", pooled) for key in table.cells
    }
    rate = {key: mean.total.sum() / mean.count.sum() for key, mean in sr.items()}
    delta_2 = (rate[(STUDENT, "live")] - rate[(TEACHER, "live")]) - (
        rate[(STUDENT, "paused")] - rate[(TEACHER, "paused")]
    )
    assert h2["primary"]["estimate"] == pytest.approx(delta_2)
    assert h2["primary"]["predicted_sign"] == "positive"
    assert h2["pooled_over"] == [10.0, 20.0, 40.0]
    # The instantaneous-student reference reduces to the teacher's own loss.
    assert h2["instantaneous_student_reference"]["estimate"] == pytest.approx(
        rate[(TEACHER, "paused")] - rate[(TEACHER, "live")]
    )
    assert h2["instantaneous_student_reference"]["label"] is None
    assert h2["pooled_paused_contrast"]["label"] == "supported"
    assert h2["deficit_wording_allowed"]
    assert len(h2["per_level"]) == len(LEVELS)
    # Measured latency steps travel with the trials: L = 5 gives a 13-step cycle
    # and plan indices 6..13; L = 1 a 9-step cycle and indices 2..9 (final Sec. 5).
    assert h2["live_condition"][TEACHER] == {
        "latency_steps": 5,
        "cycle_steps": 13,
        "executed_plan_indices": [6, 13],
    }
    assert h2["live_condition"][STUDENT] == {
        "latency_steps": 1,
        "cycle_steps": 9,
        "executed_plan_indices": [2, 9],
    }
    # Exclusions are reported per level, direction and reason.
    per_level = result["exclusions"]["per_level"]
    assert [level["n_checked"] for level in per_level] == [30, 120, 120, 120]
    assert [level["n_excluded"] for level in per_level] == [0, 0, 1, 1]
    assert per_level[3]["excluded_by_direction_and_reason"] == {
        "direction 1: penetration": 1
    }


def test_h2_is_not_evaluated_without_live_trials():
    perturbations, lists = synthetic_study(with_live=False)
    result = analyze(recovery_payload(perturbations, *lists), n_resamples=100)
    assert result["h2"] == {"status": "not_evaluated"}
    assert result["h1"]["status"] == "evaluated"


def test_h3_needs_every_step_count_and_pools_all_valid_trials():
    extra = [("T-H8", 0.8), ("T-H4", 0.75), ("T-E4", 0.6), ("T-1", 0.5)]
    perturbations, lists = synthetic_study(with_live=False, extra_arms=extra)
    result = analyze(recovery_payload(perturbations, *lists), n_resamples=500)
    h3 = result["h3"]
    table = table_of(perturbations, *lists)
    all_levels = range(len(LEVELS))
    by_arm = {row["num_steps"]: row for row in h3["heun"]}
    for n in (8, 4):
        arm = table.cell_mean(f"T-H{n}", "paused", "success", all_levels)
        student = table.cell_mean(STUDENT, "paused", "success", all_levels)
        expected = arm.total.sum() / arm.count.sum() - (
            student.total.sum() / student.count.sum()
        )
        assert by_arm[n]["estimate"] == pytest.approx(expected)
        assert by_arm[n]["label"] == "supported"
        # Pooled over all valid trials, the zero-displacement ones included.
        assert arm.count.sum() == len(table.valid_keys)
    assert by_arm[2]["label"] == "not_evaluated"
    assert h3["overall"] == "not_evaluated"  # T-H2 was not run
    euler = {row["arm"]: row for row in h3["euler"]}
    assert euler["T-E4"]["label"] in ("supported", "inconclusive")
    assert euler["T-E8"]["label"] == "not_evaluated"
    assert h3["one_evaluation"]["arm"] == "T-1"
    assert h3["one_evaluation"]["estimate"] is not None


def test_h3_conjunction():
    assert conjunction(["supported", "supported", "supported"]) == "supported"
    assert conjunction(["supported", "inconclusive", "supported"]) == "not_supported"
    assert (
        conjunction(["supported", "contradicted", "not_evaluated"]) == "not_supported"
    )
    assert conjunction(["supported", "not_evaluated", "supported"]) == "not_evaluated"


def test_unperturbed_test_seed_contrast_is_paired_by_seed():
    seeds = list(range(100000, 100020))

    def evaluation(successes):
        return {
            "episodes": [{"seed": s, "success": ok} for s, ok in zip(seeds, successes)]
        }

    student = [i % 4 == 0 for i in range(20)]  # 5 of 20
    better = [i % 4 == 0 or i % 2 == 1 for i in range(20)]  # 15 of 20
    result = unperturbed_seed_contrasts(
        {
            "S-1": evaluation(student),
            "T-H8": evaluation(better),
            "T-E8": evaluation(student),
        },
        n_resamples=1000,
        bootstrap_seed=0,
    )
    rows = {row["arm"]: row for row in result["contrasts"]}
    assert result["n_seeds"] == 20
    assert rows["T-H8"]["estimate"] == pytest.approx(0.5)
    assert rows["T-H8"]["label"] == "supported"
    assert rows["T-E8"]["estimate"] == 0.0 and rows["T-E8"]["ci95"] == [0.0, 0.0]
    assert (
        unperturbed_seed_contrasts({"T-H8": evaluation(better)}, 10, 0)["status"]
        == "not_evaluated"
    )
    with pytest.raises(ValueError, match="differ in seeds"):
        unperturbed_seed_contrasts(
            {
                "S-1": evaluation(student),
                "T-H8": {"episodes": [{"seed": 1, "success": True}]},
            },
            10,
            0,
        )


# ----- table integrity, merging, outputs ----------------------------------------------
def test_cells_must_hold_exactly_the_valid_trials():
    perturbations, lists = synthetic_study(n_snapshots=4)
    with pytest.raises(ValueError, match="are missing"):
        table_of(perturbations, lists[0][:-1])
    with pytest.raises(ValueError, match="Duplicate trial"):
        table_of(perturbations, lists[0] + lists[0][:1])
    table = table_of(perturbations, *lists)
    assert table.latency_steps(TEACHER, "live") == 5
    lists[2][0]["latency_steps"] = 4
    with pytest.raises(ValueError, match="mixes latency steps"):
        table_of(perturbations, *lists).latency_steps(TEACHER, "live")


def test_cell_statistics_follow_their_definitions():
    perturbations = grid([1, 2])
    success = lambda s, i, k: (s + k) % 2 == 0  # noqa: E731
    trials = trials_for(TEACHER, "paused", perturbations, success)
    result = analyze(recovery_payload(perturbations, trials), n_resamples=200)
    cells = {cell["delta"]: cell for cell in result["cells"]}
    cell = cells[40.0]
    assert cell["n_trials"] == 8 and cell["n_snapshots"] == 2 and cell["n_success"] == 4
    assert cell["success_rate"] == 0.5
    # RMST = mean(min(t_rec, S_max)): four successes at 100, four failures at 250.
    assert cell["rmst"] == pytest.approx((4 * 100 + 4 * 250) / 8)
    assert cell["median_t_rec_success"] == 100.0
    assert cell["mean_cov_max"] == pytest.approx((0.97 + 0.4) / 2)
    assert cell["mean_cov_final"] == pytest.approx((0.9 + 0.3) / 2)
    assert cells[0.0]["n_trials"] == 2
    assert result["bootstrap"]["cluster"] == "snapshot"
    assert result["bootstrap"]["n_clusters"] == 2


def test_merge_recovery_requires_one_study(tmp_path):
    perturbations, lists = synthetic_study(n_snapshots=6)
    first = recovery_payload(perturbations, lists[0], lists[1])
    second = recovery_payload(perturbations, lists[2], lists[3])
    merged = merge_recovery([first, second])
    assert len(merged["trials"]) == sum(len(trial_list) for trial_list in lists)
    result = analyze(merged, n_resamples=200)
    assert result["h2"]["status"] == "evaluated"
    other_snapshots = dict(second, snapshots={"sha256": "other"})
    with pytest.raises(ValueError, match="snapshots.sha256"):
        merge_recovery([first, other_snapshots])
    changed = json.loads(json.dumps(second))
    changed["config"]["recovery"]["study_seed"] = 9
    with pytest.raises(ValueError, match="study_seed"):
        merge_recovery([first, changed])
    # The analysis reads its bootstrap size and seed from the merged record, so
    # files that disagree on either are refused instead of the first one winning.
    for key, value in (("bootstrap_samples", 10000), ("bootstrap_seed", 1)):
        changed = json.loads(json.dumps(second))
        assert changed["config"]["recovery"][key] != value
        changed["config"]["recovery"][key] = value
        for files in ([first, changed], [changed, first]):
            with pytest.raises(ValueError, match=rf"config\.recovery\.{key}"):
                merge_recovery(files)
    changed = json.loads(json.dumps(second))
    changed["perturbations"][3]["valid"] = False
    with pytest.raises(ValueError, match="perturbations"):
        merge_recovery([first, changed])
    with pytest.raises(ValueError):
        merge_recovery([])

    # Written outputs: the JSON and the LaTeX fragments the report inputs.
    result["latency"] = {
        "arms": {
            TEACHER: {
                "nfe": 35,
                "median_s": 0.41,
                "p95_s": 0.45,
                "latency_steps": 5,
                "rounding_slack_s": 0.09,
            }
        }
    }
    write_analysis(tmp_path, result)
    stored = json.loads((tmp_path / "analysis.json").read_text())
    assert stored["h1"]["status"] == "evaluated"
    for name in (
        "recovery_cells.tex",
        "recovery_contrasts.tex",
        "recovery_h1_simultaneous.tex",
        "recovery_exclusions.tex",
        "latency.tex",
    ):
        text = (tmp_path / name).read_text()
        assert text.startswith("\\begin{tabular}") and "\\bottomrule" in text
    contrasts = (tmp_path / "recovery_contrasts.tex").read_text()
    assert "$\\Delta_2$ (measured $L$)" in contrasts and "$\\Gamma_1(40)$" in contrasts
    assert "not evaluated" in contrasts  # H3 arms that were not run


def test_action_gap_means_are_clustered_by_snapshot(tmp_path):
    cfg = Config()
    cfg.recovery.levels = (0.0, 10.0)
    seeds = [1, 2, 3]
    perturbations = grid(seeds, cfg.recovery.levels)
    gaps = []
    for p in perturbations:
        for draw in range(2):
            gaps.append(
                {
                    "seed": p["seed"],
                    "level_index": p["level_index"],
                    "delta": p["delta"],
                    "direction": p["direction"],
                    "draw": draw,
                    "gap_student_teacher": float(p["seed"]) + p["delta"],
                    "gap_one_eval_teacher": 2.0,
                    "gap_teacher_teacher": float(draw),
                }
            )
    payload = {"config": to_dict(cfg), "perturbations": perturbations, "gaps": gaps}
    result = action_gap_analysis(payload, n_resamples=500, bootstrap_seed=0)
    rows = {row["delta"]: row for row in result["per_level"]}
    assert result["n_snapshots"] == 3 and result["unit"] == "pixels"
    assert rows[0.0]["n_draws"] == 3 * 2 and rows[10.0]["n_draws"] == 3 * 4 * 2
    assert rows[10.0]["gap_student_teacher"]["estimate"] == pytest.approx(12.0)
    low, high = rows[10.0]["gap_student_teacher"]["ci95"]
    assert 11.0 <= low < 12.0 < high <= 13.0  # only the snapshot effect varies
    assert rows[10.0]["gap_one_eval_teacher"]["ci95"] == [2.0, 2.0]
    assert rows[0.0]["gap_teacher_teacher"]["estimate"] == pytest.approx(0.5)
    assert rows[0.0]["gap_teacher_teacher"]["ci95"] == [0.5, 0.5]


# ----- stage-4 review regressions ----------------------------------------------------
def three_recovery_files(live_student: str):
    """Teacher-only file, student "A" paused, student ``live_student`` live."""
    perturbations, lists = synthetic_study(n_snapshots=6)
    teacher_paused, student_paused, teacher_live, student_live = lists
    teacher_only = recovery_payload(perturbations, teacher_paused, teacher_live)
    teacher_only["student_checkpoint"] = None
    teacher_only["train_seeds"] = {"teacher": 42}
    paused = recovery_payload(perturbations, student_paused)
    paused["student_checkpoint"] = {"sha256": "A", "path": "a.pt"}
    paused["train_seeds"] = {"teacher": 42, "student": 7}
    live = recovery_payload(perturbations, student_live)
    live["student_checkpoint"] = {"sha256": live_student, "path": "live.pt"}
    live["train_seeds"] = {"teacher": 42, "student": 7}
    return [teacher_only, paused, live]


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_merge_rejects_two_students_in_every_file_order(order):
    files = three_recovery_files(live_student="B")
    with pytest.raises(ValueError, match=r"student_checkpoint\.sha256"):
        merge_recovery([files[i] for i in order])


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_merge_carries_the_student_identity_in_every_file_order(order):
    files = three_recovery_files(live_student="A")
    merged = merge_recovery([files[i] for i in order])
    assert merged["student_checkpoint"]["sha256"] == "A"
    assert merged["train_seeds"] == {"teacher": 42, "student": 7}
    result = analyze(merged, n_resamples=50)
    assert result["h2"]["status"] == "evaluated"
    assert result["train_seeds"] == {"teacher": 42, "student": 7}


def test_merge_rejects_conflicting_training_seeds():
    files = three_recovery_files(live_student="A")
    files[2]["train_seeds"] = {"teacher": 42, "student": 8}
    with pytest.raises(ValueError, match=r"train_seeds\.student"):
        merge_recovery(files)
    files = three_recovery_files(live_student="A")
    files[0]["train_seeds"] = {"teacher": 41}
    with pytest.raises(ValueError, match=r"train_seeds\.teacher"):
        merge_recovery(files)


@pytest.mark.parametrize(
    "stale_rule, teacher_slice, student_slice",
    [("skip", [6, 13], [2, 9]), ("replay", [1, 8], [1, 8])],
)
def test_h2_reports_the_slice_executed_under_the_study_stale_rule(
    stale_rule, teacher_slice, student_slice
):
    # Teacher L = 5, student L = 1, T_o = 2, T_a = 8 (final Alg. 7, line 8): skip
    # executes plan entries T_o - 1 + L onwards, replay the original slice 1..8.
    perturbations, lists = synthetic_study(n_snapshots=6)
    payload = recovery_payload(perturbations, *lists)
    payload["stale_rule"] = stale_rule
    result = analyze(payload, n_resamples=50)
    live = result["h2"]["live_condition"]
    assert live[TEACHER]["executed_plan_indices"] == teacher_slice
    assert live[STUDENT]["executed_plan_indices"] == student_slice
    # The cycle length L + T_a does not depend on the rule.
    assert live[TEACHER]["cycle_steps"] == 13 and live[STUDENT]["cycle_steps"] == 9
    assert result["stale_rule"] == stale_rule == result["h2"]["stale_rule"]
