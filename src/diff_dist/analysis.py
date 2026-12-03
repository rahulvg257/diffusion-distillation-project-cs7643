"""Analysis of the recovery study (final Sec. 7): per-cell statistics, the
snapshot-cluster paired bootstrap (final Alg. 13) and the decision rules for
hypotheses H1-H3.

Every contrast is evaluated on the same bootstrap resamples of whole snapshots,
so the four directions of a snapshot and all arms that share its state,
perturbation and noise are never separated. Each contrast with a predicted sign
receives one of three labels from its 95% percentile interval: *supported*,
*contradicted* or *inconclusive* (an inconclusive interval is not evidence of
equivalence).

CLI: ``python -m diff_dist.analysis --recovery RECOVERY_JSON [RECOVERY_JSON ...]
[--action-gap ACTION_GAP_JSON] [--latency LATENCY_JSON]
[--test-eval ARM=EVAL_JSON ...] --output-dir DIR``. Writes ``analysis.json`` and
the LaTeX table fragments the report ``\\input``s.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from diff_dist.checkpoint import git_hash
from diff_dist.config import ARM_STUDENT, ARM_TEACHER_REFERENCE
from diff_dist.logging_utils import setup_logging
from diff_dist.recovery import TIMING_LIVE, TIMING_PAUSED
from diff_dist.rollout import executed_slice_start

logger = logging.getLogger(__name__)

ANALYSIS_JSON_NAME = "analysis.json"
# Two-sided 95% percentile interval: 2.5% in each tail (final Alg. 13, line 4).
TAIL_PROBABILITY = 0.025
LABEL_SUPPORTED = "supported"
LABEL_CONTRADICTED = "contradicted"
LABEL_INCONCLUSIVE = "inconclusive"
LABEL_NOT_EVALUATED = "not_evaluated"
PREDICTED_POSITIVE = "positive"
PREDICTED_NEGATIVE = "negative"
# Outcomes of a trial used by the contrasts (final Sec. 7, per-cell statistics).
OUTCOME_SUCCESS = "success"
OUTCOME_RMST = "rmst"
OUTCOME_COV_MAX = "cov_max"
OUTCOME_COV_FINAL = "cov_final"
# H3 as the milestone report states it: Heun step counts of the reduced teacher.
H3_STEP_COUNTS = (8, 4, 2)
H3_EULER_ARMS = ("T-E8", "T-E4", "T-E2")
H3_ONE_EVALUATION_ARM = "T-1"
GAP_KEYS = ("gap_student_teacher", "gap_one_eval_teacher", "gap_teacher_teacher")
# Study settings that must agree between recovery files that are merged.
# Study settings that must agree between recovery files that are merged, and
# the bootstrap settings the analysis reads from the merged record.
MERGE_CONFIG_KEYS = (
    "levels",
    "rotation",
    "max_steps",
    "study_seed",
    "snapshot_step",
    "bootstrap_samples",
    "bootstrap_seed",
)

TrialKey = tuple[int, int, int]  # (snapshot seed, level index, direction)


def percentile_bounds(family_size: int = 1) -> tuple[float, float]:
    """Percentiles ``[100 * 0.025 / m, 100 * (1 - 0.025 / m)]`` of an interval.

    ``m = 1`` is the pointwise 95% interval; ``m > 1`` the Bonferroni
    simultaneous interval for a family of ``m`` contrasts (final Alg. 13 text).
    """
    if family_size < 1:
        raise ValueError(f"family_size must be >= 1, got {family_size}")
    tail = TAIL_PROBABILITY / family_size
    return 100.0 * tail, 100.0 * (1.0 - tail)


def three_way_label(lower: float, upper: float, predicted_sign: str) -> str:
    """Label of an interval against a predicted sign (final Sec. 7).

    *supported*: the interval lies entirely on the predicted side of zero;
    *contradicted*: entirely on the other side; *inconclusive*: it contains
    zero (an end point equal to zero counts as containing it).
    """
    if predicted_sign not in (PREDICTED_POSITIVE, PREDICTED_NEGATIVE):
        raise ValueError(f"Unknown predicted sign '{predicted_sign}'")
    if lower > upper:
        raise ValueError(f"Interval [{lower}, {upper}] is not ordered")
    if lower > 0:
        return (
            LABEL_SUPPORTED
            if predicted_sign == PREDICTED_POSITIVE
            else LABEL_CONTRADICTED
        )
    if upper < 0:
        return (
            LABEL_SUPPORTED
            if predicted_sign == PREDICTED_NEGATIVE
            else LABEL_CONTRADICTED
        )
    return LABEL_INCONCLUSIVE


def bootstrap_counts(
    n_clusters: int, n_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """Multiplicities of every cluster in ``n_resamples`` bootstrap resamples.

    Each resample draws ``n_clusters`` clusters with replacement (final Alg. 13,
    line 2); row ``b`` holds how often each cluster was drawn, shape
    ``(n_resamples, n_clusters)``.
    """
    drawn = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    offsets = n_clusters * np.arange(n_resamples)[:, None]
    flat = np.bincount((drawn + offsets).ravel(), minlength=n_resamples * n_clusters)
    return flat.reshape(n_resamples, n_clusters)


@dataclass
class ClusterMean:
    """Mean of a trial outcome over a set of trials, organised by cluster.

    ``total[c]`` is the sum of the outcome over cluster ``c``'s trials in the set
    and ``count[c]`` their number, so the mean over a multiset of clusters with
    multiplicities ``w`` is ``(w . total) / (w . count)``.
    """

    total: np.ndarray
    count: np.ndarray

    def evaluate(self, weights: np.ndarray) -> np.ndarray:
        """Mean for multiplicities ``weights`` of shape ``(..., n_clusters)``."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return (weights @ self.total) / (weights @ self.count)


@dataclass
class Statistic:
    """Linear combination ``sum_i c_i mean_i`` of cluster means: a contrast."""

    terms: list[tuple[float, ClusterMean]]

    def evaluate(self, weights: np.ndarray) -> np.ndarray:
        return sum(
            coefficient * mean.evaluate(weights) for coefficient, mean in self.terms
        )


def cluster_bootstrap(
    statistic: Statistic,
    counts: np.ndarray,
    predicted_sign: str | None = None,
    family_size: int | None = None,
) -> dict[str, Any]:
    """``ClusterPairedBootstrap`` (final Alg. 13) of one statistic.

    ``counts`` are the shared resample multiplicities of
    :func:`bootstrap_counts`; every term of the statistic is evaluated on the
    same resample. Returns the point estimate on all clusters, the pointwise 95%
    percentile interval, the three-way label if a sign is predicted and, for
    ``family_size = m > 1``, the Bonferroni simultaneous interval and its label.
    Resamples on which the statistic is undefined (no trial of some term was
    drawn) are excluded from the percentiles and counted.
    """
    n_clusters = counts.shape[1]
    estimate = float(statistic.evaluate(np.ones(n_clusters)))
    if not np.isfinite(estimate):
        return {
            "estimate": None,
            "ci95": None,
            "predicted_sign": predicted_sign,
            "label": LABEL_NOT_EVALUATED,
            "reason": "no valid trial enters the statistic",
        }
    samples = statistic.evaluate(counts.astype(np.float64))
    defined = np.isfinite(samples)
    if not defined.any():
        raise ValueError("The statistic is undefined on every bootstrap resample")
    samples = samples[defined]
    lower, upper = (float(v) for v in np.percentile(samples, percentile_bounds()))
    result: dict[str, Any] = {
        "estimate": estimate,
        "ci95": [lower, upper],
        "interval_kind": "pointwise",
        "n_resamples": int(counts.shape[0]),
        "n_undefined_resamples": int((~defined).sum()),
        "predicted_sign": predicted_sign,
        "label": (
            None
            if predicted_sign is None
            else three_way_label(lower, upper, predicted_sign)
        ),
    }
    if family_size is not None and family_size > 1:
        bounds = percentile_bounds(family_size)
        sim_lower, sim_upper = (float(v) for v in np.percentile(samples, bounds))
        result["ci_simultaneous"] = [sim_lower, sim_upper]
        result["simultaneous_percentiles"] = list(bounds)
        result["family_size"] = family_size
        result["label_simultaneous"] = (
            None
            if predicted_sign is None
            else three_way_label(sim_lower, sim_upper, predicted_sign)
        )
    return result


def contains_zero(interval: Sequence[float]) -> bool:
    return interval[0] <= 0.0 <= interval[1]


class TrialTable:
    """Trials of a recovery study indexed by cell and by snapshot cluster.

    A *cell* is an (arm, timing) pair; a trial is keyed by
    (snapshot seed, level index, direction). The clusters are all snapshots of
    the study. Validity is a property of the perturbation, so every cell must
    hold exactly the valid trial keys; a partial cell is an error.
    """

    def __init__(
        self,
        trials: Sequence[dict[str, Any]],
        perturbations: Sequence[dict[str, Any]],
        levels: Sequence[float],
        max_steps: int,
    ) -> None:
        self.levels = [float(level) for level in levels]
        self.max_steps = max_steps
        self.seeds = sorted({p["seed"] for p in perturbations})
        self.cluster_index = {seed: i for i, seed in enumerate(self.seeds)}
        self.valid_keys: set[TrialKey] = {
            (p["seed"], p["level_index"], p["direction"])
            for p in perturbations
            if p["valid"]
        }
        self.cells: dict[tuple[str, str], dict[TrialKey, dict[str, Any]]] = {}
        for trial in trials:
            cell = self.cells.setdefault((trial["arm"], trial["timing"]), {})
            key = (trial["seed"], trial["level_index"], trial["direction"])
            if key in cell:
                raise ValueError(
                    f"Duplicate trial {key} in cell {(trial['arm'], trial['timing'])}"
                )
            cell[key] = trial
        for name, cell in self.cells.items():
            if set(cell) != self.valid_keys:
                raise ValueError(
                    f"Cell {name} holds {len(cell)} trials but the study has "
                    f"{len(self.valid_keys)} valid perturbations; "
                    f"{len(self.valid_keys - set(cell))} are missing and "
                    f"{len(set(cell) - self.valid_keys)} are unexpected"
                )

    @property
    def n_clusters(self) -> int:
        return len(self.seeds)

    def has_cell(self, arm: str, timing: str) -> bool:
        return (arm, timing) in self.cells

    def level_index(self, delta: float) -> int:
        if delta not in self.levels:
            raise ValueError(f"Displacement {delta} is not a level of {self.levels}")
        return self.levels.index(delta)

    def positive_levels(self) -> list[int]:
        """Indices of the displacement levels ``delta > 0``."""
        return [i for i, level in enumerate(self.levels) if level > 0]

    def outcome(self, trial: dict[str, Any], outcome: str) -> float:
        """Value of ``outcome`` for one trial.

        ``rmst`` is ``min(t_rec, S_max)``: failures are counted at the limit.
        """
        if outcome == OUTCOME_SUCCESS:
            return float(trial["success"])
        if outcome == OUTCOME_RMST:
            return float(min(trial["t_rec"], self.max_steps))
        if outcome in (OUTCOME_COV_MAX, OUTCOME_COV_FINAL):
            return float(trial[outcome])
        raise ValueError(f"Unknown outcome '{outcome}'")

    def keys_at(self, level_indices: Iterable[int]) -> list[TrialKey]:
        wanted = set(level_indices)
        return sorted(key for key in self.valid_keys if key[1] in wanted)

    def cell_mean(
        self, arm: str, timing: str, outcome: str, level_indices: Iterable[int]
    ) -> ClusterMean:
        """Mean of ``outcome`` over the valid trials of the given levels."""
        cell = self.cells[(arm, timing)]
        total = np.zeros(self.n_clusters)
        count = np.zeros(self.n_clusters)
        for key in self.keys_at(level_indices):
            cluster = self.cluster_index[key[0]]
            total[cluster] += self.outcome(cell[key], outcome)
            count[cluster] += 1.0
        return ClusterMean(total=total, count=count)

    def growth_mean(
        self,
        arm: str,
        reference_arm: str,
        timing: str,
        outcome: str,
        level_index: int,
        baseline_index: int,
    ) -> ClusterMean:
        """The growth contrast of final Sec. 7 (``Gamma_1``) as one cluster mean.

        Mean over the valid (snapshot, direction) pairs of the level of
        ``[Y_arm - Y_ref](s, delta, k) - [Y_arm - Y_ref](s, 0, 0)``: each
        displaced trial is paired with the zero-displacement trial of the same
        snapshot, so only pairs valid at this level enter and a snapshot's
        baseline is repeated once per valid direction.
        """
        cell = self.cells[(arm, timing)]
        reference = self.cells[(reference_arm, timing)]
        total = np.zeros(self.n_clusters)
        count = np.zeros(self.n_clusters)
        for key in self.keys_at([level_index]):
            baseline_key = (key[0], baseline_index, 0)
            if baseline_key not in self.valid_keys:
                raise ValueError(
                    f"Snapshot {key[0]} has no zero-displacement trial to pair with"
                )
            displaced = self.outcome(cell[key], outcome) - self.outcome(
                reference[key], outcome
            )
            baseline = self.outcome(cell[baseline_key], outcome) - self.outcome(
                reference[baseline_key], outcome
            )
            cluster = self.cluster_index[key[0]]
            total[cluster] += displaced - baseline
            count[cluster] += 1.0
        return ClusterMean(total=total, count=count)

    def latency_steps(self, arm: str, timing: str) -> int:
        """The single latency ``L`` used by every trial of a cell."""
        values = {
            trial["latency_steps"] for trial in self.cells[(arm, timing)].values()
        }
        if len(values) != 1:
            raise ValueError(f"Cell {(arm, timing)} mixes latency steps {values}")
        return values.pop()


def difference(mean_a: ClusterMean, mean_b: ClusterMean) -> Statistic:
    """The contrast ``mean_a - mean_b``."""
    return Statistic([(1.0, mean_a), (-1.0, mean_b)])


def merge_recovery(payloads: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Merge ``recovery.json`` files of one study run arm by arm.

    The files must share the snapshots, the teacher checkpoint, the study
    settings, the stale rule and identical perturbation records; an arm may
    appear in several files only with disjoint timing conditions. Every contrast
    is conditional on one teacher-student pair (final Sec. 7), so all files that
    name a student checkpoint must name the same one and all recorded training
    seeds must agree, whatever the order of the files. The merged record carries
    that student checkpoint and the union of the training seeds even when the
    first file holds teacher arms only.
    """
    if not payloads:
        raise ValueError("No recovery file to analyse")
    first = payloads[0]
    problems: list[str] = []
    student_records = [
        payload["student_checkpoint"]
        for payload in payloads
        if payload["student_checkpoint"] is not None
    ]
    if len({record["sha256"] for record in student_records}) > 1:
        problems.append("student_checkpoint.sha256")
    train_seeds: dict[str, int] = {}
    for payload in payloads:
        for role, seed in payload["train_seeds"].items():
            if train_seeds.setdefault(role, seed) != seed:
                problems.append(f"train_seeds.{role}")

    def perturbation_map(payload: dict[str, Any]) -> dict[TrialKey, dict[str, Any]]:
        return {
            (p["seed"], p["level_index"], p["direction"]): p
            for p in payload["perturbations"]
        }

    for other in payloads[1:]:
        if other["snapshots"]["sha256"] != first["snapshots"]["sha256"]:
            problems.append("snapshots.sha256")
        if (
            other["teacher_checkpoint"]["sha256"]
            != first["teacher_checkpoint"]["sha256"]
        ):
            problems.append("teacher_checkpoint.sha256")
        if other["stale_rule"] != first["stale_rule"]:
            problems.append("stale_rule")
        for key in MERGE_CONFIG_KEYS:
            if other["config"]["recovery"][key] != first["config"]["recovery"][key]:
                problems.append(f"config.recovery.{key}")
        if perturbation_map(other) != perturbation_map(first):
            problems.append("perturbations")
    if problems:
        raise ValueError(f"Recovery files disagree on {list(dict.fromkeys(problems))}")
    merged = dict(first)
    merged["student_checkpoint"] = student_records[0] if student_records else None
    merged["train_seeds"] = train_seeds
    merged["trials"] = [trial for payload in payloads for trial in payload["trials"]]
    merged["arms"] = [arm for payload in payloads for arm in payload["arms"]]
    return merged


def cell_statistics(table: TrialTable, counts: np.ndarray) -> list[dict[str, Any]]:
    """Per-cell statistics for each (arm, timing, level) (final Sec. 7)."""
    rows = []
    for arm, timing in sorted(table.cells):
        cell = table.cells[(arm, timing)]
        for level_index, delta in enumerate(table.levels):
            keys = table.keys_at([level_index])
            if not keys:
                rows.append(
                    {"arm": arm, "timing": timing, "delta": delta, "n_trials": 0}
                )
                continue
            trials = [cell[key] for key in keys]
            success_times = [t["t_rec"] for t in trials if t["success"]]
            success = cluster_bootstrap(
                Statistic(
                    [
                        (
                            1.0,
                            table.cell_mean(
                                arm, timing, OUTCOME_SUCCESS, [level_index]
                            ),
                        )
                    ]
                ),
                counts,
            )
            rmst = cluster_bootstrap(
                Statistic(
                    [(1.0, table.cell_mean(arm, timing, OUTCOME_RMST, [level_index]))]
                ),
                counts,
            )
            rows.append(
                {
                    "arm": arm,
                    "timing": timing,
                    "delta": delta,
                    "latency_steps": table.latency_steps(arm, timing),
                    "n_trials": len(trials),
                    "n_snapshots": len({key[0] for key in keys}),
                    "n_success": int(sum(t["success"] for t in trials)),
                    "success_rate": success["estimate"],
                    "success_rate_ci95": success["ci95"],
                    "rmst": rmst["estimate"],
                    "rmst_ci95": rmst["ci95"],
                    "median_t_rec_success": (
                        float(np.median(success_times)) if success_times else None
                    ),
                    "mean_cov_max": float(np.mean([t["cov_max"] for t in trials])),
                    "mean_cov_final": float(np.mean([t["cov_final"] for t in trials])),
                }
            )
    return rows


def exclusion_summary(
    perturbations: Sequence[dict[str, Any]], levels: Sequence[float]
) -> dict[str, Any]:
    """Checked, valid and excluded perturbations per level, direction and reason."""
    per_level = []
    for level_index, delta in enumerate(levels):
        at_level = [p for p in perturbations if p["level_index"] == level_index]
        excluded: dict[str, int] = {}
        for p in at_level:
            if p["valid"]:
                continue
            reason = "+".join(p["failed_conditions"])
            name = f"direction {p['direction']}: {reason}"
            excluded[name] = excluded.get(name, 0) + 1
        per_level.append(
            {
                "delta": float(delta),
                "n_checked": len(at_level),
                "n_valid": sum(p["valid"] for p in at_level),
                "n_excluded": sum(not p["valid"] for p in at_level),
                "excluded_by_direction_and_reason": excluded,
            }
        )
    return {"per_level": per_level}


def milestone_rule(success_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The milestone report's operational rule for H1 and its simultaneous check.

    Verbatim rule: H1 is *rejected* if the pointwise 95% interval of
    ``Delta_1(delta)`` contains zero at every ``delta``. Because that rule passes
    if any one interval excludes zero, the same check is repeated with the
    Bonferroni simultaneous intervals; if the two disagree the evidence is weak.
    "Not rejected" is not support: support is given only by the three-way labels.
    """
    evaluated = [row for row in success_rows if row["estimate"] is not None]
    rejected_pointwise = all(contains_zero(row["ci95"]) for row in evaluated)
    rejected_simultaneous = all(
        contains_zero(row.get("ci_simultaneous", row["ci95"])) for row in evaluated
    )
    return {
        "n_levels_evaluated": len(evaluated),
        "rejected_pointwise": rejected_pointwise,
        "rejected_simultaneous": rejected_simultaneous,
        "rules_agree": rejected_pointwise == rejected_simultaneous,
    }


def h1_analysis(table: TrialTable, counts: np.ndarray) -> dict[str, Any]:
    """H1 (final Sec. 7): student versus 18-step teacher with physics paused."""
    student, teacher, timing = ARM_STUDENT, ARM_TEACHER_REFERENCE, TIMING_PAUSED
    if not (table.has_cell(student, timing) and table.has_cell(teacher, timing)):
        return {"status": LABEL_NOT_EVALUATED}

    def level_contrast(outcome: str, level_index: int, **kwargs: Any) -> dict[str, Any]:
        statistic = difference(
            table.cell_mean(student, timing, outcome, [level_index]),
            table.cell_mean(teacher, timing, outcome, [level_index]),
        )
        return {
            "delta": table.levels[level_index],
            **cluster_bootstrap(statistic, counts, **kwargs),
        }

    n_levels = len(table.levels)
    success = [
        level_contrast(
            OUTCOME_SUCCESS,
            i,
            predicted_sign=PREDICTED_NEGATIVE,
            family_size=n_levels,
        )
        for i in range(n_levels)
    ]
    result: dict[str, Any] = {
        "status": "evaluated",
        "success_rate": success,
        "milestone_rule": milestone_rule(success),
        "rmst": [
            level_contrast(OUTCOME_RMST, i, predicted_sign=PREDICTED_POSITIVE)
            for i in range(n_levels)
        ],
        "cov_max": [level_contrast(OUTCOME_COV_MAX, i) for i in range(n_levels)],
        "cov_final": [level_contrast(OUTCOME_COV_FINAL, i) for i in range(n_levels)],
    }
    if 0.0 not in table.levels:
        result["growth"] = {
            "status": LABEL_NOT_EVALUATED,
            "reason": "the study has no zero-displacement level",
        }
        return result
    baseline = table.level_index(0.0)
    largest = max(table.positive_levels(), key=lambda i: table.levels[i], default=None)
    growth: dict[str, Any] = {"status": "evaluated"}
    for outcome, sign in (
        (OUTCOME_SUCCESS, PREDICTED_NEGATIVE),
        (OUTCOME_RMST, PREDICTED_POSITIVE),
    ):
        rows = []
        for level_index in table.positive_levels():
            mean = table.growth_mean(
                student, teacher, timing, outcome, level_index, baseline
            )
            rows.append(
                {
                    "delta": table.levels[level_index],
                    "is_growth_contrast": level_index == largest,
                    "n_pairs": int(mean.count.sum()),
                    **cluster_bootstrap(
                        Statistic([(1.0, mean)]), counts, predicted_sign=sign
                    ),
                }
            )
        growth[outcome] = rows
    result["growth"] = growth
    return result


def h2_analysis(
    table: TrialTable,
    counts: np.ndarray,
    action_horizon: int,
    obs_horizon: int,
    stale_rule: str,
) -> dict[str, Any]:
    """H2 (final Sec. 7): does live physics reduce the student's deficit?

    ``stale_rule`` is the rule the live trials ran with (final Alg. 7); the
    reported executed plan indices follow it: ``skip`` executes entries
    ``T_o - 1 + L`` onwards, ``replay`` the original slice from ``T_o - 1``.
    """
    student, teacher = ARM_STUDENT, ARM_TEACHER_REFERENCE
    needed = [(a, t) for a in (student, teacher) for t in (TIMING_PAUSED, TIMING_LIVE)]
    if not all(table.has_cell(arm, timing) for arm, timing in needed):
        return {"status": LABEL_NOT_EVALUATED}

    def success(arm: str, timing: str, level_indices: Iterable[int]) -> ClusterMean:
        return table.cell_mean(arm, timing, OUTCOME_SUCCESS, level_indices)

    def delta_2(level_indices: list[int], student_live_timing: str) -> Statistic:
        return Statistic(
            [
                (1.0, success(student, student_live_timing, level_indices)),
                (-1.0, success(teacher, TIMING_LIVE, level_indices)),
                (-1.0, success(student, TIMING_PAUSED, level_indices)),
                (1.0, success(teacher, TIMING_PAUSED, level_indices)),
            ]
        )

    pooled = table.positive_levels()
    paused_contrast = cluster_bootstrap(
        difference(
            success(student, TIMING_PAUSED, pooled),
            success(teacher, TIMING_PAUSED, pooled),
        ),
        counts,
        predicted_sign=PREDICTED_NEGATIVE,
    )
    latency = {arm: table.latency_steps(arm, TIMING_LIVE) for arm in (student, teacher)}
    slice_start = {
        arm: executed_slice_start(obs_horizon, steps, stale_rule)
        for arm, steps in latency.items()
    }
    return {
        "status": "evaluated",
        "stale_rule": stale_rule,
        "pooled_over": [table.levels[i] for i in pooled],
        "primary": cluster_bootstrap(
            delta_2(pooled, TIMING_LIVE), counts, predicted_sign=PREDICTED_POSITIVE
        ),
        "pooled_paused_contrast": paused_contrast,
        # "Reducing the student's deficit" may be said only if the pooled paused
        # contrast is itself supported as negative.
        "deficit_wording_allowed": paused_contrast["label"] == LABEL_SUPPORTED,
        "per_level": [
            {
                "delta": table.levels[i],
                **cluster_bootstrap(
                    delta_2([i], TIMING_LIVE), counts, predicted_sign=PREDICTED_POSITIVE
                ),
            }
            for i in range(len(table.levels))
        ],
        # Reference, not a bound: an instantaneous student (L = 0), whose live
        # trials are its paused trials; reduces to the teacher's own loss.
        "instantaneous_student_reference": cluster_bootstrap(
            delta_2(pooled, TIMING_PAUSED), counts
        ),
        "live_condition": {
            arm: {
                "latency_steps": steps,
                "cycle_steps": steps + action_horizon,
                "executed_plan_indices": [
                    slice_start[arm],
                    slice_start[arm] + action_horizon - 1,
                ],
            }
            for arm, steps in latency.items()
        },
    }


def h3_contrast(table: TrialTable, counts: np.ndarray, arm: str) -> dict[str, Any]:
    """``Delta_3 = SR^p_arm - SR^p_student`` pooled over all valid trials."""
    if not (
        table.has_cell(arm, TIMING_PAUSED)
        and table.has_cell(ARM_STUDENT, TIMING_PAUSED)
    ):
        return {"arm": arm, "estimate": None, "label": LABEL_NOT_EVALUATED}
    all_levels = range(len(table.levels))
    statistic = difference(
        table.cell_mean(arm, TIMING_PAUSED, OUTCOME_SUCCESS, all_levels),
        table.cell_mean(ARM_STUDENT, TIMING_PAUSED, OUTCOME_SUCCESS, all_levels),
    )
    return {
        "arm": arm,
        **cluster_bootstrap(statistic, counts, predicted_sign=PREDICTED_POSITIVE),
    }


def conjunction(labels: Sequence[str]) -> str:
    """Overall H3 label: supported only if supported at every step count.

    A step count that is evaluated and not supported already defeats the
    conjunction; otherwise a step count that was not run leaves it not evaluated.
    """
    evaluated = [label for label in labels if label != LABEL_NOT_EVALUATED]
    if any(label != LABEL_SUPPORTED for label in evaluated):
        return "not_supported"
    if len(evaluated) < len(labels):
        return LABEL_NOT_EVALUATED
    return LABEL_SUPPORTED


def h3_analysis(table: TrialTable, counts: np.ndarray) -> dict[str, Any]:
    """H3 (final Sec. 7): reduced-step teachers versus the student, paused."""
    heun = [
        {"num_steps": n, **h3_contrast(table, counts, f"T-H{n}")}
        for n in H3_STEP_COUNTS
    ]
    return {
        "heun": heun,
        "overall": conjunction([row["label"] for row in heun]),
        "euler": [h3_contrast(table, counts, arm) for arm in H3_EULER_ARMS],
        "one_evaluation": h3_contrast(table, counts, H3_ONE_EVALUATION_ARM),
    }


def unperturbed_seed_contrasts(
    evals: dict[str, dict[str, Any]], n_resamples: int, bootstrap_seed: int
) -> dict[str, Any]:
    """``Delta_3`` on the unperturbed test seeds: ``SR_arm - SR_student`` per arm.

    ``evals`` maps arm names to ``eval.json`` payloads of M-Alg. 8 on one seed
    set. Episodes are paired by seed; the bootstrap is the per-episode one
    (final Alg. 13 with one trial per cluster).
    """
    if ARM_STUDENT not in evals:
        return {"status": LABEL_NOT_EVALUATED, "reason": "no student evaluation"}

    def successes(payload: dict[str, Any]) -> dict[int, float]:
        return {ep["seed"]: float(ep["success"]) for ep in payload["episodes"]}

    student = successes(evals[ARM_STUDENT])
    seeds = sorted(student)
    counts = bootstrap_counts(
        len(seeds), n_resamples, np.random.default_rng(bootstrap_seed)
    )
    ones = np.ones(len(seeds))
    student_mean = ClusterMean(np.array([student[s] for s in seeds]), ones)
    rows = []
    for arm in sorted(evals):
        if arm == ARM_STUDENT:
            continue
        other = successes(evals[arm])
        if sorted(other) != seeds:
            raise ValueError(
                f"Test evaluations of {arm} and the student differ in seeds"
            )
        other_mean = ClusterMean(np.array([other[s] for s in seeds]), ones)
        rows.append(
            {
                "arm": arm,
                **cluster_bootstrap(
                    difference(other_mean, student_mean),
                    counts,
                    predicted_sign=PREDICTED_POSITIVE,
                ),
            }
        )
    return {"status": "evaluated", "n_seeds": len(seeds), "contrasts": rows}


def action_gap_analysis(
    payload: dict[str, Any], n_resamples: int, bootstrap_seed: int
) -> dict[str, Any]:
    """Mean of each action gap per displacement level with cluster intervals.

    Final Alg. 12, line 6: clusters are snapshots, so the ``K`` draws and the
    four directions of a snapshot stay together.
    """
    levels = payload["config"]["recovery"]["levels"]
    seeds = sorted({p["seed"] for p in payload["perturbations"]})
    cluster_index = {seed: i for i, seed in enumerate(seeds)}
    counts = bootstrap_counts(
        len(seeds), n_resamples, np.random.default_rng(bootstrap_seed)
    )
    rows = []
    for level_index, delta in enumerate(levels):
        at_level = [g for g in payload["gaps"] if g["level_index"] == level_index]
        row: dict[str, Any] = {"delta": float(delta), "n_draws": len(at_level)}
        for gap_key in GAP_KEYS:
            total = np.zeros(len(seeds))
            count = np.zeros(len(seeds))
            for gap in at_level:
                cluster = cluster_index[gap["seed"]]
                total[cluster] += gap[gap_key]
                count[cluster] += 1.0
            row[gap_key] = cluster_bootstrap(
                Statistic([(1.0, ClusterMean(total, count))]), counts
            )
        rows.append(row)
    return {"unit": "pixels", "n_snapshots": len(seeds), "per_level": rows}


def analyze(
    recovery: dict[str, Any],
    action_gap: dict[str, Any] | None = None,
    latency: dict[str, Any] | None = None,
    test_evals: dict[str, dict[str, Any]] | None = None,
    n_resamples: int | None = None,
    bootstrap_seed: int | None = None,
) -> dict[str, Any]:
    """Full analysis of final Sec. 7 for one (merged) recovery study.

    The bootstrap size and seed default to the study config's
    ``recovery.bootstrap_samples`` and ``recovery.bootstrap_seed``. One set of
    snapshot resamples is shared by every recovery statistic.
    """
    recovery_cfg = recovery["config"]["recovery"]
    data_cfg = recovery["teacher_config"]["data"]
    if n_resamples is None:
        n_resamples = recovery_cfg["bootstrap_samples"]
    if bootstrap_seed is None:
        bootstrap_seed = recovery_cfg["bootstrap_seed"]
    table = TrialTable(
        recovery["trials"],
        recovery["perturbations"],
        recovery_cfg["levels"],
        recovery_cfg["max_steps"],
    )
    counts = bootstrap_counts(
        table.n_clusters, n_resamples, np.random.default_rng(bootstrap_seed)
    )
    result: dict[str, Any] = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_hash": git_hash(),
        "bootstrap": {
            "n_resamples": n_resamples,
            "seed": bootstrap_seed,
            "cluster": "snapshot",
            "n_clusters": table.n_clusters,
            "pointwise_percentiles": list(percentile_bounds()),
        },
        "snapshot_seeds": table.seeds,
        "levels": table.levels,
        "stale_rule": recovery["stale_rule"],
        "train_seeds": recovery["train_seeds"],
        "single_training_seed_note": (
            "One teacher and one student: every contrast is conditional on this "
            "pair; variation across training runs is not estimated."
        ),
        "cells": cell_statistics(table, counts),
        "exclusions": exclusion_summary(recovery["perturbations"], table.levels),
        "h1": h1_analysis(table, counts),
        "h2": h2_analysis(
            table,
            counts,
            data_cfg["action_horizon"],
            data_cfg["obs_horizon"],
            recovery["stale_rule"],
        ),
        "h3": h3_analysis(table, counts),
    }
    if test_evals:
        result["h3"]["test_seeds"] = unperturbed_seed_contrasts(
            test_evals, n_resamples, bootstrap_seed
        )
    if action_gap is not None:
        result["action_gap"] = action_gap_analysis(
            action_gap, n_resamples, bootstrap_seed
        )
    if latency is not None:
        result["latency"] = {
            "hardware": latency["hardware"],
            "speedup_teacher_over_student": latency.get("speedup_teacher_over_student"),
            "arms": {
                arm: {
                    key: value
                    for key, value in measurement.items()
                    if key != "samples_s"
                }
                for arm, measurement in latency["arms"].items()
            },
        }
    return result


# ----- LaTeX fragments ---------------------------------------------------------------
def format_interval(estimate: float | None, interval: Sequence[float] | None) -> str:
    """``estimate [lower, upper]`` with three decimals, or ``--`` if undefined."""
    if estimate is None or interval is None:
        return "--"
    return f"{estimate:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"


def latex_table(
    column_spec: str, header: Sequence[str], rows: Sequence[Sequence[str]]
) -> str:
    """A complete booktabs ``tabular`` environment."""
    lines = [
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    lines.extend(" & ".join(row) + " \\\\" for row in rows)
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def label_text(label: str | None) -> str:
    return "--" if label is None else label.replace("_", " ")


def cells_table(analysis: dict[str, Any]) -> str:
    rows = [
        [
            f"\\textsf{{{cell['arm']}}}",
            cell["timing"],
            f"{cell['delta']:g}",
            str(cell["n_trials"]),
            format_interval(cell.get("success_rate"), cell.get("success_rate_ci95")),
            format_interval(cell.get("rmst"), cell.get("rmst_ci95")),
        ]
        for cell in analysis["cells"]
    ]
    header = ["Arm", "Timing", "$\\delta$", "$n$", "SR [95\\% CI]", "RMST [95\\% CI]"]
    return latex_table("llrrll", header, rows)


def contrast_rows(analysis: dict[str, Any]) -> list[list[str]]:
    """Every labelled contrast of H1-H3 as a table row."""
    rows: list[list[str]] = []

    def add(name: str, result: dict[str, Any]) -> None:
        rows.append(
            [
                name,
                format_interval(result.get("estimate"), result.get("ci95")),
                label_text(result.get("label")),
            ]
        )

    h1 = analysis["h1"]
    if h1["status"] == "evaluated":
        for row in h1["success_rate"]:
            add(f"$\\Delta_1({row['delta']:g})$, SR", row)
        for row in h1["rmst"]:
            add(f"$\\Delta_1({row['delta']:g})$, RMST", row)
        growth = h1["growth"]
        if growth["status"] == "evaluated":
            for row in growth[OUTCOME_SUCCESS]:
                add(f"$\\Gamma_1({row['delta']:g})$, SR", row)
            for row in growth[OUTCOME_RMST]:
                add(f"$\\Gamma_1({row['delta']:g})$, RMST", row)
    h2 = analysis["h2"]
    if h2["status"] == "evaluated":
        add("$\\Delta_2$ (measured $L$)", h2["primary"])
        add(
            "$\\Delta_2$ (student $L=0$, reference)",
            h2["instantaneous_student_reference"],
        )
        add("pooled paused SR contrast", h2["pooled_paused_contrast"])
    h3 = analysis["h3"]
    for row in h3["heun"]:
        add(f"$\\Delta_3({row['num_steps']})$, Heun", row)
    for row in h3["euler"]:
        add(f"$\\Delta_3$, \\textsf{{{row['arm']}}}", row)
    add(f"$\\Delta_3$, \\textsf{{{h3['one_evaluation']['arm']}}}", h3["one_evaluation"])
    for row in h3.get("test_seeds", {}).get("contrasts", []):
        add(f"$\\Delta_3$ test seeds, \\textsf{{{row['arm']}}}", row)
    return rows


def contrasts_table(analysis: dict[str, Any]) -> str:
    header = ["Contrast", "Estimate [95\\% CI]", "Label"]
    return latex_table("lll", header, contrast_rows(analysis))


def h1_simultaneous_table(analysis: dict[str, Any]) -> str:
    rows = [
        [
            f"{row['delta']:g}",
            format_interval(row.get("estimate"), row.get("ci95")),
            format_interval(row.get("estimate"), row.get("ci_simultaneous")),
            label_text(row.get("label")),
        ]
        for row in analysis["h1"].get("success_rate", [])
    ]
    header = [
        "$\\delta$",
        "$\\Delta_1$ [95\\% CI]",
        "$\\Delta_1$ [simultaneous]",
        "Label",
    ]
    return latex_table("rlll", header, rows)


def exclusions_table(analysis: dict[str, Any]) -> str:
    rows = [
        [
            f"{level['delta']:g}",
            str(level["n_checked"]),
            str(level["n_valid"]),
            "; ".join(
                f"{name} ({n})"
                for name, n in sorted(level["excluded_by_direction_and_reason"].items())
            ).replace("_", " ")
            or "--",
        ]
        for level in analysis["exclusions"]["per_level"]
    ]
    header = ["$\\delta$", "Checked", "Valid", "Excluded (direction: reason)"]
    return latex_table("rrrl", header, rows)


def action_gap_table(analysis: dict[str, Any]) -> str:
    rows = [
        [f"{level['delta']:g}"]
        + [
            format_interval(level[key]["estimate"], level[key]["ci95"])
            for key in GAP_KEYS
        ]
        for level in analysis["action_gap"]["per_level"]
    ]
    header = [
        "$\\delta$",
        "student--teacher (px)",
        "\\textsf{T-1}--teacher (px)",
        "teacher--teacher (px)",
    ]
    return latex_table("rlll", header, rows)


def latency_table(analysis: dict[str, Any]) -> str:
    rows = [
        [
            f"\\textsf{{{arm}}}",
            str(m["nfe"]),
            f"{1e3 * m['median_s']:.2f}",
            f"{1e3 * m['p95_s']:.2f}",
            str(m["latency_steps"]),
            f"{1e3 * m['rounding_slack_s']:.2f}",
        ]
        for arm, m in analysis["latency"]["arms"].items()
    ]
    header = ["Arm", "NFE", "Median (ms)", "p95 (ms)", "$L$", "Slack (ms)"]
    return latex_table("lrrrrr", header, rows)


def write_analysis(output_dir: Path, analysis: dict[str, Any]) -> None:
    """Write ``analysis.json`` and the LaTeX table fragments."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ANALYSIS_JSON_NAME).open("w") as handle:
        json.dump(analysis, handle, indent=2)
    fragments = {
        "recovery_cells.tex": cells_table(analysis),
        "recovery_contrasts.tex": contrasts_table(analysis),
        "recovery_h1_simultaneous.tex": h1_simultaneous_table(analysis),
        "recovery_exclusions.tex": exclusions_table(analysis),
    }
    if "action_gap" in analysis:
        fragments["action_gap.tex"] = action_gap_table(analysis)
    if "latency" in analysis:
        fragments["latency.tex"] = latency_table(analysis)
    for name, text in fragments.items():
        (output_dir / name).write_text(text)
    logger.info("Wrote %s and %d table fragments", ANALYSIS_JSON_NAME, len(fragments))


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery", type=Path, nargs="+", required=True)
    parser.add_argument("--action-gap", type=Path, default=None)
    parser.add_argument("--latency", type=Path, default=None)
    parser.add_argument(
        "--test-eval",
        action="append",
        default=[],
        metavar="ARM=EVAL_JSON",
        help="Unperturbed test-seed evaluation of an arm (repeatable)",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=None)
    parser.add_argument("--bootstrap-seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    setup_logging(args.output_dir / "analysis.log")
    test_evals = {}
    for item in args.test_eval:
        if "=" not in item:
            parser.error(f"--test-eval '{item}' must have the form ARM=EVAL_JSON")
        arm, path = item.split("=", 1)
        test_evals[arm] = load_json(Path(path))
    recovery = merge_recovery([load_json(path) for path in args.recovery])
    analysis = analyze(
        recovery,
        action_gap=None if args.action_gap is None else load_json(args.action_gap),
        latency=None if args.latency is None else load_json(args.latency),
        test_evals=test_evals,
        n_resamples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    analysis["inputs"] = {
        "recovery": [str(path) for path in args.recovery],
        "action_gap": None if args.action_gap is None else str(args.action_gap),
        "latency": None if args.latency is None else str(args.latency),
        "test_evals": {
            item.split("=", 1)[0]: item.split("=", 1)[1] for item in args.test_eval
        },
    }
    write_analysis(args.output_dir, analysis)


if __name__ == "__main__":
    main()
