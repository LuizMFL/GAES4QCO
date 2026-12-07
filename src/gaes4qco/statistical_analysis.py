from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

METRICS: tuple[str, ...] = (
    "ideal_fidelity",
    "noisy_fidelity",
    "tvd",
    "logical_depth",
    "physical_depth",
    "cx_count",
    "routed_cx_count",
    "swap_count",
    "total_evaluations",
    "noisy_fidelity_opt0",
    "tvd_opt0",
    "physical_depth_opt0",
    "routed_cx_count_opt0",
    "swap_count_opt0",
)

QISKIT_METRIC_MAP: dict[str, str] = {
    "noisy_fidelity": "noisy_fidelity",
    "tvd": "tvd",
    "physical_depth": "physical_depth",
    "routed_cx_count": "cx_count",
    "swap_count": "swap_count",
}

METHOD_ORDER: tuple[str, ...] = (
    "MultiPhase_AdaptiveGA",
    "MultiPhase_StaticGA",
    "SinglePhase_CoupledGA",
    "OnePlusOneES",
    "RandomSearch",
)

METHOD_LATEX_LABELS: dict[str, str] = {
    "MultiPhase_AdaptiveGA": "Adaptive GA (MP)",
    "MultiPhase_StaticGA": "Static GA (MP)",
    "SinglePhase_CoupledGA": "Coupled GA (SP)",
    "OnePlusOneES": "(1+1)-ES",
    "RandomSearch": "Random Search",
    "Qiskit_opt3": "Qiskit (opt=3)",
}

# All C(5, 2) = 10 evolutionary method pairs
PAIRED_METHOD_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("MultiPhase_AdaptiveGA", "MultiPhase_StaticGA"),
    ("MultiPhase_AdaptiveGA", "SinglePhase_CoupledGA"),
    ("MultiPhase_AdaptiveGA", "OnePlusOneES"),
    ("MultiPhase_AdaptiveGA", "RandomSearch"),
    ("OnePlusOneES", "MultiPhase_StaticGA"),
    ("OnePlusOneES", "SinglePhase_CoupledGA"),
    ("OnePlusOneES", "RandomSearch"),
    ("MultiPhase_StaticGA", "SinglePhase_CoupledGA"),
    ("MultiPhase_StaticGA", "RandomSearch"),
    ("SinglePhase_CoupledGA", "RandomSearch"),
)

NOISELESS_METRICS: tuple[str, ...] = (
    "ideal_fidelity",
    "logical_depth",
    "cx_count",
    "total_evaluations",
)

TOPOLOGY_METRICS: tuple[str, ...] = (
    "noisy_fidelity",
    "tvd",
    "physical_depth",
    "routed_cx_count",
    "swap_count",
    "noisy_fidelity_opt0",
    "tvd_opt0",
    "physical_depth_opt0",
    "routed_cx_count_opt0",
    "swap_count_opt0",
)

if set(NOISELESS_METRICS) | set(TOPOLOGY_METRICS) != set(METRICS) or not set(
    NOISELESS_METRICS
).isdisjoint(TOPOLOGY_METRICS):
    raise RuntimeError("NOISELESS_METRICS and TOPOLOGY_METRICS must form an exact partition of METRICS")


def compute_descriptive_stats(
    values: Sequence[float],
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, float]:
    """Compute non-parametric and parametric descriptive statistics with deterministic bootstrap 95% CI."""
    if len(values) == 0:
        raise ValueError("values must not be empty")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")

    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    q25_val = float(np.percentile(arr, 25))
    median_val = float(np.percentile(arr, 50))
    q75_val = float(np.percentile(arr, 75))
    iqr_val = float(q75_val - q25_val)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    if n == 1 or np.allclose(arr, arr[0]):
        ci95_low = median_val
        ci95_high = median_val
    else:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(n_boot, n))
        boot_medians = np.median(arr[indices], axis=1)
        ci95_low = float(np.percentile(boot_medians, 2.5))
        ci95_high = float(np.percentile(boot_medians, 97.5))

    return {
        "n": n,
        "mean": mean_val,
        "std": std_val,
        "median": median_val,
        "iqr": iqr_val,
        "q25": q25_val,
        "q75": q75_val,
        "min": min_val,
        "max": max_val,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
    }


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute non-parametric effect size Cliff's delta in [-1.0, 1.0]."""
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")

    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    diff = arr_x[:, None] - arr_y[None, :]
    n_greater = int(np.sum(diff > 0.0))
    n_less = int(np.sum(diff < 0.0))
    return float((n_greater - n_less) / (arr_x.size * arr_y.size))


def cliffs_delta_magnitude(delta: float) -> str:
    """Classify Cliff's delta magnitude using Romano et al. (2006) thresholds."""
    abs_d = abs(delta)
    if abs_d < 0.147:
        return "negligible"
    if abs_d < 0.33:
        return "small"
    if abs_d < 0.474:
        return "medium"
    return "large"


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni FWER correction preserving original order."""
    m = len(p_values)
    if m == 0:
        return []

    order = sorted(range(m), key=lambda idx: float(p_values[idx]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        raw_p = float(p_values[orig_idx])
        candidate = min(1.0, max(0.0, (m - rank) * raw_p))
        running_max = max(running_max, candidate)
        adjusted[orig_idx] = running_max
    return adjusted


def rank_biserial_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Kerby (2014) matched-pairs rank-biserial correlation r_rb in [-1.0, 1.0].

    Over non-zero paired differences d_i = x_i - y_i != 0 (n_nz = |{i : d_i != 0}|)
    with mid-rank ties R_i = rank(|d_i|):
        r_rb = (sum_{d_i > 0} R_i - sum_{d_i < 0} R_i) / (n_nz * (n_nz + 1) / 2),
    returning 0.0 when n_nz == 0.
    """
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")
    if len(x) != len(y):
        raise ValueError(f"Paired samples must have equal length (got {len(x)} and {len(y)})")

    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    diff = arr_x - arr_y
    nz_mask = ~np.isclose(diff, 0.0, rtol=0.0, atol=1e-15)
    nz_diff = diff[nz_mask]
    n_nz = int(nz_diff.size)
    if n_nz == 0:
        return 0.0

    ranks = stats.rankdata(np.abs(nz_diff), method="average")
    w_plus = float(np.sum(ranks[nz_diff > 0.0]))
    w_minus = float(np.sum(ranks[nz_diff < 0.0]))
    denom = n_nz * (n_nz + 1) / 2.0
    r_rb = (w_plus - w_minus) / denom
    return float(max(-1.0, min(1.0, r_rb)))


def wilson_score_interval(
    successes: int,
    n: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute Wilson (1927) score confidence interval [low, high] for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError(f"successes must be in [0, {n}] (got {successes})")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")

    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n))) / denom
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == n else min(1.0, center + half)
    return (float(low), float(high))


def compare_paired_methods(
    x: Sequence[float],
    y: Sequence[float],
    alternative: str = "two-sided",
) -> dict[str, float]:
    """Run paired Wilcoxon signed-rank (zero-diff safe), rank-biserial r_rb, Mann-Whitney U, and Cliff's delta.

    Note: ``median_diff`` is explicitly defined as ``Delta Med(x, y) := median_i(x_i - y_i)``.
    """
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")
    if len(x) != len(y):
        raise ValueError(f"Paired samples must have equal length (got {len(x)} and {len(y)})")

    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    diff = arr_x - arr_y

    if np.allclose(diff, 0.0):
        w_stat = 0.0
        w_p = 1.0
    else:
        try:
            w_res = stats.wilcoxon(arr_x, arr_y, alternative=alternative, zero_method="wilcox")
            w_stat = float(w_res.statistic)
            w_p = float(w_res.pvalue)
        except ValueError:
            w_stat = 0.0
            w_p = 1.0

    r_rb = rank_biserial_correlation(x, y)
    mw_method = "exact" if (arr_x.size + arr_y.size) <= 16 else "auto"
    mw_res = stats.mannwhitneyu(arr_x, arr_y, alternative=alternative, method=mw_method)
    mw_u = float(mw_res.statistic)
    mw_p = float(mw_res.pvalue)
    delta = cliffs_delta(x, y)

    return {
        "n": int(arr_x.size),
        "statistic": w_stat,
        "p_value": w_p,
        "wilcoxon_statistic": w_stat,
        "wilcoxon_p_value": w_p,
        "rank_biserial_r": r_rb,
        "mannwhitney_u": mw_u,
        "mannwhitney_p_value": mw_p,
        "cliffs_delta": delta,
        "median_x": float(np.median(arr_x)),
        "median_y": float(np.median(arr_y)),
        "median_diff": float(np.median(diff)),
        "mean_diff": float(np.mean(diff)),
    }


def compare_against_scalar(
    x: Sequence[float],
    baseline_value: float,
    alternative: str = "two-sided",
) -> dict[str, float]:
    """[DEPRECATED] Compare a stochastic sample against a constant scalar baseline.

    Retained strictly for backward API/test compatibility. Production Qiskit comparisons
    must use seed-matched paired runs via ``_build_qiskit_opt3_comparisons`` to avoid
    scalar pseudo-replication.
    """
    if len(x) == 0:
        raise ValueError("x must not be empty")
    baseline_vec = [float(baseline_value)] * len(x)
    return compare_paired_methods(x, baseline_vec, alternative=alternative)


def _apply_holm_to_rows(rows: list[dict[str, Any]], group_keys: tuple[str, ...]) -> None:
    """Populate p_holm, mannwhitney_p_holm, and holm_family_size in-place per family defined by group_keys."""
    families: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        family_id = tuple(row[k] for k in group_keys)
        families[family_id].append(idx)

    for indices in families.values():
        raw_p = [float(rows[i]["p_raw"]) for i in indices]
        adj_p = holm_bonferroni(raw_p)
        has_mw = all("mannwhitney_p_raw" in rows[i] for i in indices)
        mw_adj_p = (
            holm_bonferroni([float(rows[i]["mannwhitney_p_raw"]) for i in indices])
            if has_mw
            else [None] * len(indices)
        )
        family_size = len(indices)
        for idx, p_h, mw_h in zip(indices, adj_p, mw_adj_p):
            rows[idx]["p_holm"] = p_h
            if mw_h is not None:
                rows[idx]["mannwhitney_p_holm"] = mw_h
            rows[idx]["holm_family_size"] = family_size
            rows[idx]["significant_005"] = p_h < 0.05


def _method_sort_key(method: str) -> tuple[int, str]:
    try:
        return (METHOD_ORDER.index(method), method)
    except ValueError:
        return (len(METHOD_ORDER), method)


def _available_metrics(
    records: Sequence[dict[str, Any]],
    candidates: Sequence[str],
) -> tuple[str, ...]:
    """Return subset of candidate metrics present and non-null across all records."""
    if not records:
        return ()
    return tuple(m for m in candidates if all(m in r and r[m] is not None for r in records))


def _topology_family(topology: str) -> str:
    if topology.startswith("line_"):
        return "line_n"
    if topology.startswith("ring_"):
        return "ring_n"
    return topology


def _record_field_value(rec: dict[str, Any], field: str) -> Any:
    if field == "topology_family":
        return _topology_family(str(rec["topology"]))
    return rec[field]


def _average_records_across_topologies(
    records: Sequence[dict[str, Any]],
    key_fields: tuple[str, ...],
    avg_metrics: Sequence[str],
) -> list[dict[str, Any]]:
    """Average topology-dependent metrics within each independent run (across line_n and ring_n)."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = tuple(rec[f] for f in key_fields)
        grouped[key].append(rec)

    averaged: list[dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        grp = sorted(
            grouped[key],
            key=lambda r: (0 if str(r.get("topology", "")).startswith("line_") else 1, str(r.get("topology", ""))),
        )
        base = dict(grp[0])
        base["topology"] = "topology_mean"
        for metric in avg_metrics:
            if all(metric in r and r[metric] is not None for r in grp):
                base[metric] = float(np.mean([float(r[metric]) for r in grp]))
        averaged.append(base)
    return averaged


def aggregate_qiskit_medians(
    qiskit_records: Sequence[dict[str, Any]],
    metric: str = "tvd",
) -> dict[tuple[str, str, int], float]:
    """Aggregate seeded Qiskit baseline records by per-(target, topology, optimization_level) median."""
    grouped: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for qrec in qiskit_records:
        if metric not in qrec or qrec[metric] is None:
            continue
        key = (
            str(qrec["target"]),
            str(qrec["topology"]),
            int(qrec["optimization_level"]),
        )
        grouped[key].append(float(qrec[metric]))
    return {k: float(np.median(vals)) for k, vals in grouped.items()}


def _build_descriptive_by_stratum(
    records: list[dict[str, Any]],
    seed: int,
    n_boot: int,
) -> list[dict[str, Any]]:
    active_metrics = _available_metrics(records, METRICS)
    grouped: dict[tuple[int, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (
            int(rec["num_qubits"]),
            str(rec["target"]),
            str(rec["method"]),
            str(rec["topology"]),
        )
        grouped[key].append(rec)

    results: list[dict[str, Any]] = []
    for key in sorted(grouped.keys(), key=lambda k: (k[0], k[1], k[3], _method_sort_key(k[2]))):
        num_qubits, target, method, topology = key
        recs = grouped[key]
        metrics_stats: dict[str, dict[str, float]] = {}
        for metric in active_metrics:
            vals = [float(r[metric]) for r in recs]
            metrics_stats[metric] = compute_descriptive_stats(vals, seed=seed, n_boot=n_boot)
        results.append(
            {
                "num_qubits": num_qubits,
                "target": target,
                "method": method,
                "topology": topology,
                "n": len(recs),
                "metrics": metrics_stats,
            }
        )
    return results


def _deduplicate_noiseless_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate Stage 7 records to unique evolutionary runs keyed by (num_qubits, target, method, seed).

    Validates that topology duplicates (e.g., line_n vs ring_n) share identical values across
    all topology-invariant NOISELESS_METRICS within floating-point tolerance.
    """
    active_noiseless = _available_metrics(records, NOISELESS_METRICS)
    grouped: dict[tuple[int, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (
            int(rec["num_qubits"]),
            str(rec["target"]),
            str(rec["method"]),
            int(rec["seed"]),
        )
        grouped[key].append(rec)

    unique_records: list[dict[str, Any]] = []
    for key in sorted(grouped.keys(), key=lambda k: (k[0], k[1], _method_sort_key(k[2]), k[3])):
        group_recs = sorted(
            grouped[key],
            key=lambda r: (0 if str(r.get("topology", "")).startswith("line_") else 1, str(r.get("topology", ""))),
        )
        canonical = group_recs[0]
        for other in group_recs[1:]:
            for metric in active_noiseless:
                val_a = float(canonical[metric])
                val_b = float(other[metric])
                if not math.isclose(val_a, val_b, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(
                        f"Inconsistent noiseless metric '{metric}' for run {key}: "
                        f"{val_a} ({canonical.get('topology')}) vs {val_b} ({other.get('topology')})"
                    )
        unique_records.append(canonical)
    return unique_records


def _build_descriptive_by_group(
    records: list[dict[str, Any]],
    group_fields: tuple[str, ...],
    seed: int,
    n_boot: int,
    unique_records: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    active_metrics = _available_metrics(records, METRICS)
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = tuple(_record_field_value(rec, f) for f in group_fields)
        grouped[key].append(rec)

    dedup_noiseless = "topology" not in group_fields and "topology_family" not in group_fields
    grouped_unique: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    if dedup_noiseless:
        u_recs = unique_records if unique_records is not None else _deduplicate_noiseless_records(records)
        for rec in u_recs:
            key = tuple(_record_field_value(rec, f) for f in group_fields)
            grouped_unique[key].append(rec)

    def _sort_key(k: tuple[Any, ...]) -> tuple[Any, ...]:
        out: list[Any] = []
        for field, val in zip(group_fields, k):
            if field == "method":
                out.append(_method_sort_key(str(val)))
            else:
                out.append(val)
        return tuple(out)

    results: list[dict[str, Any]] = []
    for key in sorted(grouped.keys(), key=_sort_key):
        recs = grouped[key]
        u_group_recs = grouped_unique[key] if dedup_noiseless else recs
        entry: dict[str, Any] = {field: val for field, val in zip(group_fields, key)}
        entry["n"] = len(recs)
        entry["n_unique_runs"] = len(u_group_recs)
        entry["n_noisy_evaluations"] = len(recs)
        metrics_stats: dict[str, dict[str, float]] = {}
        for metric in active_metrics:
            source_recs = u_group_recs if (dedup_noiseless and metric in NOISELESS_METRICS) else recs
            metrics_stats[metric] = compute_descriptive_stats(
                [float(r[metric]) for r in source_recs],
                seed=seed,
                n_boot=n_boot,
            )
        entry["metrics"] = metrics_stats
        results.append(entry)
    return results


def _build_paired_comparisons(
    records: list[dict[str, Any]],
    group_fields: tuple[str, ...],
    align_fields: tuple[str, ...],
    unique_records: list[dict[str, Any]] | None = None,
    apply_holm: bool = True,
) -> list[dict[str, Any]]:
    """Compute paired comparisons aligned strictly by align_fields (including seed).

    When neither ``topology`` nor ``topology_family`` is in ``group_fields`` (global and
    by-scale views), BOTH ``NOISELESS_METRICS`` (deduplicated unique runs) AND
    ``TOPOLOGY_METRICS`` (averaged across ``line_n`` and ``ring_n`` within each
    ``(num_qubits, target, method, seed)`` run) are paired over independent evolutionary
    runs (n = 132 globally; 60/36/36 per scale), eliminating 2x topology clustering.
    """
    active_metrics = _available_metrics(records, METRICS)
    has_topology_grouping = "topology" in group_fields or "topology_family" in group_fields

    if not has_topology_grouping:
        u_recs = unique_records if unique_records is not None else _deduplicate_noiseless_records(records)
        avg_recs = _average_records_across_topologies(
            records,
            key_fields=("num_qubits", "target", "method", "seed"),
            avg_metrics=TOPOLOGY_METRICS,
        )
        run_align_fields = tuple(f for f in align_fields if f not in ("topology", "topology_family"))

        grouped_noiseless: dict[tuple[Any, ...], dict[str, dict[tuple[Any, ...], dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for rec in u_recs:
            group_key = tuple(_record_field_value(rec, f) for f in group_fields)
            align_key = tuple(_record_field_value(rec, f) for f in run_align_fields)
            grouped_noiseless[group_key][str(rec["method"])][align_key] = rec

        grouped_topo: dict[tuple[Any, ...], dict[str, dict[tuple[Any, ...], dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for rec in avg_recs:
            group_key = tuple(_record_field_value(rec, f) for f in group_fields)
            align_key = tuple(_record_field_value(rec, f) for f in run_align_fields)
            grouped_topo[group_key][str(rec["method"])][align_key] = rec
        topo_agg_label = "within_run_mean"
    else:
        grouped_topo = defaultdict(lambda: defaultdict(dict))
        for rec in records:
            group_key = tuple(_record_field_value(rec, f) for f in group_fields)
            align_key = tuple(_record_field_value(rec, f) for f in align_fields)
            grouped_topo[group_key][str(rec["method"])][align_key] = rec
        grouped_noiseless = grouped_topo
        topo_agg_label = "per_topology"

    rows: list[dict[str, Any]] = []
    for group_key in sorted(grouped_topo.keys()):
        for method_a, method_b in PAIRED_METHOD_COMPARISONS:
            for metric in active_metrics:
                source_grouped = grouped_noiseless if metric in NOISELESS_METRICS else grouped_topo
                method_map = source_grouped[group_key]
                if method_a not in method_map or method_b not in method_map:
                    continue
                shared_keys = sorted(set(method_map[method_a].keys()) & set(method_map[method_b].keys()))
                if not shared_keys:
                    continue
                x = [float(method_map[method_a][k][metric]) for k in shared_keys]
                y = [float(method_map[method_b][k][metric]) for k in shared_keys]
                comp = compare_paired_methods(x, y, alternative="two-sided")
                row: dict[str, Any] = {field: val for field, val in zip(group_fields, group_key)}
                row.update(
                    {
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": metric,
                        "n_pairs": comp["n"],
                        "topology_aggregation": topo_agg_label,
                        "median_a": comp["median_x"],
                        "median_b": comp["median_y"],
                        "median_diff": comp["median_diff"],
                        "wilcoxon_statistic": comp["wilcoxon_statistic"],
                        "p_raw": comp["wilcoxon_p_value"],
                        "p_holm": comp["wilcoxon_p_value"],
                        "rank_biserial_r": comp["rank_biserial_r"],
                        "mannwhitney_u": comp["mannwhitney_u"],
                        "mannwhitney_p_raw": comp["mannwhitney_p_value"],
                        "mannwhitney_p_holm": comp["mannwhitney_p_value"],
                        "cliffs_delta": comp["cliffs_delta"],
                        "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
                    }
                )
                rows.append(row)

    if apply_holm:
        _apply_holm_to_rows(rows, group_keys=(*group_fields, "metric"))
    return rows


def _build_qiskit_opt3_comparisons(
    records: list[dict[str, Any]],
    qiskit_records: list[dict[str, Any]],
    group_fields: tuple[str, ...],
    apply_holm: bool = True,
) -> list[dict[str, Any]]:
    """Compare each stochastic method against Qiskit transpile(opt_level=3).

    Pairs strictly by ``(num_qubits, target, topology, seed)`` when seeded Qiskit records
    are present (zero scalar pseudo-replication). When neither ``topology`` nor
    ``topology_family`` is in ``group_fields``, BOTH evolutionary methods and
    ``Qiskit_opt3`` are averaged across ``line_n`` and ``ring_n`` within each
    ``(num_qubits, target, seed)`` run before pairing, yielding n = 132 independent pairs
    globally (60/36/36 per scale).
    """
    opt3_qrecs = [q for q in qiskit_records if int(q["optimization_level"]) == 3]
    if not opt3_qrecs or not records:
        return []

    qiskit_seeded: dict[tuple[int, str, str, int], dict[str, Any]] = {}
    for qrec in opt3_qrecs:
        if "seed" in qrec and qrec["seed"] is not None:
            qkey = (
                int(qrec["num_qubits"]),
                str(qrec["target"]),
                str(qrec["topology"]),
                int(qrec["seed"]),
            )
            qiskit_seeded[qkey] = qrec

    has_seed_matches = any(
        (int(r["num_qubits"]), str(r["target"]), str(r["topology"]), int(r["seed"])) in qiskit_seeded
        for r in records
    )
    pairing_mode = "seed_matched" if has_seed_matches else "legacy_single_seed_fallback"

    has_topology_grouping = "topology" in group_fields or "topology_family" in group_fields
    q_metric_keys = tuple(sorted(set(QISKIT_METRIC_MAP.values())))

    qk_lookup_seeded: dict[tuple[Any, ...], dict[str, Any]] = {}
    qk_lookup_legacy: dict[tuple[Any, ...], dict[str, Any]] = {}

    if not has_topology_grouping:
        ea_source = _average_records_across_topologies(
            records,
            key_fields=("num_qubits", "target", "method", "seed"),
            avg_metrics=TOPOLOGY_METRICS,
        )
        if has_seed_matches:
            qk_avg = _average_records_across_topologies(
                opt3_qrecs,
                key_fields=("num_qubits", "target", "seed"),
                avg_metrics=q_metric_keys,
            )
            qk_lookup_seeded = {
                (int(q["num_qubits"]), str(q["target"]), int(q["seed"])): q for q in qk_avg
            }
        else:
            qk_avg_legacy = _average_records_across_topologies(
                opt3_qrecs,
                key_fields=("num_qubits", "target"),
                avg_metrics=q_metric_keys,
            )
            qk_lookup_legacy = {
                (int(q["num_qubits"]), str(q["target"])): q for q in qk_avg_legacy
            }
        topo_agg_label = "within_run_mean"
    else:
        ea_source = list(records)
        if has_seed_matches:
            qk_lookup_seeded = {
                (int(q["num_qubits"]), str(q["target"]), str(q["topology"]), int(q["seed"])): q
                for q in opt3_qrecs
                if "seed" in q and q["seed"] is not None
            }
        else:
            grouped_legacy: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
            for q in opt3_qrecs:
                grouped_legacy[(int(q["num_qubits"]), str(q["target"]), str(q["topology"]))].append(q)
            for lkey, grp in grouped_legacy.items():
                agg = dict(grp[0])
                for qm in q_metric_keys:
                    if all(qm in r and r[qm] is not None for r in grp):
                        agg[qm] = float(np.median([float(r[qm]) for r in grp]))
                qk_lookup_legacy[lkey] = agg
        topo_agg_label = "per_topology"

    grouped: dict[tuple[Any, ...], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in ea_source:
        group_key = tuple(_record_field_value(rec, f) for f in group_fields)
        grouped[group_key][str(rec["method"])].append(rec)

    rows: list[dict[str, Any]] = []
    for group_key in sorted(grouped.keys()):
        method_map = grouped[group_key]
        for method in sorted(method_map.keys(), key=_method_sort_key):
            recs = sorted(
                method_map[method],
                key=lambda r: (int(r["num_qubits"]), str(r["target"]), str(r["topology"]), int(r["seed"])),
            )
            matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for r in recs:
                if not has_topology_grouping:
                    if has_seed_matches:
                        q_rec = qk_lookup_seeded.get((int(r["num_qubits"]), str(r["target"]), int(r["seed"])))
                    else:
                        q_rec = qk_lookup_legacy.get((int(r["num_qubits"]), str(r["target"])))
                else:
                    if has_seed_matches:
                        q_rec = qk_lookup_seeded.get(
                            (int(r["num_qubits"]), str(r["target"]), str(r["topology"]), int(r["seed"]))
                        )
                    else:
                        q_rec = qk_lookup_legacy.get(
                            (int(r["num_qubits"]), str(r["target"]), str(r["topology"]))
                        )
                if q_rec is not None:
                    matched.append((r, q_rec))
            if not matched:
                continue

            for metric, q_metric in QISKIT_METRIC_MAP.items():
                if not all(metric in r and r[metric] is not None for r, _ in matched):
                    continue
                if not all(q_metric in q and q[q_metric] is not None for _, q in matched):
                    continue
                x = [float(r[metric]) for r, _ in matched]
                y = [float(q[q_metric]) for _, q in matched]
                comp = compare_paired_methods(x, y, alternative="two-sided")
                row: dict[str, Any] = {field: val for field, val in zip(group_fields, group_key)}
                row.update(
                    {
                        "method_a": method,
                        "method_b": "Qiskit_opt3",
                        "metric": metric,
                        "qiskit_metric": q_metric,
                        "n_pairs": comp["n"],
                        "topology_aggregation": topo_agg_label,
                        "qiskit_pairing_mode": pairing_mode,
                        "median_a": comp["median_x"],
                        "median_b": comp["median_y"],
                        "median_diff": comp["median_diff"],
                        "wilcoxon_statistic": comp["wilcoxon_statistic"],
                        "p_raw": comp["wilcoxon_p_value"],
                        "p_holm": comp["wilcoxon_p_value"],
                        "rank_biserial_r": comp["rank_biserial_r"],
                        "mannwhitney_u": comp["mannwhitney_u"],
                        "mannwhitney_p_raw": comp["mannwhitney_p_value"],
                        "mannwhitney_p_holm": comp["mannwhitney_p_value"],
                        "cliffs_delta": comp["cliffs_delta"],
                        "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
                    }
                )
                rows.append(row)

    if apply_holm:
        _apply_holm_to_rows(rows, group_keys=(*group_fields, "metric"))
    return rows


def _build_topology_comparisons(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare linear (line_n) vs ring (ring_n) topologies paired by (num_qubits, target, seed)."""
    active_topo_metrics = _available_metrics(records, TOPOLOGY_METRICS)
    grouped: dict[tuple[int, str], dict[str, dict[tuple[str, int], dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for rec in records:
        nq = int(rec["num_qubits"])
        method = str(rec["method"])
        topo = str(rec["topology"])
        topo_kind = "line" if topo.startswith("line_") else "ring"
        align_key = (str(rec["target"]), int(rec["seed"]))
        grouped[(nq, method)][topo_kind][align_key] = rec

    rows: list[dict[str, Any]] = []
    for nq, method in sorted(grouped.keys(), key=lambda k: (k[0], _method_sort_key(k[1]))):
        line_map = grouped[(nq, method)].get("line", {})
        ring_map = grouped[(nq, method)].get("ring", {})
        shared_keys = sorted(set(line_map.keys()) & set(ring_map.keys()))
        if not shared_keys:
            continue
        for metric in active_topo_metrics:
            x = [float(line_map[k][metric]) for k in shared_keys]
            y = [float(ring_map[k][metric]) for k in shared_keys]
            comp = compare_paired_methods(x, y, alternative="two-sided")
            row: dict[str, Any] = {
                "num_qubits": nq,
                "method": method,
                "topology_a": f"line_{nq}",
                "topology_b": f"ring_{nq}",
                "metric": metric,
                "n_pairs": comp["n"],
                "median_line": comp["median_x"],
                "median_ring": comp["median_y"],
                "median_diff": comp["median_diff"],
                "wilcoxon_statistic": comp["wilcoxon_statistic"],
                "p_raw": comp["wilcoxon_p_value"],
                "p_holm": comp["wilcoxon_p_value"],
                "rank_biserial_r": comp["rank_biserial_r"],
                "mannwhitney_u": comp["mannwhitney_u"],
                "mannwhitney_p_raw": comp["mannwhitney_p_value"],
                "mannwhitney_p_holm": comp["mannwhitney_p_value"],
                "cliffs_delta": comp["cliffs_delta"],
                "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
            }
            if metric == "tvd":
                row["median_delta_tvd"] = comp["median_diff"]
            rows.append(row)

    _apply_holm_to_rows(rows, group_keys=("num_qubits", "metric"))
    return rows


def _build_failure_modes(unique_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize empirical failure modes (GHZ parity trapping) with Wilson 95% CIs on deduplicated runs."""
    ghz_trapping: list[dict[str, Any]] = []
    grouped_ghz: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in unique_records:
        if str(rec["target"]).startswith("GHZ-"):
            grouped_ghz[(int(rec["num_qubits"]), str(rec["target"]), str(rec["method"]))].append(rec)

    for (nq, target, method), recs in sorted(
        grouped_ghz.items(), key=lambda item: (item[0][0], item[0][1], _method_sort_key(item[0][2]))
    ):
        fids = [float(r["ideal_fidelity"]) for r in recs]
        n_runs = len(fids)
        trapped_05 = sum(1 for f in fids if abs(f - 0.5) <= 0.01)
        near_optimal = sum(1 for f in fids if f >= 0.99)
        trapped_lo, trapped_hi = wilson_score_interval(trapped_05, n_runs, confidence=0.95)
        solved_lo, solved_hi = wilson_score_interval(near_optimal, n_runs, confidence=0.95)
        ghz_trapping.append(
            {
                "num_qubits": nq,
                "target": target,
                "method": method,
                "n_runs": n_runs,
                "trapped_at_0_5_count": trapped_05,
                "trapped_at_0_5_rate": float(trapped_05 / n_runs),
                "trapped_at_0_5_wilson_ci95_low": trapped_lo,
                "trapped_at_0_5_wilson_ci95_high": trapped_hi,
                "trapped_at_0_5_wilson_ci95": [trapped_lo, trapped_hi],
                "near_optimal_ge_0_99_count": near_optimal,
                "near_optimal_ge_0_99_rate": float(near_optimal / n_runs),
                "near_optimal_ge_0_99_wilson_ci95_low": solved_lo,
                "near_optimal_ge_0_99_wilson_ci95_high": solved_hi,
                "near_optimal_ge_0_99_wilson_ci95": [solved_lo, solved_hi],
                "median_fidelity": float(np.median(fids)),
            }
        )

    return {
        "ghz_parity_trapping": ghz_trapping,
    }


def _build_stages_1_to_6_summary(
    stages_audit: dict[str, Any],
    seed: int,
    n_boot: int,
) -> list[dict[str, Any]]:
    stages_dict = stages_audit.get("stages", {})
    summary: list[dict[str, Any]] = []
    for stage_name, stage_data in stages_dict.items():
        runs = stage_data.get("runs", [])
        fids = [float(r["final_best_fidelity"]) for r in runs if "final_best_fidelity" in r]
        depths = [float(r["final_best_depth"]) for r in runs if "final_best_depth" in r]
        evals = [float(r["total_evaluations"]) for r in runs if "total_evaluations" in r]
        targets = list(stage_data.get("targets", []))
        summary.append(
            {
                "stage": stage_name,
                "num_configs": int(stage_data.get("num_configs", len(runs))),
                "num_runs": len(runs),
                "num_targets": len(targets),
                "targets": targets,
                "min_evaluations": int(min(evals)) if evals else 0,
                "median_evaluations": float(np.median(evals)) if evals else 0.0,
                "max_evaluations": int(max(evals)) if evals else 0,
                "stopping_reasons": stage_data.get("stopping_reasons", {}),
                "fidelity": compute_descriptive_stats(fids, seed=seed, n_boot=n_boot) if fids else {},
                "depth": compute_descriptive_stats(depths, seed=seed, n_boot=n_boot) if depths else {},
                "total_evaluations": compute_descriptive_stats(evals, seed=seed, n_boot=n_boot) if evals else {},
            }
        )
    return summary


def _compare_unpaired_mannwhitney(
    x: Sequence[float],
    y: Sequence[float],
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Run two-sided Mann-Whitney U test and Cliff's delta for independent (unpaired) samples."""
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    mw_method = "exact" if (arr_x.size + arr_y.size) <= 16 else "auto"
    mw_res = stats.mannwhitneyu(arr_x, arr_y, alternative=alternative, method=mw_method)
    delta = cliffs_delta(x, y)
    med_x = float(np.median(arr_x))
    med_y = float(np.median(arr_y))
    return {
        "n_a": int(arr_x.size),
        "n_b": int(arr_y.size),
        "median_a": med_x,
        "median_b": med_y,
        "median_diff": float(med_x - med_y),
        "mannwhitney_u": float(mw_res.statistic),
        "p_raw": float(mw_res.pvalue),
        "p_holm": float(mw_res.pvalue),
        "cliffs_delta": delta,
        "cliffs_magnitude": cliffs_delta_magnitude(delta),
    }


def _extract_stage1_survivor_selection(run: dict[str, Any]) -> str | None:
    """Resolve Stage 1 survivor selection from explicit P0.4 audit fields or legacy path tokens."""
    direct = run.get("first_phase_survivor_selection")
    if direct:
        return str(direct).strip().upper()
    phases = run.get("phase_summaries") or []
    if phases:
        p0 = phases[0]
        if p0.get("survivor_selection"):
            return str(p0["survivor_selection"]).strip().upper()
        fp = str(p0.get("result_filepath", ""))
        for part in fp.split("/"):
            if part.startswith("pha=0_"):
                tokens = part.split("_")
                if len(tokens) >= 5:
                    code = tokens[4].lower()
                    code_map = {"ns": "NSGA2", "to": "TOURNAMENT", "ro": "ROULETTE"}
                    if code in code_map:
                        return code_map[code]
    return None


def _extract_stage2_fitness_evaluator(run: dict[str, Any]) -> str | None:
    """Resolve Stage 2 fitness evaluator from explicit P0.4 audit fields or phase_summaries."""
    direct = run.get("final_phase_fitness_evaluator")
    if direct:
        return str(direct).strip().upper()
    phases = run.get("phase_summaries") or []
    if phases and phases[-1].get("fitness_evaluator"):
        return str(phases[-1]["fitness_evaluator"]).strip().upper()
    return None


def _build_stages_1_to_6_mannwhitney(stages_audit: dict[str, Any]) -> dict[str, Any]:
    """Compute exploratory Stage 1-6 Mann-Whitney U tests with Holm-Bonferroni correction & Cliff's delta.

    Includes:
      1. Sequential stage transitions (m=5: S1->S2, ..., S5->S6) on fidelity and depth;
      2. Shared-target sensitivity check for Stage 3 vs. Stage 4 (isolating the 2->3 target shift);
      3. Within-Stage-1 survivor selection contrasts (NSGA2 vs. TOURNAMENT vs. ROULETTE, m=3);
      4. Within-Stage-2 fitness evaluator contrasts (DEFAULT vs. WEIGHTED vs. CNOT_PENALTY, m=3)
         with explicit structural minimum p-value / power-floor disclosure.
    """
    stages_dict: dict[str, Any] = stages_audit.get("stages", {})
    stage_items = list(stages_dict.items())
    stage_metrics = ("final_best_fidelity", "final_best_depth")

    # 1. Sequential transitions (S1 vs S2, ..., S5 vs S6)
    sequential_rows: list[dict[str, Any]] = []
    for idx in range(len(stage_items) - 1):
        name_a, data_a = stage_items[idx]
        name_b, data_b = stage_items[idx + 1]
        runs_a = data_a.get("runs", [])
        runs_b = data_b.get("runs", [])
        for metric in stage_metrics:
            vals_a = [float(r[metric]) for r in runs_a if metric in r]
            vals_b = [float(r[metric]) for r in runs_b if metric in r]
            if not vals_a or not vals_b:
                continue
            comp = _compare_unpaired_mannwhitney(vals_a, vals_b)
            sequential_rows.append(
                {
                    "transition": f"Stage {idx + 1} vs Stage {idx + 2}",
                    "stage_a": name_a,
                    "stage_b": name_b,
                    "metric": metric,
                    **comp,
                }
            )
    _apply_holm_to_rows(sequential_rows, group_keys=("metric",))

    # 2. Shared-target sensitivity check for Stage 3 -> Stage 4
    s3_s4_sensitivity: list[dict[str, Any]] = []
    shared_targets_s3_s4: list[str] = []
    if len(stage_items) >= 4:
        name_s3, data_s3 = stage_items[2]
        name_s4, data_s4 = stage_items[3]
        runs_s3 = data_s3.get("runs", [])
        runs_s4 = data_s4.get("runs", [])
        targets_s3 = {str(r["target"]) for r in runs_s3 if "target" in r}
        targets_s4 = {str(r["target"]) for r in runs_s4 if "target" in r}
        shared_targets_s3_s4 = sorted(targets_s3 & targets_s4)
        if shared_targets_s3_s4:
            filt_s3 = [r for r in runs_s3 if str(r.get("target", "")) in shared_targets_s3_s4]
            filt_s4 = [r for r in runs_s4 if str(r.get("target", "")) in shared_targets_s3_s4]
            for metric in stage_metrics:
                vals_a = [float(r[metric]) for r in filt_s3 if metric in r]
                vals_b = [float(r[metric]) for r in filt_s4 if metric in r]
                if not vals_a or not vals_b:
                    continue
                comp = _compare_unpaired_mannwhitney(vals_a, vals_b)
                s3_s4_sensitivity.append(
                    {
                        "transition": "Stage 3 vs Stage 4 (shared targets)",
                        "stage_a": name_s3,
                        "stage_b": name_s4,
                        "shared_targets": shared_targets_s3_s4,
                        "metric": metric,
                        **comp,
                    }
                )
            _apply_holm_to_rows(s3_s4_sensitivity, group_keys=("metric",))

    # 3. Within-Stage-1 survivor selection (NSGA2 vs TOURNAMENT vs ROULETTE, m=3)
    stage1_rows: list[dict[str, Any]] = []
    if len(stage_items) >= 1:
        s1_runs = stage_items[0][1].get("runs", [])
        by_surv: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in s1_runs:
            surv = _extract_stage1_survivor_selection(r)
            if surv is not None:
                by_surv[surv].append(r)
        s1_pairs = (
            ("NSGA2", "TOURNAMENT"),
            ("NSGA2", "ROULETTE"),
            ("TOURNAMENT", "ROULETTE"),
        )
        for grp_a, grp_b in s1_pairs:
            if grp_a not in by_surv or grp_b not in by_surv:
                continue
            for metric in stage_metrics:
                vals_a = [float(r[metric]) for r in by_surv[grp_a] if metric in r]
                vals_b = [float(r[metric]) for r in by_surv[grp_b] if metric in r]
                if not vals_a or not vals_b:
                    continue
                comp = _compare_unpaired_mannwhitney(vals_a, vals_b)
                stage1_rows.append(
                    {
                        "group_a": grp_a,
                        "group_b": grp_b,
                        "metric": metric,
                        **comp,
                    }
                )
        _apply_holm_to_rows(stage1_rows, group_keys=("metric",))

    # 4. Within-Stage-2 fitness evaluators (DEFAULT vs WEIGHTED vs CNOT_PENALTY, m=3)
    stage2_rows: list[dict[str, Any]] = []
    stage2_power_floor: dict[str, Any] = {}
    if len(stage_items) >= 2:
        s2_runs = stage_items[1][1].get("runs", [])
        by_eval: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in s2_runs:
            ev = _extract_stage2_fitness_evaluator(r)
            if ev is not None:
                by_eval[ev].append(r)
        s2_pairs = (
            ("DEFAULT", "WEIGHTED"),
            ("DEFAULT", "CNOT_PENALTY"),
            ("WEIGHTED", "CNOT_PENALTY"),
        )
        for grp_a, grp_b in s2_pairs:
            if grp_a not in by_eval or grp_b not in by_eval:
                continue
            for metric in stage_metrics:
                vals_a = [float(r[metric]) for r in by_eval[grp_a] if metric in r]
                vals_b = [float(r[metric]) for r in by_eval[grp_b] if metric in r]
                if not vals_a or not vals_b:
                    continue
                comp = _compare_unpaired_mannwhitney(vals_a, vals_b)
                stage2_rows.append(
                    {
                        "group_a": grp_a,
                        "group_b": grp_b,
                        "metric": metric,
                        **comp,
                    }
                )
        _apply_holm_to_rows(stage2_rows, group_keys=("metric",))

        group_sizes = [len(by_eval[k]) for k in ("DEFAULT", "WEIGHTED", "CNOT_PENALTY") if k in by_eval]
        if len(group_sizes) >= 2:
            n1 = group_sizes[0]
            n2 = group_sizes[1]
            m_s2 = len({(r["group_a"], r["group_b"]) for r in stage2_rows}) or 3
            min_p_raw = 2.0 / math.comb(n1 + n2, n1)
            min_p_holm = min(1.0, m_s2 * min_p_raw)
            stage2_power_floor = {
                "n_per_group": group_sizes,
                "num_comparisons": m_s2,
                "min_attainable_p_raw": float(min_p_raw),
                "min_attainable_p_holm": float(min_p_holm),
                "cannot_reach_alpha_005_after_holm": bool(min_p_holm >= 0.05),
                "power_note": (
                    f"At n1={n1}, n2={n2}, the minimum mathematically attainable two-sided "
                    f"Mann-Whitney p_raw is 2/C({n1 + n2},{n1}) = {min_p_raw:.4f}, imposing "
                    f"a structural Holm floor p_holm >= {m_s2} * {min_p_raw:.4f} = {min_p_holm:.4f} "
                    f"even under complete separation (|delta| = 1.0)."
                ),
            }

    return {
        "sequential_transitions": sequential_rows,
        "stage3_to_stage4_shared_targets_sensitivity": s3_s4_sensitivity,
        "stage3_to_stage4_shared_targets": shared_targets_s3_s4,
        "within_stage1_survivor_selection": stage1_rows,
        "within_stage2_fitness_evaluators": stage2_rows,
        "stage2_power_floor": stage2_power_floor,
    }


def _write_csv_summary(
    descriptive_by_stratum: list[dict[str, Any]],
    csv_path: Path,
) -> None:
    fieldnames = [
        "num_qubits",
        "target",
        "method",
        "topology",
        "metric",
        "n",
        "mean",
        "std",
        "median",
        "iqr",
        "q25",
        "q75",
        "min",
        "max",
        "ci95_low",
        "ci95_high",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for stratum in descriptive_by_stratum:
            for metric in METRICS:
                if metric not in stratum["metrics"]:
                    continue
                stats_row = stratum["metrics"][metric]
                writer.writerow(
                    {
                        "num_qubits": stratum["num_qubits"],
                        "target": stratum["target"],
                        "method": stratum["method"],
                        "topology": stratum["topology"],
                        "metric": metric,
                        **stats_row,
                    }
                )


def _escape_latex(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _fmt_med_iqr(stats_dict: dict[str, float], decimals: int = 3) -> str:
    med = stats_dict["median"]
    iqr = stats_dict["iqr"]
    return f"{med:.{decimals}f} [{iqr:.{decimals}f}]"


def _fmt_p(p_val: float) -> str:
    if p_val < 1e-4:
        return "$<10^{-4}$"
    if p_val < 0.001:
        return f"{p_val:.4f}"
    return f"{p_val:.3f}"


def _fmt_method(method: str) -> str:
    return METHOD_LATEX_LABELS.get(method, _escape_latex(method))


def _generate_latex_tables(summary: dict[str, Any]) -> str:
    """Render Springer Nature (sn-jnl.cls) LaTeX tables using exclusively \\toprule, \\midrule, \\botrule."""
    lines: list[str] = [
        "% Auto-generated by src/gaes4qco/statistical_analysis.py",
        "% Springer Nature sn-jnl.cls table conventions: \\toprule, \\midrule, \\botrule only.",
        "",
    ]

    # Table 1: Stages 1-6 Ablation Audit
    lines.extend(
        [
            "% =============================================================================",
            "% Table 1: Stages 1-6 Historical Ablation Audit (4-qubit benchmark suite)",
            "% =============================================================================",
            "\\begin{table}[h]",
            "\\caption{Summary of the six-stage ablation audit (Stages 1--6) on 4-qubit target circuits, reporting run counts, target counts, evaluation ranges, and median [IQR] final ideal fidelity and logical depth.}\\label{tab:stages_1_to_6}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lccccc}",
            "\\toprule",
            "Stage & Runs ($n$) & Targets & Evaluations (Min--Max) & Ideal Fidelity (Med [IQR]) & Logical Depth (Med [IQR]) \\\\",
            "\\midrule",
        ]
    )
    for idx, st in enumerate(summary["stages_1_to_6_summary"], start=1):
        stage_label = f"Stage {idx}"
        fid_str = _fmt_med_iqr(st["fidelity"], 4) if st["fidelity"] else "--"
        depth_str = _fmt_med_iqr(st["depth"], 1) if st["depth"] else "--"
        ev_min = int(st.get("min_evaluations", 0))
        ev_max = int(st.get("max_evaluations", 0))
        if ev_max > 0:
            eval_str = f"{ev_min:,}--{ev_max:,}" if ev_min != ev_max else f"{ev_min:,}"
        else:
            eval_str = "--"
        n_runs = int(st.get("num_runs", st.get("num_configs", 0)))
        lines.append(
            f"{stage_label} & {n_runs} & {st['num_targets']} & {eval_str} & {fid_str} & {depth_str} \\\\"
        )
    lines.extend(
        [
            "\\botrule",
            "\\end{tabular*}",
            "\\end{table}",
            "",
        ]
    )

    # Table 2: Multi-Scale Descriptive Summary (4, 5, 6 qubits)
    scale_rows = summary["descriptive_by_scale"]
    has_noisy_fid = bool(scale_rows) and all("noisy_fidelity" in r["metrics"] for r in scale_rows)
    if has_noisy_fid:
        col_spec = "clcccccc"
        header_cols = (
            "Qubits & Method & Ideal Fidelity & Noisy Fidelity & Noisy TVD & "
            "Log. Depth & Routed CX & SWAPs \\\\"
        )
    else:
        col_spec = "clccccc"
        header_cols = "Qubits & Method & Ideal Fidelity & Noisy TVD & Log. Depth & Routed CX & SWAPs \\\\"

    lines.extend(
        [
            "% =============================================================================",
            "% Table 2: Multi-Scale Performance Across 4, 5, and 6 Qubits",
            "% =============================================================================",
            "\\begin{table}[h]",
            "\\caption{Multi-scale descriptive performance across 4-, 5-, and 6-qubit benchmarks (median [IQR]). Topology-invariant noiseless metrics (Ideal Fidelity, Logical Depth) are computed over $n = 132$ unique evolutionary runs per method ($60/36/36$ at $4/5/6$ qubits); topology-dependent noisy metrics (Noisy Fidelity, Noisy TVD, Routed CX, SWAPs) are pooled across $\\mathrm{line}_n$ and $\\mathrm{ring}_n$ ($n = 264$ evaluations per method; $120/72/72$ per scale).}\\label{tab:multiscale_summary}",
            f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep\\fill}}{col_spec}}}",
            "\\toprule",
            header_cols,
            "\\midrule",
        ]
    )
    prev_q: int | None = None
    for row in scale_rows:
        nq = int(row["num_qubits"])
        if prev_q is not None and nq != prev_q:
            lines.append("\\midrule")
        prev_q = nq
        m = row["metrics"]
        if has_noisy_fid:
            lines.append(
                f"{nq} & {_fmt_method(str(row['method']))} & "
                f"{_fmt_med_iqr(m['ideal_fidelity'], 3)} & "
                f"{_fmt_med_iqr(m['noisy_fidelity'], 3)} & "
                f"{_fmt_med_iqr(m['tvd'], 3)} & "
                f"{_fmt_med_iqr(m['logical_depth'], 1)} & "
                f"{_fmt_med_iqr(m['routed_cx_count'], 1)} & "
                f"{_fmt_med_iqr(m['swap_count'], 1)} \\\\"
            )
        else:
            lines.append(
                f"{nq} & {_fmt_method(str(row['method']))} & "
                f"{_fmt_med_iqr(m['ideal_fidelity'], 3)} & "
                f"{_fmt_med_iqr(m['tvd'], 3)} & "
                f"{_fmt_med_iqr(m['logical_depth'], 1)} & "
                f"{_fmt_med_iqr(m['routed_cx_count'], 1)} & "
                f"{_fmt_med_iqr(m['swap_count'], 1)} \\\\"
            )
    lines.extend(
        [
            "\\botrule",
            "\\end{tabular*}",
            "\\end{table}",
            "",
        ]
    )

    # Table 3: Per-Target Median Noisy TVD on Ring Topology vs Seed-Matched Qiskit (opt=3)
    lines.extend(
        [
            "% =============================================================================",
            "% Table 3: Per-Target Median Noisy TVD on Ring Topology vs Qiskit (opt=3)",
            "% =============================================================================",
            "\\begin{table}[h]",
            "\\caption{Median noisy TVD on ring topologies ($\\mathrm{ring}_n$, 32,768 shots) across all ten multi-scale targets, alongside per-target seed medians of the Qiskit \\texttt{transpile(opt\\_level=3)} baseline.}\\label{tab:per_target_tvd}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccccc}",
            "\\toprule",
            "Target & Adaptive GA & Static GA & Coupled GA & (1+1)-ES & Random & Qiskit L3 \\\\",
            "\\midrule",
        ]
    )
    tvd_lookup: dict[tuple[str, str], float] = {}
    targets_ordered: list[tuple[int, str]] = []
    seen_targets: set[str] = set()
    for stratum in summary["descriptive_by_stratum"]:
        if str(stratum["topology"]).startswith("ring_"):
            t = str(stratum["target"])
            tvd_lookup[(t, str(stratum["method"]))] = float(stratum["metrics"]["tvd"]["median"])
            if t not in seen_targets:
                seen_targets.add(t)
                targets_ordered.append((int(stratum["num_qubits"]), t))
    targets_ordered.sort()

    qiskit_medians = aggregate_qiskit_medians(summary["qiskit_baselines"], metric="tvd")
    qiskit_ring_opt3: dict[str, float] = {}
    for (target, topo, opt_level), med_val in qiskit_medians.items():
        if opt_level == 3 and topo.startswith("ring_"):
            qiskit_ring_opt3[target] = med_val

    for _, target in targets_ordered:
        vals = [
            f"{tvd_lookup[(target, m)]:.3f}" if (target, m) in tvd_lookup else "--"
            for m in METHOD_ORDER
        ]
        q_val = f"{qiskit_ring_opt3[target]:.3f}" if target in qiskit_ring_opt3 else "--"
        lines.append(f"{_escape_latex(target)} & {' & '.join(vals)} & {q_val} \\\\")
    lines.extend(
        [
            "\\botrule",
            "\\end{tabular*}",
            "\\end{table}",
            "",
        ]
    )

    # Table 4: Global Paired Non-Parametric Hypothesis Tests (4-6q aggregated, n = 132 runs)
    lines.extend(
        [
            "% =============================================================================",
            "% Table 4: Global Paired Wilcoxon Signed-Rank Tests with Holm-Bonferroni, r_rb & Cliff's Delta",
            "% =============================================================================",
            "\\begin{table}[h]",
            "\\caption{Global seed-paired Wilcoxon signed-rank tests across all 4--6 qubit targets ($n = 132$ independent paired runs; $60/36/36$ at $4/5/6$ qubits), with $\\Delta\\mathrm{Med}(A, B) := \\mathrm{median}_i(A_i - B_i)$, Holm--Bonferroni adjusted $p_{\\mathrm{Holm}}$, matched-pairs rank-biserial correlation $r_{\\mathrm{rb}}$, and Cliff's $\\delta$. Topology-dependent metrics (Noisy Fidelity, Noisy TVD) are averaged across $\\mathrm{line}_n$ and $\\mathrm{ring}_n$ within each run for both evolutionary methods and seed-matched Qiskit (opt=3). Holm families pool $m = 10$ EA pairs for Ideal Fidelity and $m = 15$ contrasts (10 EA $+$ 5 Qiskit) for Noisy Fidelity and Noisy TVD.}\\label{tab:paired_tests}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llccccc}",
            "\\toprule",
            "Comparison ($A$ vs.\\ $B$) & Metric & $\\Delta\\mathrm{Med}$ & $p_{\\mathrm{raw}}$ & $p_{\\mathrm{Holm}}$ & $r_{\\mathrm{rb}}$ & Cliff's $\\delta$ \\\\",
            "\\midrule",
        ]
    )
    metric_display = {
        "ideal_fidelity": "Ideal Fidelity",
        "noisy_fidelity": "Noisy Fidelity",
        "tvd": "Noisy TVD",
    }
    key_metrics = ("ideal_fidelity", "noisy_fidelity", "tvd")
    for row in summary["paired_comparisons_global"]:
        if row["metric"] not in key_metrics:
            continue
        comp_label = f"{_fmt_method(str(row['method_a']))} vs.\\ {_fmt_method(str(row['method_b']))}"
        metric_label = metric_display[str(row["metric"])]
        lines.append(
            f"{comp_label} & {metric_label} & "
            f"{float(row['median_diff']):+.4f} & "
            f"{_fmt_p(float(row['p_raw']))} & "
            f"{_fmt_p(float(row['p_holm']))} & "
            f"{float(row['rank_biserial_r']):+.3f} & "
            f"{float(row['cliffs_delta']):+.3f} ({row['cliffs_magnitude']}) \\\\"
        )
    lines.append("\\midrule")
    for row in summary["qiskit_opt3_comparisons_global"]:
        if row["metric"] not in ("noisy_fidelity", "tvd"):
            continue
        comp_label = f"{_fmt_method(str(row['method_a']))} vs.\\ Qiskit (opt=3)"
        metric_label = metric_display[str(row["metric"])]
        lines.append(
            f"{comp_label} & {metric_label} & "
            f"{float(row['median_diff']):+.4f} & "
            f"{_fmt_p(float(row['p_raw']))} & "
            f"{_fmt_p(float(row['p_holm']))} & "
            f"{float(row['rank_biserial_r']):+.3f} & "
            f"{float(row['cliffs_delta']):+.3f} ({row['cliffs_magnitude']}) \\\\"
        )
    lines.extend(
        [
            "\\botrule",
            "\\end{tabular*}",
            "\\end{table}",
            "",
        ]
    )

    return "\n".join(lines)


def summarize_analytic_canonical_baselines(
    records: Sequence[dict[str, Any]],
    seed: int = 42,
    n_boot: int = 2000,
) -> list[dict[str, Any]]:
    """Aggregate P1.1a analytic canonical baseline records by (num_qubits, target, topology, optimization_level)."""
    grouped: dict[tuple[int, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (
            int(rec["num_qubits"]),
            str(rec["target"]),
            str(rec["topology"]),
            int(rec.get("optimization_level", 3)),
        )
        grouped[key].append(rec)

    rows: list[dict[str, Any]] = []
    metric_names = (
        "ideal_fidelity",
        "logical_depth",
        "logical_cx_count",
        "physical_depth",
        "routed_cx_count",
        "swap_count",
        "tvd",
        "noisy_fidelity",
    )
    for (nq, target, topology, opt_level), items in sorted(grouped.items()):
        metrics_out: dict[str, Any] = {}
        for m in metric_names:
            vals = [float(it[m]) for it in items if it.get(m) is not None]
            if vals:
                metrics_out[m] = compute_descriptive_stats(vals, seed=seed, n_boot=n_boot)
        rows.append({
            "num_qubits": nq,
            "target": target,
            "method": "Analytic_Canonical",
            "topology": topology,
            "optimization_level": opt_level,
            "n_seeds": len(items),
            "metrics": metrics_out,
        })
    return rows


def summarize_haar_generalization_panel(
    panel_payload: dict[str, Any],
) -> dict[str, Any]:
    """
    Summarize P1.1c 5-seed Haar generalization panel hierarchically:
    compute per-(scale, method, topology, state_seed) seed medians first, then
    aggregate across distinct Haar state medians (never pooling seeds x states).
    """
    ea_records = list(panel_payload.get("ea_records", panel_payload.get("records", [])))
    qiskit_records = list(panel_payload.get("qiskit_records", []))
    combined = ea_records + qiskit_records

    state_grouped: dict[tuple[int, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in combined:
        state_seed = rec.get("state_seed")
        if state_seed is None:
            continue
        key = (
            int(rec["num_qubits"]),
            str(rec["method"]),
            str(rec["topology"]),
            int(state_seed),
        )
        state_grouped[key].append(rec)

    panel_metrics = (
        "ideal_fidelity",
        "noisy_fidelity",
        "tvd",
        "routed_cx_count",
        "swap_count",
        "noisy_fidelity_opt0",
        "tvd_opt0",
    )
    per_state_medians: list[dict[str, Any]] = []
    cross_grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)

    for (nq, method, topology, state_seed), items in sorted(state_grouped.items()):
        med_metrics: dict[str, float] = {}
        for m in panel_metrics:
            vals = [float(it[m]) for it in items if it.get(m) is not None]
            if vals:
                med_metrics[m] = float(np.median(vals))
        row = {
            "num_qubits": nq,
            "method": method,
            "topology": topology,
            "state_seed": state_seed,
            "n_optimizer_seeds": len(items),
            "medians": med_metrics,
        }
        per_state_medians.append(row)
        cross_grouped[(nq, method, topology)].append(row)

    cross_state_summary: list[dict[str, Any]] = []
    for (nq, method, topology), state_rows in sorted(cross_grouped.items()):
        summary_metrics: dict[str, dict[str, float]] = {}
        for m in panel_metrics:
            vals = [float(sr["medians"][m]) for sr in state_rows if m in sr["medians"]]
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            q25 = float(np.percentile(arr, 25))
            q75 = float(np.percentile(arr, 75))
            summary_metrics[m] = {
                "n_states": float(arr.size),
                "median": float(np.median(arr)),
                "iqr": float(q75 - q25),
                "q25": q25,
                "q75": q75,
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }
        cross_state_summary.append({
            "num_qubits": nq,
            "method": method,
            "topology": topology,
            "n_haar_states": len(state_rows),
            "metrics": summary_metrics,
        })

    return {
        "tier": panel_payload.get("metadata", {}).get("tier"),
        "per_state_medians": per_state_medians,
        "cross_state_summary": cross_state_summary,
    }


def run_statistical_analysis(
    stage7_path: Path,
    qiskit_path: Path,
    stages_audit_path: Path,
    output_dir: Path,
    seed: int = 42,
    n_boot: int = 2000,
    analytic_canonical_path: Path | None = None,
    haar_panel_path: Path | None = None,
) -> dict[str, Any]:
    """Execute full non-parametric multi-scale statistical analysis and write JSON, CSV, and LaTeX outputs."""
    with stage7_path.open("r", encoding="utf-8") as f:
        stage7_data = json.load(f)
    with qiskit_path.open("r", encoding="utf-8") as f:
        qiskit_data = json.load(f)
    with stages_audit_path.open("r", encoding="utf-8") as f:
        stages_audit_data = json.load(f)

    records: list[dict[str, Any]] = list(stage7_data["records"])
    unique_records: list[dict[str, Any]] = _deduplicate_noiseless_records(records)
    qiskit_records: list[dict[str, Any]] = list(qiskit_data["records"])
    available_metrics = _available_metrics(records, METRICS)

    descriptive_by_stratum = _build_descriptive_by_stratum(records, seed=seed, n_boot=n_boot)
    descriptive_by_scale = _build_descriptive_by_group(
        records,
        group_fields=("num_qubits", "method"),
        seed=seed,
        n_boot=n_boot,
        unique_records=unique_records,
    )
    descriptive_by_scale_topology = _build_descriptive_by_group(
        records,
        group_fields=("num_qubits", "method", "topology"),
        seed=seed,
        n_boot=n_boot,
        unique_records=unique_records,
    )
    descriptive_global = _build_descriptive_by_group(
        records,
        group_fields=("method",),
        seed=seed,
        n_boot=n_boot,
        unique_records=unique_records,
    )

    # Build EA paired comparisons and Qiskit_opt3 comparisons, then apply joint Holm pooling
    paired_by_stratum = _build_paired_comparisons(
        records,
        group_fields=("num_qubits", "target", "topology"),
        align_fields=("seed",),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_by_stratum = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=("num_qubits", "target", "topology"),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_by_stratum + qiskit_opt3_by_stratum,
        group_keys=("num_qubits", "target", "topology", "metric"),
    )

    paired_by_scale = _build_paired_comparisons(
        records,
        group_fields=("num_qubits",),
        align_fields=("target", "seed"),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_by_scale = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=("num_qubits",),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_by_scale + qiskit_opt3_by_scale,
        group_keys=("num_qubits", "metric"),
    )

    paired_by_scale_topology = _build_paired_comparisons(
        records,
        group_fields=("num_qubits", "topology"),
        align_fields=("target", "seed"),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_by_scale_topology = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=("num_qubits", "topology"),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_by_scale_topology + qiskit_opt3_by_scale_topology,
        group_keys=("num_qubits", "topology", "metric"),
    )

    paired_by_topology = _build_paired_comparisons(
        records,
        group_fields=("topology_family",),
        align_fields=("num_qubits", "target", "seed"),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_by_topology = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=("topology_family",),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_by_topology + qiskit_opt3_by_topology,
        group_keys=("topology_family", "metric"),
    )

    paired_global = _build_paired_comparisons(
        records,
        group_fields=(),
        align_fields=("num_qubits", "target", "seed"),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_global = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=(),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_global + qiskit_opt3_global,
        group_keys=("metric",),
    )

    topology_comparisons = _build_topology_comparisons(records)
    failure_modes = _build_failure_modes(unique_records)
    stages_1_to_6_summary = _build_stages_1_to_6_summary(stages_audit_data, seed=seed, n_boot=n_boot)
    stages_1_to_6_mannwhitney = _build_stages_1_to_6_mannwhitney(stages_audit_data)

    qiskit_pairing_mode = (
        str(qiskit_opt3_global[0]["qiskit_pairing_mode"])
        if qiskit_opt3_global
        else "none"
    )

    summary: dict[str, Any] = {
        "metadata": {
            "stage7_unique_runs": len(unique_records),
            "stage7_records": len(records),
            "qiskit_records": len(qiskit_records),
            "qiskit_pairing_mode": qiskit_pairing_mode,
            "stages_1_to_6_count": len(stages_1_to_6_summary),
            "metrics": list(METRICS),
            "available_metrics": list(available_metrics),
            "noiseless_metrics": list(NOISELESS_METRICS),
            "topology_metrics": list(TOPOLOGY_METRICS),
            "paired_method_comparison_count": len(PAIRED_METHOD_COMPARISONS),
            "median_diff_definition": "Delta Med(A, B) := median_i(A_i - B_i)",
            "bootstrap_seed": seed,
            "bootstrap_resamples": n_boot,
            "num_strata": len(descriptive_by_stratum),
        },
        "descriptive_by_stratum": descriptive_by_stratum,
        "descriptive_by_scale": descriptive_by_scale,
        "descriptive_by_scale_topology": descriptive_by_scale_topology,
        "descriptive_global": descriptive_global,
        "qiskit_baselines": qiskit_records,
        "paired_comparisons_by_stratum": paired_by_stratum,
        "paired_comparisons_by_scale": paired_by_scale,
        "paired_comparisons_by_scale_topology": paired_by_scale_topology,
        "paired_comparisons_by_topology": paired_by_topology,
        "paired_comparisons_global": paired_global,
        "qiskit_opt3_comparisons_by_stratum": qiskit_opt3_by_stratum,
        "qiskit_opt3_comparisons_by_scale": qiskit_opt3_by_scale,
        "qiskit_opt3_comparisons_by_scale_topology": qiskit_opt3_by_scale_topology,
        "qiskit_opt3_comparisons_by_topology": qiskit_opt3_by_topology,
        "qiskit_opt3_comparisons_global": qiskit_opt3_global,
        "topology_comparisons": topology_comparisons,
        "failure_modes": failure_modes,
        "stages_1_to_6_summary": stages_1_to_6_summary,
        "stages_1_to_6_mannwhitney": stages_1_to_6_mannwhitney,
    }

    if analytic_canonical_path is None:
        candidate_canon = stage7_path.parent / "analytic_canonical_baselines.json"
        if candidate_canon.exists():
            analytic_canonical_path = candidate_canon
    if haar_panel_path is None:
        candidate_haar = stage7_path.parent / "haar_generalization_panel.json"
        if candidate_haar.exists():
            haar_panel_path = candidate_haar

    if analytic_canonical_path is not None and analytic_canonical_path.exists():
        with analytic_canonical_path.open("r", encoding="utf-8") as f:
            canon_data = json.load(f)
        summary["analytic_canonical_summary"] = summarize_analytic_canonical_baselines(
            list(canon_data.get("records", [])),
            seed=seed,
            n_boot=n_boot,
        )
    if haar_panel_path is not None and haar_panel_path.exists():
        with haar_panel_path.open("r", encoding="utf-8") as f:
            haar_data = json.load(f)
        summary["haar_generalization_summary"] = summarize_haar_generalization_panel(haar_data)

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "statistical_summary.json"
    csv_path = output_dir / "statistical_summary.csv"
    latex_path = output_dir / "latex_tables.tex"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_csv_summary(descriptive_by_stratum, csv_path)
    latex_path.write_text(_generate_latex_tables(summary), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-scale non-parametric statistical analysis for GAES4QCO."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/paper_natcomp"),
        help="Directory containing Phase 3 JSONs and where outputs will be written.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Number of bootstrap resamples.")
    args = parser.parse_args()

    results_dir: Path = args.results_dir
    run_statistical_analysis(
        stage7_path=results_dir / "stage7_noisy_evaluation.json",
        qiskit_path=results_dir / "qiskit_deterministic_baselines.json",
        stages_audit_path=results_dir / "stages_1_to_6_audit.json",
        output_dir=results_dir,
        seed=args.seed,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
