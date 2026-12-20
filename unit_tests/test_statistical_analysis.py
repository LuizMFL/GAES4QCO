from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from statistical_analysis import (
    METRICS,
    NOISELESS_METRICS,
    PAIRED_METHOD_COMPARISONS,
    QISKIT_METRIC_MAP,
    TOPOLOGY_METRICS,
    _build_stages_1_to_6_mannwhitney,
    _deduplicate_noiseless_records,
    aggregate_qiskit_medians,
    cliffs_delta,
    compare_against_scalar,
    compare_paired_methods,
    compute_descriptive_stats,
    holm_bonferroni,
    rank_biserial_correlation,
    run_statistical_analysis,
    wilson_score_interval,
)


def test_compute_descriptive_stats_known_values_and_determinism() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    stats_a = compute_descriptive_stats(values, seed=42, n_boot=2000)
    stats_b = compute_descriptive_stats(values, seed=42, n_boot=2000)

    expected_keys = {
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
    }
    assert set(stats_a.keys()) == expected_keys
    assert stats_a == stats_b  # deterministic bootstrap with fixed seed

    assert stats_a["n"] == 10
    assert math.isclose(stats_a["mean"], 5.5, rel_tol=1e-9)
    assert math.isclose(stats_a["std"], float(np.std(values, ddof=1)), rel_tol=1e-9)
    assert math.isclose(stats_a["median"], 5.5, rel_tol=1e-9)
    assert math.isclose(stats_a["q25"], 3.25, rel_tol=1e-9)
    assert math.isclose(stats_a["q75"], 7.75, rel_tol=1e-9)
    assert math.isclose(stats_a["iqr"], 4.5, rel_tol=1e-9)
    assert math.isclose(stats_a["min"], 1.0, rel_tol=1e-9)
    assert math.isclose(stats_a["max"], 10.0, rel_tol=1e-9)
    assert stats_a["min"] <= stats_a["ci95_low"] <= stats_a["median"] <= stats_a["ci95_high"] <= stats_a["max"]


def test_compute_descriptive_stats_constant_and_singleton() -> None:
    const_stats = compute_descriptive_stats([0.5, 0.5, 0.5, 0.5], seed=42, n_boot=500)
    assert const_stats["n"] == 4
    assert const_stats["std"] == 0.0
    assert const_stats["iqr"] == 0.0
    assert const_stats["ci95_low"] == 0.5
    assert const_stats["ci95_high"] == 0.5

    single_stats = compute_descriptive_stats([3.14], seed=42, n_boot=500)
    assert single_stats["n"] == 1
    assert single_stats["std"] == 0.0
    assert single_stats["median"] == 3.14
    assert single_stats["ci95_low"] == 3.14
    assert single_stats["ci95_high"] == 3.14

    with pytest.raises(ValueError):
        compute_descriptive_stats([])


def test_cliffs_delta_bounds_symmetry_and_exact_values() -> None:
    x = [10.0, 20.0, 30.0]
    y = [1.0, 2.0, 3.0]
    assert cliffs_delta(x, y) == 1.0
    assert cliffs_delta(y, x) == -1.0
    assert cliffs_delta(x, x) == 0.0

    # Mixed overlap: x=[1, 3, 5], y=[2, 4, 6]
    # Pairs x>y: (3,2), (5,2), (5,4) -> 3; x<y: 6 -> (3-6)/9 = -1/3
    d = cliffs_delta([1.0, 3.0, 5.0], [2.0, 4.0, 6.0])
    assert -1.0 <= d <= 1.0
    assert math.isclose(d, -1.0 / 3.0, rel_tol=1e-9)

    with pytest.raises(ValueError):
        cliffs_delta([], [1.0])
    with pytest.raises(ValueError):
        cliffs_delta([1.0], [])


def test_holm_bonferroni_preserves_order_and_monotonicity() -> None:
    raw = [0.04, 0.01, 0.03, 0.20]
    # Sorted: 0.01 (idx 1) * 4 = 0.04
    #         0.03 (idx 2) * 3 = 0.09
    #         0.04 (idx 0) * 2 = 0.08 -> step-down max(0.09, 0.08) = 0.09
    #         0.20 (idx 3) * 1 = 0.20
    adjusted = holm_bonferroni(raw)
    assert len(adjusted) == len(raw)
    assert math.isclose(adjusted[1], 0.04, rel_tol=1e-9)
    assert math.isclose(adjusted[2], 0.09, rel_tol=1e-9)
    assert math.isclose(adjusted[0], 0.09, rel_tol=1e-9)
    assert math.isclose(adjusted[3], 0.20, rel_tol=1e-9)
    assert all(0.0 <= p <= 1.0 for p in adjusted)
    assert all(adj >= orig for adj, orig in zip(adjusted, raw))

    # Clamping at 1.0 and empty list
    assert holm_bonferroni([0.8, 0.6]) == [1.0, 1.0]
    assert holm_bonferroni([]) == []


def test_compare_paired_methods_degenerate_all_zero_differences() -> None:
    x = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    y = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    res = compare_paired_methods(x, y, alternative="two-sided")

    assert res["statistic"] == 0.0
    assert res["p_value"] == 1.0
    assert res["wilcoxon_statistic"] == 0.0
    assert res["wilcoxon_p_value"] == 1.0
    assert res["rank_biserial_r"] == 0.0
    assert res["cliffs_delta"] == 0.0
    assert 0.0 <= res["mannwhitney_p_value"] <= 1.0
    assert res["n"] == 6


def test_rank_biserial_correlation_exact_ties_and_zero_diffs() -> None:
    # All positive differences -> +1.0; all negative -> -1.0; all zero -> 0.0
    assert rank_biserial_correlation([2.0, 3.0, 4.0], [1.0, 1.0, 1.0]) == 1.0
    assert rank_biserial_correlation([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]) == -1.0
    assert rank_biserial_correlation([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0

    # Mixed differences with zero diff dropped and tied |diff|:
    # diffs = [0.0, +1.0, -1.0, +3.0] -> nz = [+1, -1, +3]
    # |nz| = [1, 1, 3] -> mid-ranks = [1.5, 1.5, 3.0]
    # W+ = 1.5 + 3.0 = 4.5, W- = 1.5, denom = 3*4/2 = 6.0 -> r_rb = 3.0 / 6.0 = 0.5
    r_rb = rank_biserial_correlation([5.0, 2.0, 1.0, 6.0], [5.0, 1.0, 2.0, 3.0])
    assert math.isclose(r_rb, 0.5, rel_tol=1e-12)

    with pytest.raises(ValueError):
        rank_biserial_correlation([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        rank_biserial_correlation([], [])


def test_wilson_score_interval_bounds_and_extremes() -> None:
    lo_zero, hi_zero = wilson_score_interval(0, 12, confidence=0.95)
    assert math.isclose(lo_zero, 0.0, abs_tol=1e-12)
    assert 0.20 < hi_zero < 0.30

    lo_all, hi_all = wilson_score_interval(12, 12, confidence=0.95)
    assert 0.70 < lo_all < 0.80
    assert math.isclose(hi_all, 1.0, abs_tol=1e-12)

    lo_half, hi_half = wilson_score_interval(6, 12, confidence=0.95)
    assert math.isclose(lo_half + hi_half, 1.0, rel_tol=1e-12)
    assert 0.0 <= lo_half < 0.5 < hi_half <= 1.0

    with pytest.raises(ValueError):
        wilson_score_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_score_interval(13, 12)


def test_compare_paired_methods_significant_difference_and_validation() -> None:
    x = [0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00]
    y = [0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.50]
    res = compare_paired_methods(x, y, alternative="two-sided")

    assert res["p_value"] < 0.01
    assert res["mannwhitney_p_value"] < 0.01
    assert res["cliffs_delta"] == 1.0
    assert math.isclose(res["median_diff"], 0.5, rel_tol=1e-9)

    # Against scalar baseline (including degenerate identical scalar)
    scalar_deg = compare_against_scalar([0.25, 0.25, 0.25, 0.25], 0.25)
    assert scalar_deg["p_value"] == 1.0
    assert scalar_deg["statistic"] == 0.0
    assert scalar_deg["cliffs_delta"] == 0.0

    scalar_sig = compare_against_scalar(x, 0.50)
    assert scalar_sig["p_value"] < 0.01
    assert scalar_sig["cliffs_delta"] == 1.0

    with pytest.raises(ValueError):
        compare_paired_methods([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        compare_paired_methods([], [])


def test_run_statistical_analysis_on_synthetic_fixture(tmp_path: Path) -> None:
    import json

    stage7_records = []
    methods = [
        "MultiPhase_AdaptiveGA",
        "MultiPhase_StaticGA",
        "SinglePhase_CoupledGA",
        "OnePlusOneES",
        "RandomSearch",
    ]
    offsets = {
        "MultiPhase_AdaptiveGA": 0.95,
        "MultiPhase_StaticGA": 0.85,
        "SinglePhase_CoupledGA": 0.80,
        "OnePlusOneES": 0.90,
        "RandomSearch": 0.40,
    }
    for seed in [100, 101, 102, 103, 104, 105]:
        for topo in ["line_4", "ring_4"]:
            topo_penalty = 0.02 if topo == "line_4" else 0.0
            for method in methods:
                fid = offsets[method] + (seed - 100) * 0.001
                tvd = max(0.01, 1.0 - fid + topo_penalty)
                tvd_exact = max(0.008, tvd - 0.002)
                noisy_fid = max(0.05, min(0.99, fid - 0.05 - topo_penalty))
                stage7_records.append(
                    {
                        "num_qubits": 4,
                        "target": "GHZ-4",
                        "method": method,
                        "seed": seed,
                        "topology": topo,
                        "budget": 20000,
                        "ideal_fidelity": fid,
                        "noisy_fidelity": noisy_fid,
                        "total_evaluations": 20000,
                        "final_stopping_reason": "max_evaluations_reached",
                        "logical_depth": 10,
                        "physical_depth": 14 if topo == "line_4" else 12,
                        "cx_count": 3,
                        "routed_cx_count": 4 if topo == "line_4" else 3,
                        "swap_count": 1 if topo == "line_4" else 0,
                        "tvd": tvd,
                        "tvd_exact": tvd_exact,
                        "noisy_fidelity_opt0": max(0.04, noisy_fid - 0.03),
                        "tvd_opt0": min(0.99, tvd + 0.03),
                        "tvd_exact_opt0": min(0.99, tvd_exact + 0.03),
                        "physical_depth_opt0": 18 if topo == "line_4" else 16,
                        "routed_cx_count_opt0": 7 if topo == "line_4" else 5,
                        "swap_count_opt0": 2 if topo == "line_4" else 1,
                    }
                )

    qiskit_records = [
        {
            "num_qubits": 4,
            "target": "GHZ-4",
            "topology": topo,
            "optimization_level": 3,
            "logical_depth": 8,
            "physical_depth": 11 if topo == "line_4" else 9,
            "cx_count": 4 if topo == "line_4" else 3,
            "swap_count": 1 if topo == "line_4" else 0,
            "noisy_fidelity": (0.86 if topo == "line_4" else 0.90) + (seed - 100) * 0.002,
            "tvd": (0.06 if topo == "line_4" else 0.04) + (seed - 100) * 0.002,
            "tvd_exact": (0.058 if topo == "line_4" else 0.038) + (seed - 100) * 0.002,
            "shots": 32768,
            "seed": seed,
        }
        for seed in [100, 101, 102, 103, 104, 105]
        for topo in ["line_4", "ring_4"]
    ]

    stages_audit = {
        "metadata": {"num_stages": 1, "total_configs": 2, "ranking_archives_found": []},
        "stages": {
            "Etapa1:Test": {
                "num_configs": 2,
                "targets": ["t0"],
                "stopping_reasons": {"max_generations_reached": 2},
                "median_best_fidelity": 0.9,
                "median_best_depth": 12.0,
                "runs": [
                    {"final_best_fidelity": 0.88, "final_best_depth": 11, "total_evaluations": 1000},
                    {"final_best_fidelity": 0.92, "final_best_depth": 13, "total_evaluations": 1000},
                ],
            }
        },
    }

    s7_path = tmp_path / "stage7_noisy_evaluation.json"
    qk_path = tmp_path / "qiskit_deterministic_baselines.json"
    s16_path = tmp_path / "stages_1_to_6_audit.json"
    s7_path.write_text(json.dumps({"metadata": {"total_records": len(stage7_records)}, "records": stage7_records}))
    qk_path.write_text(json.dumps({"metadata": {"total_records": len(qiskit_records)}, "records": qiskit_records}))
    s16_path.write_text(json.dumps(stages_audit))

    summary = run_statistical_analysis(
        stage7_path=s7_path,
        qiskit_path=qk_path,
        stages_audit_path=s16_path,
        output_dir=tmp_path,
        n_boot=200,
    )

    assert (tmp_path / "statistical_summary.json").is_file()
    assert (tmp_path / "statistical_summary.csv").is_file()
    latex_path = tmp_path / "latex_tables.tex"
    assert latex_path.is_file()
    latex_text = latex_path.read_text(encoding="utf-8")
    assert "\\toprule" in latex_text
    assert "\\midrule" in latex_text
    assert "\\botrule" in latex_text
    assert "\\bottomrule" not in latex_text
    assert "Runs ($n$)" in latex_text
    assert "Configs ($n$)" not in latex_text
    assert "$r_{\\mathrm{rb}}$" in latex_text
    assert len(summary["descriptive_by_stratum"]) == 10
    assert len(summary["paired_comparisons_global"]) == len(PAIRED_METHOD_COMPARISONS) * len(METRICS)
    assert summary["metadata"]["qiskit_pairing_mode"] == "seed_matched"

    # Zero 2x pseudo-replication assertions on synthetic fixture (6 seeds x 2 topologies = 12 noisy, 6 unique)
    assert summary["metadata"]["stage7_unique_runs"] == 30
    assert summary["metadata"]["stage7_records"] == 60
    assert summary["metadata"]["noiseless_metrics"] == list(NOISELESS_METRICS)
    assert summary["metadata"]["topology_metrics"] == list(TOPOLOGY_METRICS)

    for entry in summary["descriptive_global"]:
        assert entry["n_unique_runs"] == 6
        assert entry["n_noisy_evaluations"] == 12
        for m in NOISELESS_METRICS:
            assert entry["metrics"][m]["n"] == 6
        for m in TOPOLOGY_METRICS:
            assert entry["metrics"][m]["n"] == 12

    for entry in summary["descriptive_by_scale"]:
        assert entry["n_unique_runs"] == 6
        assert entry["n_noisy_evaluations"] == 12
        for m in NOISELESS_METRICS:
            assert entry["metrics"][m]["n"] == 6
        for m in TOPOLOGY_METRICS:
            assert entry["metrics"][m]["n"] == 12

    # Patch B3: Run-averaged global and by-scale paired comparisons use n_pairs == 6 across ALL metrics
    for row in summary["paired_comparisons_global"]:
        assert row["n_pairs"] == 6
        assert row["topology_aggregation"] == "within_run_mean"
        assert -1.0 <= row["rank_biserial_r"] <= 1.0
        if row["metric"] in NOISELESS_METRICS:
            assert row["holm_family_size"] == 10
        elif row["metric"] in QISKIT_METRIC_MAP:
            assert row["holm_family_size"] == 15

    for row in summary["paired_comparisons_by_scale"]:
        assert row["n_pairs"] == 6
        assert row["topology_aggregation"] == "within_run_mean"
        if row["metric"] in NOISELESS_METRICS:
            assert row["holm_family_size"] == 10
        elif row["metric"] in QISKIT_METRIC_MAP:
            assert row["holm_family_size"] == 15

    for row in summary["qiskit_opt3_comparisons_global"]:
        assert row["n_pairs"] == 6
        assert row["qiskit_pairing_mode"] == "seed_matched"
        assert row["holm_family_size"] == 15

    for row in summary["qiskit_opt3_comparisons_by_scale"]:
        assert row["n_pairs"] == 6
        assert row["qiskit_pairing_mode"] == "seed_matched"
        assert row["holm_family_size"] == 15

    # Per-topology stratified comparisons (line_n and ring_n unaveraged) also have n_pairs == 6 each
    assert {r["topology_family"] for r in summary["paired_comparisons_by_topology"]} == {"line_n", "ring_n"}
    for row in summary["paired_comparisons_by_topology"]:
        assert row["n_pairs"] == 6
        assert row["topology_aggregation"] == "per_topology"
    for row in summary["qiskit_opt3_comparisons_by_topology"]:
        assert row["n_pairs"] == 6
        assert row["holm_family_size"] == 15

    # Failure modes carry Wilson 95% CIs
    for fm in summary["failure_modes"]["ghz_parity_trapping"]:
        assert 0.0 <= fm["trapped_at_0_5_wilson_ci95_low"] <= fm["trapped_at_0_5_rate"] <= fm["trapped_at_0_5_wilson_ci95_high"] <= 1.0
        assert 0.0 <= fm["near_optimal_ge_0_99_wilson_ci95_low"] <= fm["near_optimal_ge_0_99_rate"] <= fm["near_optimal_ge_0_99_wilson_ci95_high"] <= 1.0

    tvd_topo_rows = [r for r in summary["topology_comparisons"] if r["metric"] == "tvd"]
    assert len(tvd_topo_rows) == 5
    for row in tvd_topo_rows:
        assert "median_delta_tvd" in row
        assert math.isclose(row["median_delta_tvd"], row["median_diff"], rel_tol=1e-12, abs_tol=1e-12)


def test_aggregate_qiskit_medians_and_latex_table_no_overwrite(tmp_path: Path) -> None:
    import json

    qiskit_records = [
        {"num_qubits": 4, "target": "GHZ-4", "topology": "ring_4", "optimization_level": 3, "tvd": 0.10, "seed": 100},
        {"num_qubits": 4, "target": "GHZ-4", "topology": "ring_4", "optimization_level": 3, "tvd": 0.20, "seed": 101},
        {"num_qubits": 4, "target": "GHZ-4", "topology": "ring_4", "optimization_level": 3, "tvd": 0.90, "seed": 102},
        {"num_qubits": 4, "target": "GHZ-4", "topology": "line_4", "optimization_level": 3, "tvd": 0.15, "seed": 100},
        {"num_qubits": 4, "target": "GHZ-4", "topology": "line_4", "optimization_level": 3, "tvd": 0.25, "seed": 101},
        {"num_qubits": 4, "target": "GHZ-4", "topology": "line_4", "optimization_level": 3, "tvd": 0.85, "seed": 102},
    ]
    meds = aggregate_qiskit_medians(qiskit_records, metric="tvd")
    assert math.isclose(meds[("GHZ-4", "ring_4", 3)], 0.20, rel_tol=1e-12)
    assert math.isclose(meds[("GHZ-4", "line_4", 3)], 0.25, rel_tol=1e-12)

    # Also verify end-to-end LaTeX Table 3 renders median 0.200 (not overwritten last seed 0.900)
    stage7_records = []
    for seed in [100, 101, 102]:
        for topo in ["line_4", "ring_4"]:
            stage7_records.append(
                {
                    "num_qubits": 4,
                    "target": "GHZ-4",
                    "method": "OnePlusOneES",
                    "seed": seed,
                    "topology": topo,
                    "ideal_fidelity": 0.99,
                    "logical_depth": 8,
                    "physical_depth": 10,
                    "cx_count": 3,
                    "routed_cx_count": 3,
                    "swap_count": 0,
                    "total_evaluations": 20000,
                    "tvd": 0.05,
                }
            )
    s7 = tmp_path / "s7.json"
    qk = tmp_path / "qk.json"
    s16 = tmp_path / "s16.json"
    s7.write_text(json.dumps({"records": stage7_records}))
    qk.write_text(json.dumps({"records": qiskit_records}))
    s16.write_text(json.dumps({"stages": {}}))

    run_statistical_analysis(s7, qk, s16, output_dir=tmp_path, n_boot=50)
    latex_text = (tmp_path / "latex_tables.tex").read_text(encoding="utf-8")
    assert "GHZ-4 & -- & -- & -- & 0.050 & -- & 0.200 \\\\" in latex_text
    assert "0.900" not in latex_text


def test_stages_1_to_6_mannwhitney_transitions_sensitivity_and_stage2_power_floor() -> None:
    def _make_run(fid: float, depth: int, target: str, surv: str | None = None, ev: str | None = None) -> dict[str, Any]:
        run: dict[str, Any] = {
            "final_best_fidelity": fid,
            "final_best_depth": depth,
            "target": target,
            "total_evaluations": 250000,
            "phase_summaries": [{"phase_index": 0, "fitness_evaluator": ev or "DEFAULT"}],
        }
        if surv is not None:
            run["first_phase_survivor_selection"] = surv
        if ev is not None:
            run["final_phase_fitness_evaluator"] = ev
        return run

    s1_runs = (
        [_make_run(0.95 + 0.001 * i, 20, "target_seed_10000", surv="NSGA2") for i in range(6)]
        + [_make_run(0.80 + 0.001 * i, 25, "target_seed_10000", surv="TOURNAMENT") for i in range(6)]
        + [_make_run(0.40 + 0.001 * i, 35, "target_seed_10000", surv="ROULETTE") for i in range(6)]
    )
    s2_runs = (
        [_make_run(0.95 + 0.001 * i, 30, "target_seed_10000", ev="DEFAULT") for i in range(4)]
        + [_make_run(0.90 + 0.001 * i, 22, "target_seed_10000", ev="WEIGHTED") for i in range(4)]
        + [_make_run(0.85 + 0.001 * i, 15, "target_seed_10000", ev="CNOT_PENALTY") for i in range(4)]
    )
    s3_runs = [
        _make_run(0.92 + 0.001 * i, 20, "target_seed_10000" if i % 2 == 0 else "target_seed_10001")
        for i in range(10)
    ]
    s4_runs = (
        [_make_run(0.96 + 0.001 * i, 16, "target_seed_10000" if i % 2 == 0 else "target_seed_10001") for i in range(8)]
        + [_make_run(0.50 + 0.001 * i, 18, "target_seed_10002") for i in range(4)]
    )
    s5_runs = [_make_run(0.97 + 0.001 * i, 14, "target_seed_10000") for i in range(8)]
    s6_runs = [_make_run(0.98 + 0.001 * i, 12, "target_seed_10000") for i in range(8)]

    stages_audit = {
        "stages": {
            "Etapa1": {"runs": s1_runs},
            "Etapa2": {"runs": s2_runs},
            "Etapa3": {"runs": s3_runs},
            "Etapa4": {"runs": s4_runs},
            "Etapa5": {"runs": s5_runs},
            "Etapa6": {"runs": s6_runs},
        }
    }

    res = _build_stages_1_to_6_mannwhitney(stages_audit)
    # 5 sequential transitions x 2 metrics = 10 rows, Holm family size 5 per metric
    assert len(res["sequential_transitions"]) == 10
    assert all(r["holm_family_size"] == 5 for r in res["sequential_transitions"])

    # Stage 3 -> 4 sensitivity excludes target_seed_10002 (n_a=10, n_b=8 instead of 12)
    assert res["stage3_to_stage4_shared_targets"] == ["target_seed_10000", "target_seed_10001"]
    assert len(res["stage3_to_stage4_shared_targets_sensitivity"]) == 2
    for row in res["stage3_to_stage4_shared_targets_sensitivity"]:
        assert row["n_a"] == 10
        assert row["n_b"] == 8

    # Stage 1 survivor selection: 3 pairs x 2 metrics = 6 rows, Holm family size 3
    assert len(res["within_stage1_survivor_selection"]) == 6
    assert all(r["holm_family_size"] == 3 for r in res["within_stage1_survivor_selection"])

    # Stage 2 fitness evaluators: n=4 per group -> structural power floor 2/70 raw, 6/70 Holm > 0.05
    assert len(res["within_stage2_fitness_evaluators"]) == 6
    pf = res["stage2_power_floor"]
    assert pf["n_per_group"] == [4, 4, 4]
    assert math.isclose(pf["min_attainable_p_raw"], 2.0 / 70.0, rel_tol=1e-12)
    assert math.isclose(pf["min_attainable_p_holm"], 6.0 / 70.0, rel_tol=1e-12)
    assert pf["cannot_reach_alpha_005_after_holm"] is True
    assert all(r["p_holm"] >= 0.05 for r in res["within_stage2_fitness_evaluators"])


def test_metric_partition_and_deduplicate_noiseless_records_validation() -> None:
    assert set(NOISELESS_METRICS).isdisjoint(TOPOLOGY_METRICS)
    assert set(NOISELESS_METRICS) | set(TOPOLOGY_METRICS) == set(METRICS)

    rec_ring = {
        "num_qubits": 4,
        "target": "GHZ-4",
        "method": "OnePlusOneES",
        "seed": 100,
        "topology": "ring_4",
        "ideal_fidelity": 0.99,
        "logical_depth": 8,
        "cx_count": 3,
        "total_evaluations": 20000,
        "tvd": 0.10,
        "physical_depth": 10,
        "routed_cx_count": 3,
        "swap_count": 0,
    }
    rec_line = {
        **rec_ring,
        "topology": "line_4",
        "tvd": 0.12,
        "physical_depth": 12,
        "routed_cx_count": 6,
        "swap_count": 1,
    }
    deduped = _deduplicate_noiseless_records([rec_ring, rec_line])
    assert len(deduped) == 1
    assert deduped[0]["topology"] == "line_4"

    inconsistent = {**rec_ring, "ideal_fidelity": 0.50}
    with pytest.raises(ValueError, match="Inconsistent noiseless metric"):
        _deduplicate_noiseless_records([rec_line, inconsistent])


def test_stage7_real_summary_deduplicates_noiseless_metrics_to_132_pairs(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    results_dir = repo_root / "results" / "paper_natcomp"
    s7_path = results_dir / "stage7_noisy_evaluation.json"
    qk_path = results_dir / "qiskit_deterministic_baselines.json"
    s16_path = results_dir / "stages_1_to_6_audit.json"
    if not (s7_path.is_file() and qk_path.is_file() and s16_path.is_file()):
        pytest.skip("Real Phase 3 dataset not present")

    summary = run_statistical_analysis(
        stage7_path=s7_path,
        qiskit_path=qk_path,
        stages_audit_path=s16_path,
        output_dir=tmp_path,
        n_boot=200,
    )

    assert summary["metadata"]["stage7_unique_runs"] == 660
    assert summary["metadata"]["stage7_records"] == 1320
    assert len(PAIRED_METHOD_COMPARISONS) == 10

    # Patch B3: Global and by-scale paired comparisons use run-averaged n=132 (60/36/36) across ALL metrics
    for row in summary["paired_comparisons_global"]:
        assert row["n_pairs"] == 132
        assert row["topology_aggregation"] == "within_run_mean"
        assert -1.0 <= row["rank_biserial_r"] <= 1.0
        if row["metric"] == "ideal_fidelity":
            assert row["holm_family_size"] == 10
        elif row["metric"] in ("tvd", "noisy_fidelity"):
            assert row["holm_family_size"] == 15

    for row in summary["qiskit_opt3_comparisons_global"]:
        assert row["n_pairs"] == 132
        assert row["holm_family_size"] == 15

    expected_scale_n = {4: 60, 5: 36, 6: 36}
    for row in summary["paired_comparisons_by_scale"]:
        exp = expected_scale_n[int(row["num_qubits"])]
        assert row["n_pairs"] == exp
        assert row["topology_aggregation"] == "within_run_mean"

    for row in summary["qiskit_opt3_comparisons_by_scale"]:
        exp = expected_scale_n[int(row["num_qubits"])]
        assert row["n_pairs"] == exp

    # Per-topology stratified comparisons preserve n=132 on line_n and n=132 on ring_n
    assert {r["topology_family"] for r in summary["paired_comparisons_by_topology"]} == {"line_n", "ring_n"}
    for row in summary["paired_comparisons_by_topology"]:
        assert row["n_pairs"] == 132
    for row in summary["qiskit_opt3_comparisons_by_topology"]:
        assert row["n_pairs"] == 132

    for entry in summary["descriptive_global"]:
        assert entry["n_unique_runs"] == 132
        assert entry["n_noisy_evaluations"] == 264
        for m in NOISELESS_METRICS:
            if m in entry["metrics"]:
                assert entry["metrics"][m]["n"] == 132
        for m in TOPOLOGY_METRICS:
            if m in entry["metrics"]:
                assert entry["metrics"][m]["n"] == 264

    for entry in summary["descriptive_by_scale"]:
        exp = expected_scale_n[int(entry["num_qubits"])]
        assert entry["n_unique_runs"] == exp
        assert entry["n_noisy_evaluations"] == 2 * exp
        for m in NOISELESS_METRICS:
            if m in entry["metrics"]:
                assert entry["metrics"][m]["n"] == exp
        for m in TOPOLOGY_METRICS:
            if m in entry["metrics"]:
                assert entry["metrics"][m]["n"] == 2 * exp

    # Stage 1-6 exploratory Mann-Whitney U tests on real audit
    s16_mw = summary["stages_1_to_6_mannwhitney"]
    assert len(s16_mw["sequential_transitions"]) == 10
    assert len(s16_mw["stage3_to_stage4_shared_targets_sensitivity"]) == 2
    for row in s16_mw["stage3_to_stage4_shared_targets_sensitivity"]:
        assert row["n_a"] == 36
        assert row["n_b"] == 30
    assert len(s16_mw["within_stage1_survivor_selection"]) == 6
    for row in s16_mw["within_stage1_survivor_selection"]:
        assert row["n_a"] == 24
        assert row["n_b"] == 24
    assert len(s16_mw["within_stage2_fitness_evaluators"]) == 6
    assert s16_mw["stage2_power_floor"]["cannot_reach_alpha_005_after_holm"] is True


def test_seed_matched_qiskit_topology_averaging_and_joint_holm_values(tmp_path: Path) -> None:
    """Verify exact within-run topology averaging for BOTH EA and Qiskit_opt3 and exact joint m=15 Holm."""
    import json

    methods = [
        "MultiPhase_AdaptiveGA",
        "MultiPhase_StaticGA",
        "SinglePhase_CoupledGA",
        "OnePlusOneES",
        "RandomSearch",
    ]
    stage7_records = []
    qiskit_records = []
    # 5 seeds; Qiskit varies per seed and per topology so scalar replication would give wrong diffs
    for idx, seed in enumerate([100, 101, 102, 103, 104]):
        q_line_tvd = 0.20 + 0.05 * idx
        q_ring_tvd = 0.10 + 0.05 * idx
        # Mean Qiskit TVD for this seed is 0.15 + 0.05 * idx
        qiskit_records.append(
            {
                "num_qubits": 4,
                "target": "GHZ-4",
                "topology": "line_4",
                "optimization_level": 3,
                "physical_depth": 12,
                "cx_count": 4,
                "swap_count": 1,
                "noisy_fidelity": 0.80 - 0.02 * idx,
                "tvd": q_line_tvd,
                "seed": seed,
            }
        )
        qiskit_records.append(
            {
                "num_qubits": 4,
                "target": "GHZ-4",
                "topology": "ring_4",
                "optimization_level": 3,
                "physical_depth": 10,
                "cx_count": 3,
                "swap_count": 0,
                "noisy_fidelity": 0.90 - 0.02 * idx,
                "tvd": q_ring_tvd,
                "seed": seed,
            }
        )
        for m_i, method in enumerate(methods):
            # Line TVD = (q_line_tvd + 0.02 * (m_i + 1) + 0.04), Ring TVD = (q_ring_tvd + 0.02 * (m_i + 1) - 0.04)
            # -> Within-run mean EA TVD = mean Qiskit TVD + 0.02 * (m_i + 1)
            # -> Paired diff (EA_mean - Qiskit_mean) is exact constant +0.02 * (m_i + 1) for every seed!
            for topo, q_tvd, shift in [("line_4", q_line_tvd, 0.04), ("ring_4", q_ring_tvd, -0.04)]:
                stage7_records.append(
                    {
                        "num_qubits": 4,
                        "target": "GHZ-4",
                        "method": method,
                        "seed": seed,
                        "topology": topo,
                        "ideal_fidelity": 0.50 + 0.10 * m_i + 0.001 * idx,
                        "noisy_fidelity": 0.45 + 0.10 * m_i + (0.02 if topo == "ring_4" else -0.02),
                        "logical_depth": 10,
                        "physical_depth": 12,
                        "cx_count": 3,
                        "routed_cx_count": 4,
                        "swap_count": 1 if topo == "line_4" else 0,
                        "total_evaluations": 20000,
                        "tvd": q_tvd + 0.02 * (m_i + 1) + shift,
                    }
                )

    s7 = tmp_path / "s7.json"
    qk = tmp_path / "qk.json"
    s16 = tmp_path / "s16.json"
    s7.write_text(json.dumps({"records": stage7_records}))
    qk.write_text(json.dumps({"records": qiskit_records}))
    s16.write_text(json.dumps({"stages": {}}))

    summary = run_statistical_analysis(s7, qk, s16, output_dir=tmp_path, n_boot=50)
    assert summary["metadata"]["qiskit_pairing_mode"] == "seed_matched"

    # Check exact within-run topology-averaged diff for every method vs Qiskit_opt3
    qk_tvd_rows = {
        r["method_a"]: r for r in summary["qiskit_opt3_comparisons_global"] if r["metric"] == "tvd"
    }
    for m_i, method in enumerate(methods):
        row = qk_tvd_rows[method]
        assert row["n_pairs"] == 5
        assert row["holm_family_size"] == 15
        assert math.isclose(row["median_diff"], 0.02 * (m_i + 1), abs_tol=1e-12)
        assert math.isclose(row["rank_biserial_r"], 1.0, abs_tol=1e-12)

    # Verify pooled Holm on TVD equals holm_bonferroni over all 15 (10 EA + 5 Qiskit) raw p-values
    pooled_tvd = [r for r in summary["paired_comparisons_global"] if r["metric"] == "tvd"] + [
        r for r in summary["qiskit_opt3_comparisons_global"] if r["metric"] == "tvd"
    ]
    assert len(pooled_tvd) == 15
    expected_holm = holm_bonferroni([r["p_raw"] for r in pooled_tvd])
    for row, exp_p in zip(pooled_tvd, expected_holm):
        assert math.isclose(row["p_holm"], exp_p, rel_tol=1e-12, abs_tol=1e-12)

    # Verify ideal_fidelity Holm family size is 10 (no Qiskit rows)
    ea_fid = [r for r in summary["paired_comparisons_global"] if r["metric"] == "ideal_fidelity"]
    assert len(ea_fid) == 10
    assert all(r["holm_family_size"] == 10 for r in ea_fid)


def test_generate_paper_figures_fig4_and_fig5_unclipped_and_qiskit_medians(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import generate_paper_figures as gpf

    # Verify _qiskit_median aggregates across seeds instead of returning first seed
    q_recs = [
        {"optimization_level": 3, "tvd": 0.90, "seed": 100},
        {"optimization_level": 3, "tvd": 0.10, "seed": 101},
        {"optimization_level": 3, "tvd": 0.20, "seed": 102},
    ]
    assert math.isclose(gpf._qiskit_median(q_recs, 3) or -1.0, 0.20, rel_tol=1e-12)
    assert gpf._qiskit_median(q_recs, 0) is None

    # Verify Fig. 4 and Fig. 5 render cleanly to tmp_path with visible == 1320 on real data
    s7_path = gpf.RESULTS_DIR / "stage7_noisy_evaluation.json"
    qk_path = gpf.RESULTS_DIR / "qiskit_deterministic_baselines.json"
    if not (s7_path.is_file() and qk_path.is_file()):
        pytest.skip("Real Stage 7 dataset not present")

    monkeypatch.setattr(gpf, "PAPER_OUT_DIR", tmp_path)
    gpf.configure_matplotlib()
    s7_records = gpf.load_stage7_records()
    qk_records = gpf.load_qiskit_baselines()
    assert len(s7_records) == 1320

    fig4_path = gpf.generate_fig4_topology_tvd(s7_records, qk_records)
    fig5_path = gpf.generate_fig5_failure_modes(s7_records)
    assert fig4_path.is_file() and fig4_path.stat().st_size > 1000
    assert fig5_path.is_file() and fig5_path.stat().st_size > 1000


def test_p1_canonical_and_haar_panel_hierarchical_summaries() -> None:
    import statistical_analysis as sa

    canon_records = [
        {
            "num_qubits": 4,
            "target": "GHZ-4",
            "topology": "line_4",
            "optimization_level": 3,
            "ideal_fidelity": 1.0,
            "logical_depth": 4,
            "logical_cx_count": 3,
            "physical_depth": 6,
            "routed_cx_count": 3,
            "swap_count": 0,
            "tvd": 0.02 + 0.001 * i,
            "noisy_fidelity": 0.96 - 0.001 * i,
            "seed": 100 + i,
        }
        for i in range(3)
    ]
    canon_summary = sa.summarize_analytic_canonical_baselines(canon_records)
    assert len(canon_summary) == 1
    assert canon_summary[0]["n_seeds"] == 3
    assert math.isclose(canon_summary[0]["metrics"]["swap_count"]["median"], 0.0, abs_tol=1e-12)
    assert math.isclose(canon_summary[0]["metrics"]["tvd"]["median"], 0.021, abs_tol=1e-12)

    # 5 Haar states x 3 optimizer seeds: verify cross_state_summary aggregates 5 state medians (n_haar_states == 5, NOT 15)
    ea_records = []
    for state_idx, state_seed in enumerate((46, 146, 246, 346, 446)):
        for opt_idx, opt_seed in enumerate((100, 101, 102)):
            ea_records.append({
                "num_qubits": 4,
                "target": f"Haar-4-s{state_idx}",
                "method": "OnePlusOneES_COBYLA",
                "topology": "line_4",
                "state_seed": state_seed,
                "optimizer_seed": opt_seed,
                "ideal_fidelity": 0.99,
                "noisy_fidelity": 0.80 + 0.01 * state_idx + 0.001 * opt_idx,
                "tvd": 0.15 - 0.01 * state_idx,
                "routed_cx_count": 10 + state_idx,
                "swap_count": 1,
            })
    haar_summary = sa.summarize_haar_generalization_panel({
        "metadata": {"tier": 2},
        "ea_records": ea_records,
        "qiskit_records": [],
    })
    assert len(haar_summary["per_state_medians"]) == 5
    assert len(haar_summary["cross_state_summary"]) == 1
    cs = haar_summary["cross_state_summary"][0]
    assert cs["n_haar_states"] == 5
    assert cs["metrics"]["noisy_fidelity"]["n_states"] == 5.0
    # Median across the 5 state medians (state_idx=2, opt_idx=1 -> 0.821)
    assert math.isclose(cs["metrics"]["noisy_fidelity"]["median"], 0.821, abs_tol=1e-12)


def test_tvd_exact_metrics_and_compare_paired_tie_diagnostics() -> None:
    assert "tvd_exact" in METRICS
    assert "tvd_exact_opt0" in METRICS
    assert "tvd_exact" in TOPOLOGY_METRICS
    assert "tvd_exact_opt0" in TOPOLOGY_METRICS
    assert "tvd_exact" in QISKIT_METRIC_MAP

    x = [0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55]
    y = [0.90, 0.85, 0.78, 0.72, 0.68, 0.60, 0.58, 0.50]
    res = compare_paired_methods(x, y)
    assert res["n"] == 8
    assert res["n_zero"] == 2
    assert res["n_nonzero"] == 6
    assert res["zero_method"] == "wilcox"
    assert 0.0 <= float(res["pratt_p_value"]) <= 1.0

    all_ties = compare_paired_methods([0.5] * 6, [0.5] * 6)
    assert all_ties["n_zero"] == 6
    assert all_ties["n_nonzero"] == 0
    assert all_ties["zero_method"] == "wilcox"
    assert all_ties["pratt_p_value"] == 1.0


def test_tost_paired_wilcoxon_equivalence_vs_underpowered_and_shifted() -> None:
    import statistical_analysis as sa

    # 1. Tight near-identical paired samples within margin=0.02 -> equivalent is True
    base = np.linspace(0.70, 0.95, 16)
    jitter = np.array([0.001, -0.001, 0.002, -0.002] * 4)
    res_eq = sa.tost_paired_wilcoxon(base + jitter, base, margin=0.02, seed=42, n_boot=1000)
    assert res_eq["p_tost"] < 0.05
    assert float(res_eq["ci90_low"]) > -0.02
    assert float(res_eq["ci90_high"]) < 0.02
    assert res_eq["equivalent"] is True

    # 2. Shifted sample (+0.035 > 0.02) -> equivalent is False
    res_shift = sa.tost_paired_wilcoxon(base + 0.035, base, margin=0.02, seed=42, n_boot=1000)
    assert res_shift["p_tost"] >= 0.05
    assert res_shift["equivalent"] is False

    # 3. Noisy underpowered sample (two-sided p_raw ~ 0.70, wide CI >> [-0.02, 0.02]) -> equivalent is False
    noisy_diffs = np.array([-0.18, 0.21, -0.15, 0.19, -0.22, 0.17, -0.11, 0.14])
    two_sided = compare_paired_methods(base[:8] + noisy_diffs, base[:8])
    assert two_sided["p_value"] > 0.50
    res_noisy = sa.tost_paired_wilcoxon(base[:8] + noisy_diffs, base[:8], margin=0.02, seed=42, n_boot=1000)
    assert res_noisy["equivalent"] is False


def test_stratified_paired_permutation_test_equal_target_weighting_and_determinism() -> None:
    import statistical_analysis as sa

    # 5 15-seed strata (+0.10) and 5 12-seed strata (+0.30) -> equal-weighted t_obs_median == 0.20 (NOT 25.5/135 = 0.1889)
    x = [0.60] * (15 * 5) + [0.80] * (12 * 5)
    y = [0.50] * (15 * 5 + 12 * 5)
    strata = (
        [f"T4_{g}" for g in range(5) for _ in range(15)]
        + [f"T56_{g}" for g in range(5) for _ in range(12)]
    )

    perm_a = sa.stratified_paired_permutation_test(x, y, strata, n_perm=5000, seed=42)
    perm_b = sa.stratified_paired_permutation_test(x, y, strata, n_perm=5000, seed=42)
    assert perm_a == perm_b
    assert math.isclose(perm_a["t_obs_median"], 0.20, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(perm_a["t_obs_mean"], 0.20, rel_tol=1e-12, abs_tol=1e-12)
    assert 0.0 < perm_a["p_perm"] <= 1.0
    assert perm_a["p_perm"] < 0.01
    assert perm_a["p_perm_mean"] < 0.001
    assert perm_a["n_strata"] == 10.0

    # All-zero differences -> exact p_perm == 1.0
    perm_zero = sa.stratified_paired_permutation_test(y, y, strata, n_perm=1000, seed=42)
    assert perm_zero["p_perm"] == 1.0


def test_compute_factorial_2x2_effects_additive_and_interactive() -> None:
    import statistical_analysis as sa

    # Synthetic 2x2 factorial across 2 targets x 6 seeds = 12 paired blocks (with 2 topologies each)
    # Additive case: disabling xover adds +0.12, contracting P (100->10) adds +0.08, interaction = 0.0
    additive_records: list[dict[str, Any]] = []
    interactive_records: list[dict[str, Any]] = []
    for t_idx, (nq, target) in enumerate([(4, "GHZ-4"), (5, "W-5")]):
        for s_idx, seed in enumerate(range(100, 106)):
            base = 0.50 + 0.02 * t_idx + 0.005 * s_idx
            cells_add = {
                "Fact_P100_XoverOn": base,
                "Fact_P100_XoverOff": base + 0.12,
                "Fact_P10_XoverOn": base + 0.08,
                "Fact_P10_XoverOff": base + 0.20,
            }
            # Synergistic interaction: extra +0.06 in (P=10, Off) -> d_xover|10 = 0.18, d_xover|100 = 0.12
            # -> M_xover = 0.15, M_P = 0.11, Interaction = 0.5*(0.18 - 0.12) = +0.03
            cells_int = {
                **cells_add,
                "Fact_P10_XoverOff": base + 0.26,
            }
            for topo in (f"line_{nq}", f"ring_{nq}"):
                for method, val in cells_add.items():
                    additive_records.append({
                        "num_qubits": nq,
                        "target": target,
                        "method": method,
                        "seed": seed,
                        "topology": topo,
                        "ideal_fidelity": val,
                        "noisy_fidelity": val - 0.04,
                    })
                for method, val in cells_int.items():
                    interactive_records.append({
                        "num_qubits": nq,
                        "target": target,
                        "method": method,
                        "seed": seed,
                        "topology": topo,
                        "ideal_fidelity": val,
                        "noisy_fidelity": val - 0.04,
                    })

    res_add = sa.compute_factorial_2x2_effects(additive_records, metric="ideal_fidelity")
    assert res_add["n_blocks"] == 12
    c_add = {row["contrast"]: row for row in res_add["contrasts"]}
    assert math.isclose(c_add["simple_xover_at_P100"]["median"], 0.12, abs_tol=1e-12)
    assert math.isclose(c_add["simple_xover_at_P10"]["median"], 0.12, abs_tol=1e-12)
    assert math.isclose(c_add["main_effect_disabling_xover"]["median"], 0.12, abs_tol=1e-12)
    assert math.isclose(c_add["main_effect_pop_100_to_10"]["median"], 0.08, abs_tol=1e-12)
    assert math.isclose(c_add["interaction_xover_by_pop"]["median"], 0.0, abs_tol=1e-12)
    assert c_add["interaction_xover_by_pop"]["p_raw"] == 1.0
    assert all(row["holm_family_size"] == 5 for row in res_add["contrasts"])

    res_int = sa.compute_factorial_2x2_effects(interactive_records, metric="ideal_fidelity")
    c_int = {row["contrast"]: row for row in res_int["contrasts"]}
    assert math.isclose(c_int["main_effect_disabling_xover"]["median"], 0.15, abs_tol=1e-12)
    assert math.isclose(c_int["main_effect_pop_100_to_10"]["median"], 0.11, abs_tol=1e-12)
    assert math.isclose(c_int["interaction_xover_by_pop"]["median"], 0.03, abs_tol=1e-12)
    assert c_int["interaction_xover_by_pop"]["p_holm"] < 0.05


def test_unsigned_zero_latex_formatting_and_dereplicated_deterministic_summary(tmp_path: Path) -> None:
    import json

    import statistical_analysis as sa

    # 1. Verify -1e-7 and +1e-7 differences never render as -0.0000 or +0.0000 in _generate_latex_tables
    methods = [
        "MultiPhase_AdaptiveGA",
        "MultiPhase_StaticGA",
        "SinglePhase_CoupledGA",
        "OnePlusOneES",
        "RandomSearch",
    ]
    shifts = {
        "MultiPhase_AdaptiveGA": 0.0,
        "MultiPhase_StaticGA": 1e-7,
        "SinglePhase_CoupledGA": -1e-7,
        "OnePlusOneES": 2e-7,
        "RandomSearch": -2e-7,
    }
    s7_recs = []
    qk_recs = []
    for seed in [100, 101, 102, 103, 104]:
        for topo in ["line_4", "ring_4"]:
            qk_recs.append({
                "num_qubits": 4,
                "target": "GHZ-4",
                "topology": topo,
                "optimization_level": 3,
                "physical_depth": 10,
                "cx_count": 3,
                "swap_count": 0,
                "noisy_fidelity": 0.90,
                "tvd": 0.05,
                "tvd_exact": 0.05,
                "seed": seed,
            })
            for m in methods:
                eps = shifts[m]
                s7_recs.append({
                    "num_qubits": 4,
                    "target": "GHZ-4",
                    "method": m,
                    "seed": seed,
                    "topology": topo,
                    "ideal_fidelity": 0.90 + eps,
                    "noisy_fidelity": 0.90 + eps,
                    "tvd": 0.05 + eps,
                    "tvd_exact": 0.05 + eps,
                    "logical_depth": 10,
                    "physical_depth": 10,
                    "cx_count": 3,
                    "routed_cx_count": 3,
                    "swap_count": 0,
                    "total_evaluations": 20000,
                })

    s7_p = tmp_path / "stage7_noisy_evaluation.json"
    qk_p = tmp_path / "qiskit_deterministic_baselines.json"
    s16_p = tmp_path / "stages_1_to_6_audit.json"
    s7_p.write_text(json.dumps({"records": s7_recs}))
    qk_p.write_text(json.dumps({"records": qk_recs}))
    s16_p.write_text(json.dumps({"stages": {}}))

    sa.run_statistical_analysis(s7_p, qk_p, s16_p, output_dir=tmp_path, n_boot=50)
    tex = (tmp_path / "latex_tables.tex").read_text(encoding="utf-8")
    assert "-0.0000" not in tex
    assert "+0.0000" not in tex
    assert "$-0.0000$" not in tex
    assert "0.0000" in tex

    # 2. De-replicated deterministic baselines: 7 structured targets x (15/12 seeds = 93 records per topology)
    structured_specs = [
        (4, "GHZ-4", 15),
        (4, "W-4", 15),
        (4, "Dicke-4-2", 15),
        (5, "GHZ-5", 12),
        (5, "W-5", 12),
        (6, "GHZ-6", 12),
        (6, "W-6", 12),
    ]
    canon_recs = []
    qiskit_det_recs = []
    sparse_recs = []
    for nq, target, n_seeds in structured_specs:
        for topo in (f"line_{nq}", f"ring_{nq}"):
            for s_i in range(n_seeds):
                canon_recs.append({
                    "num_qubits": nq,
                    "target": target,
                    "method": "Analytic_Canonical",
                    "topology": topo,
                    "optimization_level": 3,
                    "routed_cx_count": 2 * nq,
                    "swap_count": 0,
                    "noisy_fidelity": 0.94,
                    "tvd": 0.03,
                    "tvd_exact": 0.028,
                    "seed": 100 + s_i,
                })
                qiskit_det_recs.append({
                    "num_qubits": nq,
                    "target": target,
                    "topology": topo,
                    "optimization_level": 3,
                    "cx_count": 8 * nq,
                    "swap_count": 2,
                    "noisy_fidelity": 0.72,
                    "tvd": 0.16,
                    "tvd_exact": 0.155,
                    "seed": 100 + s_i,
                })
                sparse_recs.append({
                    "num_qubits": nq,
                    "target": target,
                    "method": "Sparse_GleinigHoefler",
                    "topology": topo,
                    "optimization_level": 3,
                    "routed_cx_count": 2 * nq - 1,
                    "swap_count": 0,
                    "noisy_fidelity": 0.95,
                    "tvd": 0.025,
                    "tvd_exact": 0.023,
                    "seed": 100 + s_i,
                })

    derep = sa.summarize_dereplicated_deterministic_baselines(canon_recs, qiskit_det_recs, sparse_recs)
    assert derep["n_structured_targets"] == 7
    for topo_key in ("line_n", "ring_n"):
        assert derep["by_topology"][topo_key]["n_targets"] == 7
        assert derep["by_topology"][topo_key]["canon_vs_qiskit"]["n_targets"] == 7
        assert derep["by_topology"][topo_key]["canon_vs_qiskit"]["noisy_fidelity_wins"] == 7
    # Ensure zero n=93 pseudo-replicated sample sizes or p-values appear anywhere in serialized output
    derep_str = json.dumps(derep)
    assert '"n": 93' not in derep_str
    assert '"n_pairs": 93' not in derep_str
    assert '"n_targets": 93' not in derep_str


def test_rq3_compactness_correlations_runtime_table_and_haar_friedman(tmp_path: Path) -> None:
    import json

    import statistical_analysis as sa

    # 1. RQ3 compactness correlation & shared-noise circuit-level de-replication
    records = []
    for idx in range(1, 13):
        cx = idx * 4
        nfid = 0.98 - 0.025 * idx
        tvd = 0.01 + 0.02 * idx
        records.append({
            "num_qubits": 4,
            "target": "GHZ-4",
            "method": "OnePlusOneES",
            "seed": 100 + idx,
            "topology": "line_4",
            "ideal_fidelity": 0.995,
            "routed_cx_count": cx,
            "physical_depth": cx + 4,
            "swap_count": idx // 2,
            "noisy_fidelity": nfid,
            "tvd": tvd,
            "tvd_exact": tvd - 0.001,
        })

    paired_deltas = []
    for c_seed in (100, 101, 102, 103, 104, 105):
        for cal_seed in (42, 142, 242, 342, 442):
            paired_deltas.append({
                "method": "OnePlusOneES",
                "target": "GHZ-4",
                "circuit_seed": c_seed,
                "calibration_seed": cal_seed,
                "delta_noisy_fidelity_ring_minus_line": 0.001,
                "delta_tvd_ring_minus_line": -0.0005,
                "delta_swap_ring_minus_line": 0,
                "delta_routed_cx_ring_minus_line": 0,
            })

    rq3_res = sa.compute_rq3_compactness_correlations(
        records,
        {"metadata": {"calibration_seeds": [42, 142, 242, 342, 442]}, "paired_deltas": paired_deltas, "records": []},
    )
    assert rq3_res["spearman_correlations"]["all_records"]["routed_cx_vs_noisy_fidelity"]["rho"] < -0.95
    assert rq3_res["shared_noise_by_method"]["OnePlusOneES"]["n_unique_circuits"] == 6

    # 2. Runtime table aggregation across multi-phase and nested subdirectory configs
    suite_dir = tmp_path / "Etapa7_TestSuite" / "sub_panel"
    suite_dir.mkdir(parents=True)
    res_dir = tmp_path / "runs"
    res_dir.mkdir(parents=True)
    for s_i in range(3):
        p0_res = res_dir / f"run{s_i}_p0_results.json"
        p1_res = res_dir / f"run{s_i}_p1_results.json"
        p0_res.write_text(json.dumps({"summary": {"phase_duration_seconds": 10.0 + s_i, "total_fitness_evaluations": 8000}}))
        p1_res.write_text(json.dumps({"summary": {"phase_duration_seconds": 15.0 + s_i, "total_fitness_evaluations": 12000}}))
        cfg_json = suite_dir / f"exp_{s_i}.json"
        cfg_json.write_text(json.dumps({
            "metadata": {"method": "MultiPhase_AdaptiveGA", "target": "GHZ-4", "num_qubits": 4, "budget": 20000},
            "explicit_config_paths": [
                str(res_dir / f"run{s_i}_p0_config.json"),
                str(res_dir / f"run{s_i}_p1_config.json"),
            ],
        }))

    rt_rows = sa.compute_runtime_table_all_methods([tmp_path / "Etapa7_TestSuite"])
    assert len(rt_rows) == 1
    assert rt_rows[0]["method"] == "MultiPhase_AdaptiveGA"
    assert rt_rows[0]["n_runs"] == 3
    assert math.isclose(rt_rows[0]["median_seconds"], 27.0, abs_tol=1e-9)

    # 3. Cross-state Friedman test over K=5 Haar states
    haar_recs = []
    for m_idx, m_name in enumerate(("OnePlusOneES_COBYLA", "OnePlusOneES", "RandomSearch")):
        for s_idx, s_seed in enumerate((46, 146, 246, 346, 446)):
            for o_seed in (100, 101, 102):
                haar_recs.append({
                    "num_qubits": 5,
                    "target": f"Haar-5-s{s_idx}",
                    "method": m_name,
                    "topology": "line_5",
                    "state_seed": s_seed,
                    "optimizer_seed": o_seed,
                    "ideal_fidelity": 0.90 - 0.20 * m_idx + 0.01 * s_idx,
                    "noisy_fidelity": 0.80 - 0.15 * m_idx + 0.01 * s_idx,
                    "tvd": 0.10 + 0.15 * m_idx - 0.005 * s_idx,
                    "routed_cx_count": 10 + 5 * m_idx,
                    "swap_count": m_idx,
                })
    haar_out = sa.summarize_haar_generalization_panel({"metadata": {"tier": 1}, "ea_records": haar_recs, "qiskit_records": []})
    assert len(haar_out["cross_state_friedman"]) >= 1
    assert haar_out["cross_state_friedman"][0]["n_states"] == 5


