from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import ga_regime_sweep_suite as sweep
import pytest


def _write_results_fixture(path: Path, rows: list[tuple[int, float, float, int]]) -> None:
    """rows = (total_evaluations, best_fitness, best_fidelity, best_depth) per logged generation."""
    generations = [
        {
            "generation": idx,
            "best_fitness": fit,
            "best_fidelity": fid,
            "best_depth": depth,
            "total_evaluations": evals,
        }
        for idx, (evals, fit, fid, depth) in enumerate(rows)
    ]
    payload = {
        "generations": generations,
        "summary": {"total_fitness_evaluations": rows[-1][0], "stopping_reason": "max_evaluations_reached"},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_tuning_seeds_are_disjoint_from_benchmark_seeds() -> None:
    assert set(sweep.TUNING_SEEDS) == {200, 201}
    assert set(sweep.TUNING_SEEDS).isdisjoint(set(range(100, 115)))
    assert sweep.TUNING_BUDGET == 4000
    assert sweep.TUNING_TARGETS == ("GHZ-4", "W-4", "Haar-5")


def test_ga_candidates_are_twelve_distinct_and_crossover_active() -> None:
    cands = sweep.sample_ga_candidates()
    assert len(cands) == 12
    assert len({c.params for c in cands}) == 12
    assert all(c.params.crossover_rate > 0.0 for c in cands)
    assert all(c.params.use_stepsize for c in cands)
    assert all(c.params.population_size in (10, 16, 24, 36, 50) for c in cands)
    assert all(2 <= c.params.elitism_size < c.params.population_size for c in cands)
    assert all(c.params.mutation_rate in (0.5, 0.8, 1.0) for c in cands)
    assert all(c.params.crossover_rate in (0.35, 0.55, 0.75) for c in cands)
    assert all(c.params.crossover_strategy in ("singlepoint", "multipoint", "blockwise") for c in cands)
    assert all(c.params.c_factor in (0.80, 0.85, 0.92) for c in cands)
    # Determinism under rng = default_rng(42).
    assert [c.params for c in cands] == [c.params for c in sweep.sample_ga_candidates()]


def test_es_candidates_are_twelve_distinct() -> None:
    cands = sweep.enumerate_es_candidates()
    assert len(cands) == 12
    assert len({c.params for c in cands}) == 12
    adaptive = [c for c in cands if c.params.use_stepsize]
    fixed = [c for c in cands if not c.params.use_stepsize]
    assert len(adaptive) == 5 and len(fixed) == 7
    assert all(c.params.fixed_angle_sigma is None and c.params.c_factor is not None for c in adaptive)
    assert all(c.params.fixed_angle_sigma is not None for c in fixed)
    assert sweep.DEFAULT_ES_PARAMS in {c.params for c in cands}


@pytest.mark.parametrize("b_max", [150_000, 250_000])
@pytest.mark.parametrize("population", [1, 10, 24, 36, 50, 100])
def test_generation_ceiling_never_stops_on_max_generations(b_max: int, population: int) -> None:
    gens = sweep.generation_ceiling(b_max, population)
    assert gens * max(1, population) >= int(1.05 * b_max)
    assert gens >= int(b_max // max(1, population)) + 2000


def test_budget_horizon_methods_cover_ceiling() -> None:
    tuned = sweep.sample_ga_candidates()[0].params
    for b_max in (150_000, 250_000):
        for method, params in (
            ("P100_XoverOn", sweep.P100_XOVER_ON),
            ("Tuned_CrossoverGA", tuned),
            ("OnePlusOneES", None),
        ):
            pop = 1 if params is None else params.population_size
            gens = sweep.generation_ceiling(b_max, pop)
            assert gens * max(1, pop) >= int(1.05 * b_max), method


def test_budget_horizon_plan_matches_ticket() -> None:
    plan = sweep.BUDGET_HORIZON_PLAN
    assert plan["GHZ-4"].b_max == 250_000
    assert plan["W-4"].b_max == 250_000
    assert plan["Haar-5"].b_max == 150_000
    assert plan["GHZ-4"].checkpoints == (20_000, 50_000, 100_000, 150_000, 200_000, 250_000)
    assert plan["Haar-5"].checkpoints == (25_000, 50_000, 100_000, 150_000)
    assert sweep.BUDGET_HORIZON_SEEDS == (100, 101, 102, 103, 104)
    assert sweep.BUDGET_HORIZON_METHODS == ("P100_XoverOn", "Tuned_CrossoverGA", "OnePlusOneES")


def test_extract_budget_checkpoints_is_monotone_on_synthetic_fixture(tmp_path: Path) -> None:
    path = tmp_path / "x_results.json"
    rows = [
        (100, 0.20, 0.25, 12),
        (20_000, 0.60, 0.70, 20),
        (49_900, 0.70, 0.80, 22),
        (50_000, 0.75, 0.85, 22),
        (100_000, 0.90, 0.95, 24),
        (150_000, 0.93, 0.97, 24),
        (250_000, 0.98, 0.99, 26),
    ]
    _write_results_fixture(path, rows)
    ckpts = sweep.extract_budget_checkpoints(path, (20_000, 50_000, 100_000, 150_000, 250_000))
    assert [int(c["checkpoint_budget"]) for c in ckpts] == [20_000, 50_000, 100_000, 150_000, 250_000]
    fits = [float(c["best_fitness"]) for c in ckpts]
    assert fits == sorted(fits)
    assert all(int(c["total_evaluations"]) <= int(c["checkpoint_budget"]) for c in ckpts)
    # last generation with total_evaluations <= B (49_900 is NOT chosen for B=50_000).
    assert ckpts[1]["total_evaluations"] == 50_000
    mid = sweep.extract_budget_checkpoints(path, (49_950,))
    assert mid[0]["total_evaluations"] == 49_900 and mid[0]["best_fitness"] == 0.70
    for key in ("best_fidelity", "best_fitness", "best_depth", "total_evaluations", "checkpoint_budget"):
        assert key in ckpts[0]


def test_extract_budget_checkpoints_rejects_budget_below_first_log(tmp_path: Path) -> None:
    path = tmp_path / "y_results.json"
    _write_results_fixture(path, [(100, 0.2, 0.3, 10), (200, 0.3, 0.4, 11)])
    with pytest.raises(ValueError):
        sweep.extract_budget_checkpoints(path, (50,))


def test_build_ga_config_shape() -> None:
    spec = sweep.SPEC_BY_NAME["GHZ-4"]
    cfg = sweep.build_ga_config(spec, "SmallGA_P20_XoverOn", 100, sweep.SMALL_GA_P20, "runs/x", generations=2500)
    assert cfg["optimizer_type"] == "ga"
    assert cfg["resume_from_checkpoint"] is True
    assert cfg["population_size"] == 20 and cfg["elitism_size"] == 2 and cfg["tournament_size"] == 3
    assert cfg["max_evaluations"] == spec.budget
    ph = cfg["phases"][0]
    assert len(cfg["phases"]) == 1
    assert ph["fitness_evaluator"] == "CNOT_PENALTY"
    assert ph["crossover_rate"] == 0.70 and ph["mutation_rate"] == 1.0
    assert ph["crossover_strategy"] == "blockwise" and ph["generations"] == 2500
    assert ph["fidelity_threshold_stop"] is None and ph["use_stepsize"] is True
    assert cfg["c_factor"] == 0.85
    assert cfg["metadata"]["method"] == "SmallGA_P20_XoverOn"


def test_build_es_config_adaptive_and_fixed() -> None:
    spec = sweep.SPEC_BY_NAME["GHZ-4"]
    adaptive = sweep.build_es_config(spec, "OnePlusOneES", 100, sweep.DEFAULT_ES_PARAMS, "runs/x", generations=1000)
    assert adaptive["optimizer_type"] == "one_plus_one_es"
    assert adaptive["population_size"] == 1 and adaptive["c_factor"] == 0.85
    assert adaptive["phases"][0]["use_stepsize"] is True
    fixed_params = sweep.ESParams(c_factor=None, use_stepsize=False, fixed_angle_sigma=0.35)
    fixed = sweep.build_es_config(spec, "ES_fixed", 100, fixed_params, "runs/x", generations=1000)
    assert fixed["fixed_angle_sigma"] == 0.35 and "c_factor" not in fixed
    assert fixed["phases"][0]["use_stepsize"] is False


def test_rank_candidates_prefers_higher_normalized_fitness() -> None:
    cands = sweep.sample_ga_candidates()[:3]
    runs: list[dict[str, Any]] = []
    for rank_value, cand in zip((0.5, 0.9, 0.7), cands):
        for target in sweep.TUNING_TARGETS:
            for seed in sweep.TUNING_SEEDS:
                runs.append({
                    "candidate_id": cand.candidate_id, "target": target, "seed": seed,
                    "best_fitness": rank_value,
                })
    board = sweep.rank_candidates(cands, runs)
    assert [row["candidate_id"] for row in board] == [cands[1].candidate_id, cands[2].candidate_id, cands[0].candidate_id]
    assert board[0]["rank"] == 1 and board[0]["mean_normalized_best_fitness"] == pytest.approx(1.0)
    assert len(board[0]["per_run"]) == 6


def test_smoke_end_to_end_200_evaluations(tmp_path: Path) -> None:
    summary = sweep.run_smoke_sweep(tmp_path, workers=2)
    assert summary["n_runs"] == 3
    assert summary["n_noisy_records"] == 6
    assert summary["all_max_evaluations_reached"] is True
    for method, rows in summary["checkpoints"].items():
        evals = [int(r["total_evaluations"]) for r in rows]
        fits = [float(r["best_fitness"]) for r in rows]
        assert evals == sorted(evals), method
        assert fits == sorted(fits), method
        assert evals[-1] <= 200
