from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from multiprocessing import cpu_count
from pathlib import Path
from typing import Any

import numpy as np
from build_stage7_qsp_suite import (
    ALLOWED_GATES,
    DEFAULT_SEED,
    DEFAULT_SHOTS,
    OUTPUT_DIR,
    PROJECT_ROOT,
    TARGET_SPECS,
    TargetSpec,
    config_filename,
    evaluate_stage7_noisy,
)
from experiment.config import ExperimentConfig
from experiment.parallel_manager import ParallelExperimentManager
from experiment.test_loader import TestConfigLoader

LOGGER = logging.getLogger(__name__)

SPEC_BY_NAME: dict[str, TargetSpec] = {spec.name: spec for spec in TARGET_SPECS}

TUNING_SEEDS: tuple[int, ...] = (200, 201)
TUNING_TARGETS: tuple[str, ...] = ("GHZ-4", "W-4", "Haar-5")
TUNING_BUDGET: int = 4000
TUNING_RNG_SEED: int = 42

PAIRED_5_SEEDS: tuple[int, ...] = (100, 101, 102, 103, 104)
BUDGET_HORIZON_SEEDS: tuple[int, ...] = PAIRED_5_SEEDS
BUDGET_HORIZON_METHODS: tuple[str, ...] = ("P100_XoverOn", "Tuned_CrossoverGA", "OnePlusOneES")

SUITE_TESTS_DIR: Path = PROJECT_ROOT / "tests" / "Etapa7_Regime_Sweep"
TUNING_TESTS_DIR: Path = SUITE_TESTS_DIR / "tuning"
SMALL_P_AND_TUNED_TESTS_DIR: Path = SUITE_TESTS_DIR / "small_p_and_tuned"
BUDGET_HORIZON_TESTS_DIR: Path = SUITE_TESTS_DIR / "budget_horizon"

RESULTS_BASE_SUBDIR: str = "results/paper_natcomp/runs/regime_sweep"
TUNING_RESULTS_SUBDIR: str = f"{RESULTS_BASE_SUBDIR}/tuning"
SMALL_P_RESULTS_SUBDIR: str = f"{RESULTS_BASE_SUBDIR}/small_p_and_tuned"
BUDGET_HORIZON_RESULTS_SUBDIR: str = f"{RESULTS_BASE_SUBDIR}/budget_horizon"

TUNING_LEADERBOARD_JSON: Path = PROJECT_ROOT / RESULTS_BASE_SUBDIR / "tuning_leaderboard.json"
SMALL_P_NOISY_JSON: Path = PROJECT_ROOT / RESULTS_BASE_SUBDIR / "small_p_and_tuned_noisy.json"
BUDGET_HORIZON_NOISY_JSON: Path = PROJECT_ROOT / RESULTS_BASE_SUBDIR / "budget_horizon_noisy.json"
CONSOLIDATED_EVAL_JSON: Path = OUTPUT_DIR / "ga_regime_sweep_evaluation.json"


@dataclass(frozen=True)
class GAParams:
    population_size: int
    elitism_size: int
    tournament_size: int
    crossover_rate: float
    mutation_rate: float
    crossover_strategy: str
    c_factor: float
    use_stepsize: bool = True


@dataclass(frozen=True)
class GACandidate:
    candidate_id: str
    params: GAParams


@dataclass(frozen=True)
class ESParams:
    c_factor: float | None
    use_stepsize: bool
    fixed_angle_sigma: float | None


@dataclass(frozen=True)
class ESCandidate:
    candidate_id: str
    params: ESParams


@dataclass(frozen=True)
class BudgetTargetPlan:
    target: str
    b_max: int
    checkpoints: tuple[int, ...]


SMALL_GA_P20 = GAParams(
    population_size=20,
    elitism_size=2,
    tournament_size=3,
    crossover_rate=0.70,
    mutation_rate=1.0,
    crossover_strategy="blockwise",
    c_factor=0.85,
    use_stepsize=True,
)

SMALL_GA_P50 = GAParams(
    population_size=50,
    elitism_size=5,
    tournament_size=3,
    crossover_rate=0.70,
    mutation_rate=1.0,
    crossover_strategy="blockwise",
    c_factor=0.85,
    use_stepsize=True,
)

P100_XOVER_ON = GAParams(
    population_size=100,
    elitism_size=10,
    tournament_size=3,
    crossover_rate=0.70,
    mutation_rate=1.0,
    crossover_strategy="blockwise",
    c_factor=0.85,
    use_stepsize=True,
)

DEFAULT_ES_PARAMS = ESParams(
    c_factor=0.85,
    use_stepsize=True,
    fixed_angle_sigma=None,
)

BUDGET_HORIZON_PLAN: dict[str, BudgetTargetPlan] = {
    "GHZ-4": BudgetTargetPlan(
        target="GHZ-4",
        b_max=250_000,
        checkpoints=(20_000, 50_000, 100_000, 150_000, 200_000, 250_000),
    ),
    "W-4": BudgetTargetPlan(
        target="W-4",
        b_max=250_000,
        checkpoints=(20_000, 50_000, 100_000, 150_000, 200_000, 250_000),
    ),
    "Haar-5": BudgetTargetPlan(
        target="Haar-5",
        b_max=150_000,
        checkpoints=(25_000, 50_000, 100_000, 150_000),
    ),
}


def sample_ga_candidates(seed: int = TUNING_RNG_SEED) -> list[GACandidate]:
    """Sample 12 distinct crossover-active GA hyperparameter configurations deterministically."""
    rng = np.random.default_rng(seed)
    pop_choices = (10, 16, 24, 36, 50)
    elite_ratio_choices = (0.10, 0.20)
    pc_choices = (0.35, 0.55, 0.75)
    pm_choices = (0.50, 0.80, 1.00)
    xover_choices = ("singlepoint", "multipoint", "blockwise")
    c_factor_choices = (0.80, 0.85, 0.92)

    seen: set[GAParams] = set()
    candidates: list[GACandidate] = []
    while len(candidates) < 12:
        pop = pop_choices[int(rng.integers(0, len(pop_choices)))]
        r_e = elite_ratio_choices[int(rng.integers(0, len(elite_ratio_choices)))]
        elite = max(2, round(r_e * pop))
        pc = pc_choices[int(rng.integers(0, len(pc_choices)))]
        pm = pm_choices[int(rng.integers(0, len(pm_choices)))]
        strategy = xover_choices[int(rng.integers(0, len(xover_choices)))]
        c_factor = c_factor_choices[int(rng.integers(0, len(c_factor_choices)))]
        params = GAParams(
            population_size=pop,
            elitism_size=elite,
            tournament_size=3,
            crossover_rate=pc,
            mutation_rate=pm,
            crossover_strategy=strategy,
            c_factor=c_factor,
            use_stepsize=True,
        )
        if params in seen:
            continue
        seen.add(params)
        candidates.append(GACandidate(candidate_id=f"GA_{len(candidates) + 1:02d}", params=params))
    return candidates


def enumerate_es_candidates() -> list[ESCandidate]:
    """Enumerate all 12 (1+1)-ES hyperparameter configurations (5 adaptive + 7 fixed sigma)."""
    adaptive_c_factors = (0.75, 0.80, 0.85, 0.90, 0.95)
    fixed_sigmas = (0.10, 0.20, 0.35, 0.50, 0.75, 1.00, math.pi / 4.0)

    candidates: list[ESCandidate] = []
    for c_factor in adaptive_c_factors:
        candidates.append(
            ESCandidate(
                candidate_id=f"ES_{len(candidates) + 1:02d}",
                params=ESParams(c_factor=c_factor, use_stepsize=True, fixed_angle_sigma=None),
            )
        )
    for sigma in fixed_sigmas:
        candidates.append(
            ESCandidate(
                candidate_id=f"ES_{len(candidates) + 1:02d}",
                params=ESParams(c_factor=None, use_stepsize=False, fixed_angle_sigma=sigma),
            )
        )
    return candidates


def generation_ceiling(b_max: int, population_size: int) -> int:
    """Compute a generation ceiling >= b_max // max(1, P) + 2000 and >= 1.05 * b_max / max(1, P)."""
    eff_pop = max(1, population_size)
    return max(int(b_max // eff_pop) + 2000, math.ceil(1.05 * b_max / eff_pop))


def _base_config_dict(
    spec: TargetSpec,
    method: str,
    seed: int,
    budget: int,
    results_subdir: str,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "filename_target_circuit": spec.target_relpath,
        "resume_from_checkpoint": True,
        "num_qubits": spec.num_qubits,
        "min_depth": spec.min_depth,
        "target_depth": spec.target_depth,
        "max_depth": spec.max_depth,
        "max_allowed_cx": spec.max_allowed_cx,
        "allowed_gates": list(ALLOWED_GATES),
        "max_evaluations": budget,
        "results_subdir": results_subdir,
        "backend_seed": DEFAULT_SEED,
        "metadata": {
            "target": spec.name,
            "method": method,
            "num_qubits": spec.num_qubits,
            "budget": budget,
        },
    }


def build_ga_config(
    spec: TargetSpec,
    method: str,
    seed: int,
    params: GAParams,
    results_subdir: str,
    *,
    budget: int | None = None,
    generations: int | None = None,
) -> dict[str, Any]:
    effective_budget = spec.budget if budget is None else int(budget)
    effective_generations = (
        generation_ceiling(effective_budget, params.population_size)
        if generations is None
        else int(generations)
    )
    cfg = _base_config_dict(spec, method, seed, effective_budget, results_subdir)
    cfg.update({
        "optimizer_type": "ga",
        "population_size": params.population_size,
        "elitism_size": params.elitism_size,
        "tournament_size": params.tournament_size,
        "c_factor": params.c_factor,
        "phases": [
            {
                "fitness_evaluator": "CNOT_PENALTY",
                "use_stepsize": params.use_stepsize,
                "use_adaptive_rates": False,
                "crossover_rate": params.crossover_rate,
                "mutation_rate": params.mutation_rate,
                "use_bandit_mutation": False,
                "parent_selection": "TOURNAMENT",
                "survivor_selection": "TOURNAMENT",
                "use_fitness_sharing": False,
                "crossover_strategy": params.crossover_strategy,
                "generations": effective_generations,
                "fidelity_threshold_stop": None,
                "max_evaluations": None,
            }
        ],
    })
    return cfg


def build_es_config(
    spec: TargetSpec,
    method: str,
    seed: int,
    params: ESParams,
    results_subdir: str,
    *,
    budget: int | None = None,
    generations: int | None = None,
) -> dict[str, Any]:
    effective_budget = spec.budget if budget is None else int(budget)
    effective_generations = (
        generation_ceiling(effective_budget, 1)
        if generations is None
        else int(generations)
    )
    cfg = _base_config_dict(spec, method, seed, effective_budget, results_subdir)
    cfg.update({
        "optimizer_type": "one_plus_one_es",
        "population_size": 1,
        "elitism_size": 1,
        "tournament_size": 1,
        "phases": [
            {
                "fitness_evaluator": "CNOT_PENALTY",
                "use_stepsize": params.use_stepsize,
                "use_adaptive_rates": False,
                "crossover_rate": 0.0,
                "mutation_rate": 1.0,
                "use_bandit_mutation": False,
                "parent_selection": "TOURNAMENT",
                "survivor_selection": "TOURNAMENT",
                "use_fitness_sharing": False,
                "crossover_strategy": "singlepoint",
                "generations": effective_generations,
                "fidelity_threshold_stop": None,
                "max_evaluations": None,
            }
        ],
    })
    if params.use_stepsize:
        if params.c_factor is None:
            raise ValueError("Adaptive (1+1)-ES requires c_factor.")
        cfg["c_factor"] = params.c_factor
    else:
        if params.fixed_angle_sigma is None:
            raise ValueError("Fixed-sigma (1+1)-ES requires fixed_angle_sigma.")
        cfg["fixed_angle_sigma"] = params.fixed_angle_sigma
    return cfg


def _write_and_load_configs(
    suite_dir: Path,
    entries: list[tuple[str, dict[str, Any]]],
) -> tuple[list[ExperimentConfig], list[str]]:
    suite_dir.mkdir(parents=True, exist_ok=True)
    expected_names: set[str] = set()
    for fname, cfg_dict in entries:
        expected_names.add(fname)
        (suite_dir / fname).write_text(json.dumps(cfg_dict, indent=4), encoding="utf-8")

    for stale in suite_dir.glob("*.json"):
        if stale.name not in expected_names:
            stale.unlink()

    loader = TestConfigLoader(suite_dir)
    configs, filepaths = loader.load_all(update_json=True)
    if len(configs) != len(entries):
        raise RuntimeError(f"Expected {len(entries)} configs in {suite_dir}, loaded {len(configs)}.")

    last_paths: set[str] = set()
    for cfg in configs:
        paths = list(cfg.config_file_path)
        if not paths:
            raise RuntimeError("Config has no phases.")
        last_paths.add(paths[-1])
    if len(last_paths) != len(entries):
        raise RuntimeError(
            f"Collision detected in result paths under {suite_dir}: {len(last_paths)} unique of {len(entries)}."
        )
    return configs, filepaths


def _read_final_summary(suite_dir: Path, filename: str) -> tuple[dict[str, Any], Path]:
    raw = json.loads((suite_dir / filename).read_text(encoding="utf-8"))
    res_rel = raw["phases"][-1]["result_filepath"]
    res_path = PROJECT_ROOT / res_rel if not Path(res_rel).is_absolute() else Path(res_rel)
    res_data = json.loads(res_path.read_text(encoding="utf-8"))
    return res_data, res_path


def _extract_best_metrics_from_results(res_data: dict[str, Any]) -> tuple[float, float, int, int, str]:
    gens = res_data.get("generations", [])
    summary = res_data.get("summary", {})
    if gens:
        last_gen = gens[-1]
        best_fitness = float(last_gen["best_fitness"])
        best_fidelity = float(last_gen["best_fidelity"])
        best_depth = int(last_gen["best_depth"])
    else:
        best_fitness = 0.0
        best_fidelity = 0.0
        best_depth = 0
    total_evals = int(summary.get("total_fitness_evaluations", 0))
    stopping_reason = str(summary.get("stopping_reason", ""))
    return best_fitness, best_fidelity, best_depth, total_evals, stopping_reason


def rank_candidates(
    candidates: Sequence[GACandidate | ESCandidate],
    run_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rank candidates by mean normalized best_fitness across (target, seed) cells."""
    by_cell: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        by_cell[(str(row["target"]), int(row["seed"]))].append(row)

    cell_max: dict[tuple[str, int], float] = {
        cell: max(float(r["best_fitness"]) for r in rows)
        for cell, rows in by_cell.items()
    }

    by_cand: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        by_cand[str(row["candidate_id"])].append(row)

    board: list[dict[str, Any]] = []
    for cand in candidates:
        c_rows = sorted(by_cand.get(cand.candidate_id, []), key=lambda r: (str(r["target"]), int(r["seed"])))
        norm_scores: list[float] = []
        raw_scores: list[float] = []
        per_run: list[dict[str, Any]] = []
        for r in c_rows:
            cell = (str(r["target"]), int(r["seed"]))
            raw_fit = float(r["best_fitness"])
            denom = cell_max[cell]
            norm_fit = (raw_fit / denom) if denom > 0.0 else 1.0
            norm_scores.append(norm_fit)
            raw_scores.append(raw_fit)
            per_run.append({
                "target": str(r["target"]),
                "seed": int(r["seed"]),
                "best_fitness": raw_fit,
                "normalized_best_fitness": norm_fit,
                "best_fidelity": float(r.get("best_fidelity", 0.0)),
                "best_depth": int(r.get("best_depth", 0)),
                "total_evaluations": int(r.get("total_evaluations", 0)),
                "stopping_reason": str(r.get("stopping_reason", "")),
            })

        mean_norm = float(sum(norm_scores) / len(norm_scores)) if norm_scores else 0.0
        mean_raw = float(sum(raw_scores) / len(raw_scores)) if raw_scores else 0.0
        board.append({
            "candidate_id": cand.candidate_id,
            "params": asdict(cand.params),
            "mean_normalized_best_fitness": mean_norm,
            "mean_raw_best_fitness": mean_raw,
            "n_runs": len(per_run),
            "per_run": per_run,
        })

    board.sort(
        key=lambda row: (
            -float(row["mean_normalized_best_fitness"]),
            -float(row["mean_raw_best_fitness"]),
            str(row["candidate_id"]),
        )
    )
    for idx, row in enumerate(board, start=1):
        row["rank"] = idx
    return board


def extract_budget_checkpoints(
    results_json_path: Path,
    checkpoints: Sequence[int],
) -> list[dict[str, float | int]]:
    """Extract monotonic best metrics at each checkpoint budget from a single trajectory trace."""
    data = json.loads(results_json_path.read_text(encoding="utf-8"))
    generations = data.get("generations", [])
    if not generations:
        raise ValueError(f"No logged generations in {results_json_path}")

    sorted_gens = sorted(generations, key=lambda g: (int(g["total_evaluations"]), int(g.get("generation", 0))))
    extracted: list[dict[str, float | int]] = []
    for budget in checkpoints:
        target_budget = int(budget)
        eligible = [g for g in sorted_gens if int(g["total_evaluations"]) <= target_budget]
        if not eligible:
            first_eval = int(sorted_gens[0]["total_evaluations"])
            raise ValueError(
                f"No logged generation with total_evaluations <= {target_budget} in {results_json_path} "
                f"(earliest={first_eval})"
            )
        chosen = eligible[-1]
        extracted.append({
            "checkpoint_budget": target_budget,
            "generation": int(chosen.get("generation", 0)),
            "total_evaluations": int(chosen["total_evaluations"]),
            "best_fitness": float(chosen["best_fitness"]),
            "best_fidelity": float(chosen["best_fidelity"]),
            "best_depth": int(chosen["best_depth"]),
        })
    return extracted


def _relative_to_root(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def run_tuning(
    workers: int = 4,
    *,
    suite_dir: Path = TUNING_TESTS_DIR,
    results_subdir: str = TUNING_RESULTS_SUBDIR,
    output_path: Path = TUNING_LEADERBOARD_JSON,
    budget: int = TUNING_BUDGET,
) -> dict[str, Any]:
    ga_candidates = sample_ga_candidates()
    es_candidates = enumerate_es_candidates()

    entries: list[tuple[str, dict[str, Any]]] = []
    meta_by_filename: dict[str, tuple[str, str, str, int]] = {}

    for target_name in TUNING_TARGETS:
        spec = SPEC_BY_NAME[target_name]
        for seed in TUNING_SEEDS:
            for ga_cand in ga_candidates:
                fname = config_filename(spec, ga_cand.candidate_id, seed)
                sub = f"{results_subdir}/{ga_cand.candidate_id}"
                cfg = build_ga_config(spec, ga_cand.candidate_id, seed, ga_cand.params, sub, budget=budget)
                entries.append((fname, cfg))
                meta_by_filename[fname] = ("ga", ga_cand.candidate_id, target_name, seed)
            for es_cand in es_candidates:
                fname = config_filename(spec, es_cand.candidate_id, seed)
                sub = f"{results_subdir}/{es_cand.candidate_id}"
                cfg = build_es_config(spec, es_cand.candidate_id, seed, es_cand.params, sub, budget=budget)
                entries.append((fname, cfg))
                meta_by_filename[fname] = ("es", es_cand.candidate_id, target_name, seed)

    configs, filepaths = _write_and_load_configs(suite_dir, entries)
    ParallelExperimentManager(configs=configs, filepaths=filepaths, max_processes=workers).run_all()

    ga_rows: list[dict[str, Any]] = []
    es_rows: list[dict[str, Any]] = []
    for fname, (family, cand_id, target_name, seed) in meta_by_filename.items():
        res_data, _ = _read_final_summary(suite_dir, fname)
        best_fit, best_fid, best_depth, total_evals, stop_reason = _extract_best_metrics_from_results(res_data)
        row = {
            "candidate_id": cand_id,
            "target": target_name,
            "seed": seed,
            "best_fitness": best_fit,
            "best_fidelity": best_fid,
            "best_depth": best_depth,
            "total_evaluations": total_evals,
            "stopping_reason": stop_reason,
        }
        if family == "ga":
            ga_rows.append(row)
        else:
            es_rows.append(row)

    ga_board = rank_candidates(ga_candidates, ga_rows)
    es_board = rank_candidates(es_candidates, es_rows)
    winning_ga = ga_board[0]
    winning_es = es_board[0]
    win_es_params = ESParams(**winning_es["params"])
    es_differs = win_es_params != DEFAULT_ES_PARAMS

    payload = {
        "tuning_seeds": list(TUNING_SEEDS),
        "tuning_targets": list(TUNING_TARGETS),
        "tuning_budget": budget,
        "rng_seed": TUNING_RNG_SEED,
        "ga_candidates": ga_board,
        "es_candidates": es_board,
        "winning_ga": winning_ga,
        "winning_es": winning_es,
        "es_differs_from_default": es_differs,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


def _load_tuning_winners(leaderboard_path: Path = TUNING_LEADERBOARD_JSON) -> tuple[GAParams, ESParams, bool, dict[str, Any]]:
    if not leaderboard_path.exists():
        raise FileNotFoundError(
            f"Tuning leaderboard missing at {leaderboard_path}. Run --run-tuning first."
        )
    data = json.loads(leaderboard_path.read_text(encoding="utf-8"))
    ga_params = GAParams(**data["winning_ga"]["params"])
    es_params = ESParams(**data["winning_es"]["params"])
    es_differs = bool(data.get("es_differs_from_default", es_params != DEFAULT_ES_PARAMS))
    return ga_params, es_params, es_differs, data


def run_small_p_and_tuned(
    workers: int = 4,
    *,
    shots: int = DEFAULT_SHOTS,
    suite_dir: Path = SMALL_P_AND_TUNED_TESTS_DIR,
    results_subdir: str = SMALL_P_RESULTS_SUBDIR,
    output_path: Path = SMALL_P_NOISY_JSON,
    leaderboard_path: Path = TUNING_LEADERBOARD_JSON,
) -> list[dict[str, Any]]:
    tuned_ga, tuned_es, es_differs, _ = _load_tuning_winners(leaderboard_path)
    entries: list[tuple[str, dict[str, Any]]] = []

    for spec in TARGET_SPECS:
        for seed in spec.seeds:
            entries.append((
                config_filename(spec, "Tuned_CrossoverGA", seed),
                build_ga_config(
                    spec,
                    "Tuned_CrossoverGA",
                    seed,
                    tuned_ga,
                    f"{results_subdir}/Tuned_CrossoverGA",
                ),
            ))
        for seed in PAIRED_5_SEEDS:
            entries.append((
                config_filename(spec, "SmallGA_P20_XoverOn", seed),
                build_ga_config(
                    spec,
                    "SmallGA_P20_XoverOn",
                    seed,
                    SMALL_GA_P20,
                    f"{results_subdir}/SmallGA_P20_XoverOn",
                    generations=2500,
                ),
            ))
            entries.append((
                config_filename(spec, "SmallGA_P50_XoverOn", seed),
                build_ga_config(
                    spec,
                    "SmallGA_P50_XoverOn",
                    seed,
                    SMALL_GA_P50,
                    f"{results_subdir}/SmallGA_P50_XoverOn",
                    generations=1200,
                ),
            ))
            if es_differs:
                entries.append((
                    config_filename(spec, "Tuned_OnePlusOneES", seed),
                    build_es_config(
                        spec,
                        "Tuned_OnePlusOneES",
                        seed,
                        tuned_es,
                        f"{results_subdir}/Tuned_OnePlusOneES",
                    ),
                ))

    configs, filepaths = _write_and_load_configs(suite_dir, entries)
    ParallelExperimentManager(configs=configs, filepaths=filepaths, max_processes=workers).run_all()

    return evaluate_stage7_noisy(
        suite_dir=suite_dir,
        output_path=output_path,
        workers=workers,
        shots=shots,
    )


def run_budget_horizon(
    workers: int = 4,
    *,
    shots: int = DEFAULT_SHOTS,
    suite_dir: Path = BUDGET_HORIZON_TESTS_DIR,
    results_subdir: str = BUDGET_HORIZON_RESULTS_SUBDIR,
    output_noisy_path: Path = BUDGET_HORIZON_NOISY_JSON,
    leaderboard_path: Path = TUNING_LEADERBOARD_JSON,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tuned_ga, _, _, _ = _load_tuning_winners(leaderboard_path)

    entries: list[tuple[str, dict[str, Any]]] = []
    trajectory_meta: list[tuple[str, TargetSpec, BudgetTargetPlan, str, int]] = []

    for target_name, plan in BUDGET_HORIZON_PLAN.items():
        spec = SPEC_BY_NAME[target_name]
        for method in BUDGET_HORIZON_METHODS:
            for seed in BUDGET_HORIZON_SEEDS:
                fname = config_filename(spec, method, seed)
                sub = f"{results_subdir}/{method}"
                if method == "P100_XoverOn":
                    cfg = build_ga_config(spec, method, seed, P100_XOVER_ON, sub, budget=plan.b_max)
                elif method == "Tuned_CrossoverGA":
                    cfg = build_ga_config(spec, method, seed, tuned_ga, sub, budget=plan.b_max)
                elif method == "OnePlusOneES":
                    cfg = build_es_config(spec, method, seed, DEFAULT_ES_PARAMS, sub, budget=plan.b_max)
                else:
                    raise ValueError(f"Unknown budget-horizon method: {method}")
                entries.append((fname, cfg))
                trajectory_meta.append((fname, spec, plan, method, seed))

    configs, filepaths = _write_and_load_configs(suite_dir, entries)
    ParallelExperimentManager(configs=configs, filepaths=filepaths, max_processes=workers).run_all()

    checkpoints: list[dict[str, Any]] = []
    for fname, spec, plan, method, seed in trajectory_meta:
        _, res_path = _read_final_summary(suite_dir, fname)
        extracted = extract_budget_checkpoints(res_path, plan.checkpoints)
        rel_res = _relative_to_root(res_path)
        for ckpt in extracted:
            checkpoints.append({
                "target": spec.name,
                "num_qubits": spec.num_qubits,
                "method": method,
                "seed": seed,
                "b_max": plan.b_max,
                "results_file": rel_res,
                **ckpt,
            })

    noisy_records = evaluate_stage7_noisy(
        suite_dir=suite_dir,
        output_path=output_noisy_path,
        workers=workers,
        shots=shots,
    )
    return noisy_records, checkpoints


def consolidate_evaluation(
    *,
    tuning_payload: dict[str, Any] | None = None,
    small_p_records: list[dict[str, Any]] | None = None,
    bh_final_records: list[dict[str, Any]] | None = None,
    bh_checkpoints: list[dict[str, Any]] | None = None,
    output_path: Path = CONSOLIDATED_EVAL_JSON,
) -> dict[str, Any]:
    if tuning_payload is None:
        tuning_payload = json.loads(TUNING_LEADERBOARD_JSON.read_text(encoding="utf-8"))
    if small_p_records is None:
        small_p_records = json.loads(SMALL_P_NOISY_JSON.read_text(encoding="utf-8"))["records"]
    if bh_final_records is None:
        bh_final_records = json.loads(BUDGET_HORIZON_NOISY_JSON.read_text(encoding="utf-8"))["records"]
    if bh_checkpoints is None:
        bh_checkpoints = []
        for target_name, plan in BUDGET_HORIZON_PLAN.items():
            spec = SPEC_BY_NAME[target_name]
            for method in BUDGET_HORIZON_METHODS:
                for seed in BUDGET_HORIZON_SEEDS:
                    fname = config_filename(spec, method, seed)
                    _, res_path = _read_final_summary(BUDGET_HORIZON_TESTS_DIR, fname)
                    rel_res = _relative_to_root(res_path)
                    for ckpt in extract_budget_checkpoints(res_path, plan.checkpoints):
                        bh_checkpoints.append({
                            "target": spec.name,
                            "num_qubits": spec.num_qubits,
                            "method": method,
                            "seed": seed,
                            "b_max": plan.b_max,
                            "results_file": rel_res,
                            **ckpt,
                        })

    payload = {
        "metadata": {
            "generated_at_epoch": time.time(),
            "tuning_seeds": list(TUNING_SEEDS),
            "tuning_targets": list(TUNING_TARGETS),
            "tuning_budget": TUNING_BUDGET,
            "small_p_seeds": list(PAIRED_5_SEEDS),
            "budget_horizon_targets": list(BUDGET_HORIZON_PLAN.keys()),
            "budget_horizon_methods": list(BUDGET_HORIZON_METHODS),
            "budget_horizon_seeds": list(BUDGET_HORIZON_SEEDS),
            "small_p_and_tuned_record_count": len(small_p_records),
            "budget_horizon_final_record_count": len(bh_final_records),
            "budget_horizon_checkpoint_count": len(bh_checkpoints),
        },
        "tuning_protocol": tuning_payload,
        "small_p_and_tuned_records": small_p_records,
        "budget_horizon_final_noisy_records": bh_final_records,
        "budget_horizon_checkpoints": bh_checkpoints,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


def run_smoke_sweep(tmp_root: Path, workers: int = 2) -> dict[str, Any]:
    """Fast 200-evaluation end-to-end smoke test in tmp_path across GA and (1+1)-ES."""
    spec = SPEC_BY_NAME["GHZ-4"]
    smoke_budget = 200
    smoke_checkpoints = (100, 150, 200)
    suite_dir = tmp_root / "tests"
    runs_dir = tmp_root / "runs"

    tuned_ga = sample_ga_candidates()[0].params
    method_configs: list[tuple[str, dict[str, Any]]] = [
        (
            config_filename(spec, "P100_XoverOn", 100),
            build_ga_config(spec, "P100_XoverOn", 100, P100_XOVER_ON, str(runs_dir / "P100"), budget=smoke_budget, generations=10),
        ),
        (
            config_filename(spec, "Tuned_CrossoverGA", 100),
            build_ga_config(spec, "Tuned_CrossoverGA", 100, tuned_ga, str(runs_dir / "TunedGA"), budget=smoke_budget, generations=40),
        ),
        (
            config_filename(spec, "OnePlusOneES", 100),
            build_es_config(spec, "OnePlusOneES", 100, DEFAULT_ES_PARAMS, str(runs_dir / "ES"), budget=smoke_budget, generations=400),
        ),
    ]

    configs, filepaths = _write_and_load_configs(suite_dir, method_configs)
    ParallelExperimentManager(configs=configs, filepaths=filepaths, max_processes=workers).run_all()

    ckpts_by_method: dict[str, list[dict[str, float | int]]] = {}
    all_max_eval_reached = True
    for fname, cfg in method_configs:
        method = str(cfg["metadata"]["method"])
        res_data, res_path = _read_final_summary(suite_dir, fname)
        if str(res_data.get("summary", {}).get("stopping_reason", "")) != "max_evaluations_reached":
            all_max_eval_reached = False
        ckpts_by_method[method] = extract_budget_checkpoints(res_path, smoke_checkpoints)

    noisy_rows = evaluate_stage7_noisy(
        suite_dir=suite_dir,
        output_path=tmp_root / "smoke_noisy.json",
        workers=workers,
        shots=512,
    )
    return {
        "n_runs": len(method_configs),
        "n_noisy_records": len(noisy_rows),
        "all_max_evaluations_reached": all_max_eval_reached,
        "checkpoints": ckpts_by_method,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PHASE_03B: Small-P GA sweep, equal-budget held-out tuning & 20k-250k budget-horizon suite."
    )
    parser.add_argument("--smoke", action="store_true", help="Run fast 200-evaluation end-to-end smoke test in /tmp.")
    parser.add_argument("--run-tuning", action="store_true", help="Run 12 GA + 12 ES equal-budget held-out tuning.")
    parser.add_argument("--run-small-p", action="store_true", help="Run Tuned_CrossoverGA (132) + SmallGA P20/P50 (50 each).")
    parser.add_argument("--run-budget-horizon", action="store_true", help="Run 45 single-trajectory 20k-250k runs.")
    parser.add_argument("--run-all", action="store_true", help="Run tuning, small-p/tuned, budget-horizon, and consolidate.")
    parser.add_argument("--consolidate-only", action="store_true", help="Consolidate existing artifacts into final JSON.")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(10, cpu_count())),
        help="Parallel worker count (default: min(10, cpu_count)).",
    )
    parser.add_argument("--shots", type=int, default=DEFAULT_SHOTS, help="Aer shots per noisy evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - [%(processName)s] - %(message)s",
    )

    if args.smoke:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="ga_regime_smoke_") as tmp_dir:
            summary = run_smoke_sweep(Path(tmp_dir), workers=min(args.workers, 4))
            print(json.dumps(summary, indent=2))
        return

    tuning_payload: dict[str, Any] | None = None
    small_p_records: list[dict[str, Any]] | None = None
    bh_final_records: list[dict[str, Any]] | None = None
    bh_checkpoints: list[dict[str, Any]] | None = None

    if args.run_all or args.run_tuning:
        tuning_payload = run_tuning(workers=args.workers)
    if args.run_all or args.run_small_p:
        small_p_records = run_small_p_and_tuned(workers=args.workers, shots=args.shots)
    if args.run_all or args.run_budget_horizon:
        bh_final_records, bh_checkpoints = run_budget_horizon(workers=args.workers, shots=args.shots)
    if args.run_all or args.consolidate_only:
        consolidated = consolidate_evaluation(
            tuning_payload=tuning_payload,
            small_p_records=small_p_records,
            bh_final_records=bh_final_records,
            bh_checkpoints=bh_checkpoints,
        )
        print(
            f"Consolidated {CONSOLIDATED_EVAL_JSON}: "
            f"small_p={len(consolidated['small_p_and_tuned_records'])}, "
            f"bh_final={len(consolidated['budget_horizon_final_noisy_records'])}, "
            f"bh_ckpts={len(consolidated['budget_horizon_checkpoints'])}"
        )


if __name__ == "__main__":
    main()
