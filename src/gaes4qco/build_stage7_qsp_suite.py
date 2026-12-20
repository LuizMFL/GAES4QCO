from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import logging
import math
import resource
import subprocess
import tarfile
import tempfile
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing import cpu_count, get_context
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from containers import (
    QuantumCircuitContainer,
    _build_coupling_map,
    _build_generic_backend,
    _build_simulation_backend,
)
from experiment.config import ExperimentConfig
from experiment.parallel_manager import ParallelExperimentManager
from experiment.runner import circuits_folder_path
from experiment.test_loader import TestConfigLoader
from generate_benchmarks import (
    DEFAULT_TARGETS_DIR,
    HAAR_PANEL_SEEDS,
    generate_haar_panel_targets,
)
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import DensityMatrix, Statevector, state_fidelity
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)
SUITE_TESTS_DIR = PROJECT_ROOT / "tests" / "Etapa7_QSP_Benchmark"
RQ2_TESTS_DIR = PROJECT_ROOT / "tests" / "Etapa7_RQ2_Controls"
RESULTS_SUBDIR = "results/paper_natcomp/runs"
RQ2_RESULTS_SUBDIR = "results/paper_natcomp/runs/rq2"
OUTPUT_DIR = PROJECT_ROOT / "results" / "paper_natcomp"
DIST_ZENODO_DIR = PROJECT_ROOT / "dist_zenodo"

BASELINES_JSON = OUTPUT_DIR / "qiskit_deterministic_baselines.json"
ANALYTIC_CANONICAL_JSON = OUTPUT_DIR / "analytic_canonical_baselines.json"
NOISY_EVAL_JSON = OUTPUT_DIR / "stage7_noisy_evaluation.json"
RQ2_EVAL_JSON = OUTPUT_DIR / "rq2_ablation_evaluation.json"
P1_MEMETIC_TESTS_DIR = PROJECT_ROOT / "tests" / "Etapa7_P1_Memetic"
P1_MEMETIC_RESULTS_SUBDIR = "results/paper_natcomp/runs/p1_memetic"
P1_MEMETIC_EVAL_JSON = OUTPUT_DIR / "p1_memetic_evaluation.json"
P1_HAAR_TESTS_DIR = PROJECT_ROOT / "tests" / "Etapa7_P1_Haar"
P1_HAAR_RESULTS_SUBDIR = "results/paper_natcomp/runs/p1_haar"
P1_HAAR_PANEL_JSON = OUTPUT_DIR / "haar_generalization_panel.json"
TELEMETRY_SUMMARY_JSON = OUTPUT_DIR / "telemetry_summary.json"
STAGES_1_TO_6_JSON = OUTPUT_DIR / "stages_1_to_6_audit.json"
BEST_CIRCUITS_TAR_GZ = OUTPUT_DIR / "best_circuits.tar.gz"
SHA256SUMS_TXT = OUTPUT_DIR / "SHA256SUMS.txt"
ZENODO_JSON = OUTPUT_DIR / ".zenodo.json"

ALLOWED_GATES: list[str] = [
    "IGate",
    "HGate",
    "RXGate",
    "RYGate",
    "RZGate",
    "CXGate",
]

DEFAULT_SHOTS = 32768
DEFAULT_SEED = 42

NOISY_ROUTING_OPT_LEVELS: tuple[int, int] = (0, 3)
CANONICAL_ROUTING_OPT_LEVEL: int = 3

ROUTING_STAGE_PASSES: frozenset[str] = frozenset({
    "SabreLayout",
    "SabreSwap",
    "BasicSwap",
    "LookaheadSwap",
    "StochasticSwap",
    "VF2PostLayout",
    "ApplyLayout",
    "CheckMap",
})

METHODS: tuple[str, ...] = (
    "MultiPhase_AdaptiveGA",
    "MultiPhase_StaticGA",
    "SinglePhase_CoupledGA",
    "OnePlusOneES",
    "RandomSearch",
)

RQ2_CONTROL_METHODS: tuple[str, ...] = (
    "StaticGA_Matched",
    "StaticGA_PlusStepsize",
    "StaticGA_PlusUCB1",
    "StaticGA_PlusSharing",
    "StaticGA_PlusAdaptiveRates",
    "SinglePhase_Static_Matched",
    "MutationOnlyGA_P100",
    "MuPlusLambdaES_P10",
)

P1_MEMETIC_METHODS: tuple[str, ...] = (
    "OnePlusOneES_COBYLA",
    "HEA_COBYLA",
)

ALL_SUITE_METHODS: tuple[str, ...] = METHODS + RQ2_CONTROL_METHODS + P1_MEMETIC_METHODS

ANALYTIC_CANONICAL_TARGETS: tuple[str, ...] = (
    "GHZ-4",
    "W-4",
    "Dicke-4-2",
    "GHZ-5",
    "W-5",
    "GHZ-6",
    "W-6",
)

HAAR_PANEL_OPTIMIZER_SEEDS: tuple[int, ...] = (100, 101, 102, 103, 104)

HAAR_PANEL_TIER1_METHODS: tuple[str, ...] = (
    "MultiPhase_AdaptiveGA",
    "MultiPhase_StaticGA",
    "OnePlusOneES",
    "OnePlusOneES_COBYLA",
    "HEA_COBYLA",
    "RandomSearch",
)

HAAR_PANEL_TIER2_METHODS: tuple[str, ...] = (
    "OnePlusOneES",
    "OnePlusOneES_COBYLA",
    "HEA_COBYLA",
    "RandomSearch",
)


@dataclass(frozen=True)
class TargetSpec:
    name: str
    num_qubits: int
    target_relpath: str
    seeds: tuple[int, ...]
    budget: int
    min_depth: int
    target_depth: int
    max_depth: int
    max_allowed_cx: int


SEEDS_4Q: tuple[int, ...] = tuple(range(100, 115))
SEEDS_5Q_6Q: tuple[int, ...] = tuple(range(100, 112))

TARGET_SPECS: tuple[TargetSpec, ...] = (
    TargetSpec("GHZ-4", 4, "results/target_circuits/target_GHZ.json", SEEDS_4Q, 20000, 4, 20, 40, 14),
    TargetSpec("W-4", 4, "results/target_circuits/target_W_STATE.json", SEEDS_4Q, 20000, 4, 20, 40, 14),
    TargetSpec("Dicke-4-2", 4, "results/target_circuits/target_DICKE_4_2.json", SEEDS_4Q, 20000, 4, 20, 40, 14),
    TargetSpec("Haar-4", 4, "results/target_circuits/target_HAAR_4.json", SEEDS_4Q, 20000, 4, 20, 40, 14),
    TargetSpec("GHZ-5", 5, "results/target_circuits/target_GHZ_5.json", SEEDS_5Q_6Q, 25000, 5, 25, 50, 35),
    TargetSpec("W-5", 5, "results/target_circuits/target_W_5.json", SEEDS_5Q_6Q, 25000, 5, 25, 50, 35),
    TargetSpec("Haar-5", 5, "results/target_circuits/target_HAAR_5.json", SEEDS_5Q_6Q, 25000, 5, 25, 50, 35),
    TargetSpec("GHZ-6", 6, "results/target_circuits/target_GHZ_6.json", SEEDS_5Q_6Q, 30000, 6, 30, 60, 75),
    TargetSpec("W-6", 6, "results/target_circuits/target_W_6.json", SEEDS_5Q_6Q, 30000, 6, 30, 60, 75),
    TargetSpec("Haar-6", 6, "results/target_circuits/target_HAAR_6.json", SEEDS_5Q_6Q, 30000, 6, 30, 60, 75),
)


@dataclass(frozen=True)
class BackendBundle:
    num_qubits: int
    topology_kind: str
    topology_name: str
    coupling_map: CouplingMap
    backend: GenericBackendV2
    sim_backend: AerSimulator


def _two_phase_matched_static_phases(
    phase0_budget: int,
    *,
    use_stepsize: bool = False,
    use_bandit_mutation: bool = False,
    use_fitness_sharing_ph0: bool = False,
    use_adaptive_rates: bool = False,
) -> list[dict[str, Any]]:
    if use_adaptive_rates:
        ph0_rates: dict[str, Any] = {
            "use_adaptive_rates": True,
            "min_mutation_rate": 0.15,
            "max_mutation_rate": 0.65,
            "min_crossover_rate": 0.45,
            "max_crossover_rate": 0.90,
        }
        ph1_rates: dict[str, Any] = {
            "use_adaptive_rates": True,
            "min_mutation_rate": 0.10,
            "max_mutation_rate": 0.50,
            "min_crossover_rate": 0.50,
            "max_crossover_rate": 0.90,
        }
    else:
        ph0_rates = {
            "use_adaptive_rates": False,
            "crossover_rate": 0.70,
            "mutation_rate": 0.35,
        }
        ph1_rates = {
            "use_adaptive_rates": False,
            "crossover_rate": 0.70,
            "mutation_rate": 0.35,
        }

    phase0: dict[str, Any] = {
        "fitness_evaluator": "DEFAULT",
        "use_stepsize": use_stepsize,
        **ph0_rates,
        "use_bandit_mutation": use_bandit_mutation,
        "parent_selection": "TOURNAMENT",
        "survivor_selection": "TOURNAMENT",
        "use_fitness_sharing": use_fitness_sharing_ph0,
        "crossover_strategy": "blockwise",
        "generations": 300,
        "fidelity_threshold_stop": 0.9999,
        "max_evaluations": phase0_budget,
    }
    phase1: dict[str, Any] = {
        "fitness_evaluator": "CNOT_PENALTY",
        "use_stepsize": use_stepsize,
        **ph1_rates,
        "use_bandit_mutation": use_bandit_mutation,
        "parent_selection": "TOURNAMENT",
        "survivor_selection": "TOURNAMENT",
        "use_fitness_sharing": False,
        "crossover_strategy": "singlepoint",
        "generations": 1000,
        "fidelity_threshold_stop": None,
        "max_evaluations": None,
    }
    return [phase0, phase1]


def build_method_config_dict(
    spec: TargetSpec,
    method: str,
    seed: int,
    results_subdir: str | None = None,
) -> dict[str, Any]:
    """Constroi o dicionario de configuracao JSON para a suite principal (5 metodos) e controles RQ2 (8 metodos)."""
    if method not in ALL_SUITE_METHODS:
        raise ValueError(f"Metodo desconhecido: {method}")

    if results_subdir is not None:
        effective_subdir = results_subdir
    elif method in RQ2_CONTROL_METHODS:
        effective_subdir = RQ2_RESULTS_SUBDIR
    elif method in P1_MEMETIC_METHODS:
        effective_subdir = P1_MEMETIC_RESULTS_SUBDIR
    else:
        effective_subdir = RESULTS_SUBDIR
    phase0_budget = round(0.4 * spec.budget)
    base: dict[str, Any] = {
        "seed": seed,
        "filename_target_circuit": spec.target_relpath,
        "resume_from_checkpoint": True,
        "num_qubits": spec.num_qubits,
        "min_depth": spec.min_depth,
        "target_depth": spec.target_depth,
        "max_depth": spec.max_depth,
        "max_allowed_cx": spec.max_allowed_cx,
        "allowed_gates": list(ALLOWED_GATES),
        "max_evaluations": spec.budget,
        "results_subdir": effective_subdir,
        "backend_seed": DEFAULT_SEED,
        "metadata": {
            "target": spec.name,
            "method": method,
            "num_qubits": spec.num_qubits,
            "budget": spec.budget,
        },
    }

    if method == "MultiPhase_AdaptiveGA":
        base.update({
            "optimizer_type": "ga",
            "population_size": 100,
            "elitism_size": 10,
            "tournament_size": 3,
            "sharing_radius": 0.35,
            "alpha": 1.0,
            "c_factor": 0.85,
            "phases": [
                {
                    "fitness_evaluator": "DEFAULT",
                    "use_stepsize": True,
                    "use_adaptive_rates": True,
                    "min_mutation_rate": 0.15,
                    "max_mutation_rate": 0.65,
                    "min_crossover_rate": 0.45,
                    "max_crossover_rate": 0.90,
                    "use_bandit_mutation": True,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": True,
                    "crossover_strategy": "blockwise",
                    "generations": 300,
                    "fidelity_threshold_stop": 0.9999,
                    "max_evaluations": phase0_budget,
                },
                {
                    "fitness_evaluator": "CNOT_PENALTY",
                    "use_stepsize": True,
                    "use_adaptive_rates": True,
                    "min_mutation_rate": 0.10,
                    "max_mutation_rate": 0.50,
                    "min_crossover_rate": 0.50,
                    "max_crossover_rate": 0.90,
                    "use_bandit_mutation": True,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "singlepoint",
                    "generations": 1000,
                    "fidelity_threshold_stop": None,
                    "max_evaluations": None,
                },
            ],
        })
    elif method == "MultiPhase_StaticGA":
        # Preserved strictly intact (E=2, fixed_angle_sigma omitted -> pi/4) per Patch B6.
        base.update({
            "optimizer_type": "ga",
            "population_size": 100,
            "elitism_size": 2,
            "tournament_size": 3,
            "phases": [
                {
                    "fitness_evaluator": "DEFAULT",
                    "use_stepsize": False,
                    "use_adaptive_rates": False,
                    "crossover_rate": 0.8,
                    "mutation_rate": 0.3,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "blockwise",
                    "generations": 300,
                    "fidelity_threshold_stop": 0.9999,
                    "max_evaluations": phase0_budget,
                },
                {
                    "fitness_evaluator": "CNOT_PENALTY",
                    "use_stepsize": False,
                    "use_adaptive_rates": False,
                    "crossover_rate": 0.8,
                    "mutation_rate": 0.3,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "singlepoint",
                    "generations": 1000,
                    "fidelity_threshold_stop": None,
                    "max_evaluations": None,
                },
            ],
        })
    elif method == "SinglePhase_CoupledGA":
        base.update({
            "optimizer_type": "ga",
            "population_size": 100,
            "elitism_size": 2,
            "tournament_size": 3,
            "c_factor": 0.85,
            "phases": [
                {
                    "fitness_evaluator": "CNOT_PENALTY",
                    "use_stepsize": True,
                    "use_adaptive_rates": False,
                    "crossover_rate": 0.8,
                    "mutation_rate": 0.3,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "blockwise",
                    "generations": 1000,
                    "fidelity_threshold_stop": None,
                    "max_evaluations": None,
                },
            ],
        })
    elif method == "OnePlusOneES":
        base.update({
            "optimizer_type": "one_plus_one_es",
            "population_size": 1,
            "elitism_size": 1,
            "tournament_size": 1,
            "c_factor": 0.85,
            "phases": [
                {
                    "fitness_evaluator": "CNOT_PENALTY",
                    "use_stepsize": True,
                    "use_adaptive_rates": False,
                    "crossover_rate": 0.0,
                    "mutation_rate": 1.0,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "singlepoint",
                    "generations": 35000,
                    "fidelity_threshold_stop": None,
                    "max_evaluations": None,
                },
            ],
        })
    elif method == "RandomSearch":
        base.update({
            "optimizer_type": "random_search",
            "population_size": 100,
            "elitism_size": 1,
            "tournament_size": 1,
            "phases": [
                {
                    "fitness_evaluator": "CNOT_PENALTY",
                    "use_stepsize": False,
                    "use_adaptive_rates": False,
                    "crossover_rate": 0.0,
                    "mutation_rate": 0.0,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "singlepoint",
                    "generations": 400,
                    "fidelity_threshold_stop": None,
                    "max_evaluations": None,
                },
            ],
        })
    # -------------------------------------------------------------------------
    # P0.4b: 8 De-Confounded RQ2 & Paradigm-Bridge Controls (Patch B6)
    # -------------------------------------------------------------------------
    elif method == "StaticGA_Matched":
        base.update({
            "optimizer_type": "ga",
            "population_size": 100,
            "elitism_size": 10,
            "tournament_size": 3,
            "fixed_angle_sigma": 0.5,
            "phases": _two_phase_matched_static_phases(phase0_budget),
        })
    elif method == "StaticGA_PlusStepsize":
        base.update({
            "optimizer_type": "ga",
            "population_size": 100,
            "elitism_size": 10,
            "tournament_size": 3,
            "c_factor": 0.85,
            "phases": _two_phase_matched_static_phases(phase0_budget, use_stepsize=True),
        })
    elif method == "StaticGA_PlusUCB1":
        base.update({
            "optimizer_type": "ga",
            "population_size": 100,
            "elitism_size": 10,
            "tournament_size": 3,
            "fixed_angle_sigma": 0.5,
            "phases": _two_phase_matched_static_phases(phase0_budget, use_bandit_mutation=True),
        })
    elif method == "StaticGA_PlusSharing":
        base.update({
            "optimizer_type": "ga",
            "population_size": 100,
            "elitism_size": 10,
            "tournament_size": 3,
            "fixed_angle_sigma": 0.5,
            "sharing_radius": 0.35,
            "alpha": 1.0,
            "phases": _two_phase_matched_static_phases(phase0_budget, use_fitness_sharing_ph0=True),
        })
    elif method == "StaticGA_PlusAdaptiveRates":
        base.update({
            "optimizer_type": "ga",
            "population_size": 100,
            "elitism_size": 10,
            "tournament_size": 3,
            "fixed_angle_sigma": 0.5,
            "phases": _two_phase_matched_static_phases(phase0_budget, use_adaptive_rates=True),
        })
    elif method == "SinglePhase_Static_Matched":
        base.update({
            "optimizer_type": "ga",
            "population_size": 100,
            "elitism_size": 10,
            "tournament_size": 3,
            "fixed_angle_sigma": 0.5,
            "phases": [
                {
                    "fitness_evaluator": "CNOT_PENALTY",
                    "use_stepsize": False,
                    "use_adaptive_rates": False,
                    "crossover_rate": 0.70,
                    "mutation_rate": 0.35,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "blockwise",
                    "generations": 1000,
                    "fidelity_threshold_stop": None,
                    "max_evaluations": None,
                },
            ],
        })
    elif method == "MutationOnlyGA_P100":
        base.update({
            "optimizer_type": "ga",
            "population_size": 100,
            "elitism_size": 10,
            "tournament_size": 3,
            "c_factor": 0.85,
            "phases": [
                {
                    "fitness_evaluator": "CNOT_PENALTY",
                    "use_stepsize": True,
                    "use_adaptive_rates": False,
                    "crossover_rate": 0.0,
                    "mutation_rate": 1.0,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "singlepoint",
                    "generations": 1000,
                    "fidelity_threshold_stop": None,
                    "max_evaluations": None,
                },
            ],
        })
    elif method == "MuPlusLambdaES_P10":
        base.update({
            "optimizer_type": "ga",
            "population_size": 10,
            "elitism_size": 2,
            "tournament_size": 3,
            "c_factor": 0.85,
            "phases": [
                {
                    "fitness_evaluator": "CNOT_PENALTY",
                    "use_stepsize": True,
                    "use_adaptive_rates": False,
                    "crossover_rate": 0.0,
                    "mutation_rate": 1.0,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "singlepoint",
                    "generations": 5000,
                    "fidelity_threshold_stop": None,
                    "max_evaluations": None,
                },
            ],
        })
    elif method == "OnePlusOneES_COBYLA":
        base.update({
            "optimizer_type": "one_plus_one_es_cobyla",
            "population_size": 1,
            "elitism_size": 1,
            "tournament_size": 1,
            "c_factor": 0.85,
            "phases": [
                {
                    "fitness_evaluator": "CNOT_PENALTY",
                    "use_stepsize": True,
                    "use_adaptive_rates": False,
                    "crossover_rate": 0.0,
                    "mutation_rate": 1.0,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "singlepoint",
                    "generations": 35000,
                    "fidelity_threshold_stop": None,
                    "max_evaluations": None,
                },
            ],
        })
    elif method == "HEA_COBYLA":
        base.update({
            "optimizer_type": "hea_cobyla",
            "population_size": 1,
            "elitism_size": 1,
            "tournament_size": 1,
            "phases": [
                {
                    "fitness_evaluator": "CNOT_PENALTY",
                    "use_stepsize": False,
                    "use_adaptive_rates": False,
                    "crossover_rate": 0.0,
                    "mutation_rate": 0.0,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "singlepoint",
                    "generations": 35000,
                    "fidelity_threshold_stop": None,
                    "max_evaluations": None,
                },
            ],
        })

    return base


def config_filename(spec: TargetSpec, method: str, seed: int) -> str:
    return f"QSP_{spec.num_qubits}q_{spec.name}_{method}_seed{seed}.json"


def _generate_suite_for_methods(
    methods: tuple[str, ...],
    suite_dir: Path,
    results_subdir: str,
    target_specs: tuple[TargetSpec, ...] = TARGET_SPECS,
) -> tuple[list[ExperimentConfig], list[str]]:
    suite_dir.mkdir(parents=True, exist_ok=True)
    expected_filenames: set[str] = set()
    expected_count = sum(len(spec.seeds) for spec in target_specs) * len(methods)

    for spec in target_specs:
        target_abs = PROJECT_ROOT / spec.target_relpath
        if not target_abs.exists():
            raise FileNotFoundError(f"Circuito alvo ausente: {target_abs}")
        for method in methods:
            for seed in spec.seeds:
                fname = config_filename(spec, method, seed)
                expected_filenames.add(fname)
                cfg_dict = build_method_config_dict(
                    spec,
                    method,
                    seed,
                    results_subdir=results_subdir,
                )
                out_path = suite_dir / fname
                out_path.write_text(json.dumps(cfg_dict, indent=4), encoding="utf-8")

    for stale_path in suite_dir.glob("*.json"):
        if stale_path.name not in expected_filenames:
            stale_path.unlink()

    loader = TestConfigLoader(suite_dir)
    configs, filepaths = loader.load_all(update_json=True)

    if len(configs) != expected_count:
        raise RuntimeError(f"Esperado {expected_count} configuracoes, carregado {len(configs)}.")

    last_config_paths: list[str] = []
    expected_budgets_by_target: dict[str, int] = {
        spec.name: spec.budget for spec in target_specs
    }
    for cfg, fname in zip(configs, filepaths):
        paths = list(cfg.config_file_path)
        if not paths:
            raise RuntimeError("Configuracao sem fases.")
        if cfg.phases[-1].fidelity_threshold_stop is not None:
            raise RuntimeError("fidelity_threshold_stop deve ser None na fase final.")
        raw_meta = json.loads((suite_dir / fname).read_text(encoding="utf-8")).get("metadata", {})
        target_name = str(raw_meta.get("target", ""))
        expected_budget = expected_budgets_by_target.get(
            target_name,
            {4: 20000, 5: 25000, 6: 30000}[cfg.num_qubits],
        )
        if cfg.max_evaluations != expected_budget:
            raise RuntimeError(
                f"Orcamento inconsistente para {cfg.num_qubits}q ({target_name}): {cfg.max_evaluations} != {expected_budget}"
            )
        last_config_paths.append(paths[-1])

    unique_paths = set(last_config_paths)
    if len(unique_paths) != expected_count:
        raise RuntimeError(
            f"Colisao detectada nos caminhos finais de resultado: {len(unique_paths)} unicos de {expected_count}."
        )

    return configs, filepaths


def generate_stage7_suite(
    suite_dir: Path = SUITE_TESTS_DIR,
    results_subdir: str = RESULTS_SUBDIR,
) -> tuple[list[ExperimentConfig], list[str]]:
    """Gera os 660 JSONs em `tests/Etapa7_QSP_Benchmark/` e valida unicidade de caminhos."""
    return _generate_suite_for_methods(
        methods=METHODS,
        suite_dir=suite_dir,
        results_subdir=results_subdir,
    )


def generate_rq2_suite(
    suite_dir: Path = RQ2_TESTS_DIR,
    results_subdir: str = RQ2_RESULTS_SUBDIR,
) -> tuple[list[ExperimentConfig], list[str]]:
    """Gera os 1.056 JSONs de controle RQ2 em `tests/Etapa7_RQ2_Controls/` sob `results/paper_natcomp/runs/rq2`."""
    return _generate_suite_for_methods(
        methods=RQ2_CONTROL_METHODS,
        suite_dir=suite_dir,
        results_subdir=results_subdir,
    )


def generate_p1_memetic_suite(
    suite_dir: Path = P1_MEMETIC_TESTS_DIR,
    results_subdir: str = P1_MEMETIC_RESULTS_SUBDIR,
    target_specs: tuple[TargetSpec, ...] = TARGET_SPECS,
) -> tuple[list[ExperimentConfig], list[str]]:
    """Gera os 264 JSONs P1.1b (OnePlusOneES_COBYLA e HEA_COBYLA) sob `results/paper_natcomp/runs/p1_memetic`."""
    return _generate_suite_for_methods(
        methods=P1_MEMETIC_METHODS,
        suite_dir=suite_dir,
        results_subdir=results_subdir,
        target_specs=target_specs,
    )


def load_target_statevectors(
    target_specs: Sequence[TargetSpec] = TARGET_SPECS,
) -> dict[str, tuple[Statevector, int]]:
    """Carrega os Statevectors alvo para os `target_specs` informados."""
    container = QuantumCircuitContainer()
    factory = container.circuit_factory()
    adapter = container.qiskit_adapter()

    targets: dict[str, tuple[Statevector, int]] = {}
    for spec in target_specs:
        data = json.loads((PROJECT_ROOT / spec.target_relpath).read_text(encoding="utf-8"))
        circuit = factory.create_from_dict(data)
        qc = adapter.from_domain(circuit)
        sv = Statevector.from_instruction(qc)
        targets[spec.name] = (sv, int(circuit.count_qubits))
    return targets


def build_backend_pairs() -> dict[tuple[int, str], BackendBundle]:
    """Pre-instancia e reutiliza os 6 pares (backend, sim_backend) para (4,5,6) x (line,ring)."""
    bundles: dict[tuple[int, str], BackendBundle] = {}
    for num_qubits in (4, 5, 6):
        for topo_kind in ("line", "ring"):
            cm = _build_coupling_map(topo_kind, num_qubits)
            assert cm is not None
            backend = _build_generic_backend(
                num_qubits=num_qubits,
                coupling_map_type=topo_kind,
                seed=DEFAULT_SEED,
            )
            sim_backend = _build_simulation_backend(backend, preferred_device="AUTO")
            topo_name = f"{topo_kind}_{num_qubits}"
            bundles[(num_qubits, topo_kind)] = BackendBundle(
                num_qubits=num_qubits,
                topology_kind=topo_kind,
                topology_name=topo_name,
                coupling_map=cm,
                backend=backend,
                sim_backend=sim_backend,
            )
    return bundles


def compute_tvd_from_counts(
    ideal_probs: dict[str, float],
    counts: dict[str, int],
    shots: int,
) -> float:
    measured_probs = {k.replace(" ", ""): v / shots for k, v in counts.items()}
    all_states = set(ideal_probs.keys()) | set(measured_probs.keys())
    p = np.array([ideal_probs.get(k, 0.0) for k in all_states], dtype=float)
    q = np.array([measured_probs.get(k, 0.0) for k in all_states], dtype=float)
    return float(0.5 * np.sum(np.abs(p - q)))


def transpile_with_exact_swap_count(
    qc: QuantumCircuit,
    backend: GenericBackendV2,
    optimization_level: int,
    seed_transpiler: int,
) -> tuple[QuantumCircuit, int]:
    """Transpila no pipeline unificado do backend capturando exatamente os SWAPs inseridos antes do BasisTranslator pos-roteamento."""
    seen_routing = False
    prev_swaps = int(qc.count_ops().get("swap", 0))
    captured_swaps: int | None = None

    def _cb(**kwargs: Any) -> None:
        nonlocal seen_routing, prev_swaps, captured_swaps
        pname = kwargs["pass_"].__class__.__name__
        cur_swaps = int(kwargs["dag"].count_ops().get("swap", 0))
        if pname in ROUTING_STAGE_PASSES:
            seen_routing = True
        if seen_routing and pname == "BasisTranslator" and captured_swaps is None:
            captured_swaps = prev_swaps
        prev_swaps = cur_swaps

    transpiled = transpile(
        qc,
        backend=backend,
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
        callback=_cb,
    )
    swap_count = captured_swaps if captured_swaps is not None else prev_swaps
    return transpiled, swap_count


class NoisyEvaluationDetails(TypedDict):
    noisy_fidelity: float
    tvd: float
    tvd_exact: float
    counts: dict[str, int]
    final_layout: list[int]


def extract_final_logical_to_physical_layout(transpiled: QuantumCircuit) -> list[int]:
    """Return length-n list mapping logical qubit i -> final physical wire p_i."""
    nq = transpiled.num_qubits
    if transpiled.layout is None:
        return list(range(nq))
    mapping = [int(p) for p in transpiled.layout.final_index_layout(filter_ancillas=True)]
    if len(mapping) != nq or sorted(mapping) != list(range(nq)):
        raise ValueError(f"Invalid final_index_layout {mapping} for {nq}-qubit circuit.")
    return mapping


def align_density_matrix_to_logical_wires(
    rho_phys: DensityMatrix | np.ndarray[Any, Any],
    final_layout: Sequence[int],
) -> DensityMatrix:
    """Permute physical-wire density matrix back to logical qubit ordering (0..n-1)."""
    n = len(final_layout)
    mat = np.asarray(rho_phys.data if isinstance(rho_phys, DensityMatrix) else rho_phys, dtype=np.complex128)
    if list(final_layout) == list(range(n)):
        return DensityMatrix(mat)
    tensor = mat.reshape((2,) * (2 * n))
    ket_axes = [n - 1 - int(final_layout[n - 1 - k]) for k in range(n)]
    bra_axes = [n + axis for axis in ket_axes]
    aligned = np.transpose(tensor, axes=ket_axes + bra_axes).reshape((2**n, 2**n))
    return DensityMatrix(aligned)


def compute_exact_tvd_from_density_matrix(
    target_sv: Statevector,
    rho_logical: DensityMatrix,
) -> float:
    """Compute exact pre-readout computational-basis TVD from diag(rho_logical)."""
    p_ideal = np.asarray(target_sv.probabilities(), dtype=np.float64)
    p_noisy = np.clip(np.real(np.diag(np.asarray(rho_logical.data))), 0.0, 1.0)
    s = float(np.sum(p_noisy))
    if s > 0.0:
        p_noisy = p_noisy / s
    return float(0.5 * np.sum(np.abs(p_ideal - p_noisy)))


def evaluate_transpiled_noisy_circuit_detailed(
    transpiled: QuantumCircuit,
    sim_backend: AerSimulator,
    target_sv: Statevector,
    ideal_probs: dict[str, float],
    shots: int,
    seed_simulator: int,
) -> NoisyEvaluationDetails:
    """Executa uma unica passagem no AerSimulator(method='density_matrix') com alinhamento exato de layout logico."""
    final_layout = extract_final_logical_to_physical_layout(transpiled)
    qc_measured = transpiled.copy()
    qc_measured.save_density_matrix(label="rho_noisy")
    creg = ClassicalRegister(qc_measured.num_qubits, "meas")
    qc_measured.add_register(creg)
    for logical_q, physical_q in enumerate(final_layout):
        qc_measured.measure(physical_q, creg[logical_q])

    job = sim_backend.run(qc_measured, shots=shots, seed_simulator=seed_simulator)
    res = job.result()
    rho_noisy = res.data(0)["rho_noisy"]
    rho_logical = align_density_matrix_to_logical_wires(rho_noisy, final_layout)
    noisy_fidelity = min(1.0, max(0.0, float(state_fidelity(target_sv, rho_logical))))
    tvd_exact = compute_exact_tvd_from_density_matrix(target_sv, rho_logical)
    raw_counts = res.get_counts(qc_measured)
    counts: dict[str, int] = {str(k): int(v) for k, v in raw_counts.items()}
    tvd = compute_tvd_from_counts(ideal_probs, counts, shots)
    return {
        "noisy_fidelity": noisy_fidelity,
        "tvd": tvd,
        "tvd_exact": tvd_exact,
        "counts": counts,
        "final_layout": final_layout,
    }


def evaluate_transpiled_noisy_circuit(
    transpiled: QuantumCircuit,
    sim_backend: AerSimulator,
    target_sv: Statevector,
    ideal_probs: dict[str, float],
    shots: int,
    seed_simulator: int,
) -> tuple[float, float, dict[str, int]]:
    """Executa uma unica passagem no AerSimulator(method='density_matrix') extraindo noisy_fidelity pre-leitura e TVD."""
    details = evaluate_transpiled_noisy_circuit_detailed(
        transpiled=transpiled,
        sim_backend=sim_backend,
        target_sv=target_sv,
        ideal_probs=ideal_probs,
        shots=shots,
        seed_simulator=seed_simulator,
    )
    return details["noisy_fidelity"], details["tvd"], details["counts"]


def _resolve_worker_target_sv(
    target_name: str,
    target_circuit_file: str | None = None,
) -> tuple[Statevector, int]:
    if _WORKER_TARGET_SVS is not None and target_name in _WORKER_TARGET_SVS:
        return _WORKER_TARGET_SVS[target_name]
    if target_circuit_file is not None and _WORKER_FACTORY is not None and _WORKER_ADAPTER is not None:
        data = json.loads(Path(target_circuit_file).read_text(encoding="utf-8"))
        circuit = _WORKER_FACTORY.create_from_dict(data)
        qc = _WORKER_ADAPTER.from_domain(circuit)
        sv = Statevector.from_instruction(qc)
        if _WORKER_TARGET_SVS is not None:
            _WORKER_TARGET_SVS[target_name] = (sv, int(circuit.count_qubits))
        return sv, int(circuit.count_qubits)
    raise KeyError(f"Statevector alvo nao carregado para '{target_name}'.")


def _controlled_ry_nn(qc: QuantumCircuit, control: int, target: int, theta: float) -> None:
    """Decompoe Controlled-RY(theta) exclusivamente em {RY, CX} adjacentes."""
    qc.ry(theta / 2.0, target)
    qc.cx(control, target)
    qc.ry(-theta / 2.0, target)
    qc.cx(control, target)


def build_analytic_canonical_circuit(target_name: str) -> QuantumCircuit:
    """
    Constroi o circuito analitico canonico exato (F=1.0) para os alvos estruturados:
    - GHZ-n (n=4,5,6): cadeia linear minima H(0) + CX(0,1)...CX(n-2,n-1)
    - W-n (n=4,5,6): Cruz et al. (2019) cadeia linear O(n) CNOTs em {RY, CX}
    - Dicke-4-2: Bartschi & Eidenbenz (2022) circuito nearest-neighbor 0-SWAP em {RY, CX}
    """
    if target_name in {"GHZ-4", "GHZ-5", "GHZ-6"}:
        n = int(target_name.split("-")[1])
        qc = QuantumCircuit(n)
        qc.h(0)
        for q in range(n - 1):
            qc.cx(q, q + 1)
        return qc

    if target_name in {"W-4", "W-5", "W-6"}:
        n = int(target_name.split("-")[1])
        qc = QuantumCircuit(n)
        qc.ry(math.pi, 0)
        for k in range(n - 1):
            theta = 2.0 * math.acos(math.sqrt(1.0 / (n - k)))
            _controlled_ry_nn(qc, k, k + 1, theta)
            qc.cx(k + 1, k)
        return qc

    if target_name == "Dicke-4-2":
        qc = QuantumCircuit(4)
        qc.ry(math.pi, 1)
        theta1 = 2.0 * math.acos(math.sqrt(1.0 / 6.0))
        theta2 = 2.0 * math.acos(math.sqrt(4.0 / 5.0))
        qc.ry(theta1, 2)
        _controlled_ry_nn(qc, 2, 1, -theta2)

        qc.ry(math.pi, 0)
        qc.ry(math.pi, 3)
        qc.cx(1, 0)
        qc.cx(2, 3)

        qc.cx(1, 2)
        qc.cx(2, 1)
        qc.cx(1, 2)

        qc.cx(0, 1)
        _controlled_ry_nn(qc, 1, 0, math.pi / 2.0)
        qc.cx(0, 1)

        qc.cx(3, 2)
        _controlled_ry_nn(qc, 2, 3, math.pi / 2.0)
        qc.cx(3, 2)
        return qc

    raise ValueError(
        f"Circuito analitico canonico indisponivel para '{target_name}'. "
        f"Suportados: {ANALYTIC_CANONICAL_TARGETS}."
    )


def _evaluate_analytic_canonical_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    assert _WORKER_BUNDLES is not None

    target_name: str = task["target"]
    current_seed: int = int(task["seed"])
    shots: int = int(task["shots"])
    opt_levels: tuple[int, ...] = tuple(int(lvl) for lvl in task.get("opt_levels", NOISY_ROUTING_OPT_LEVELS))
    logical_basis = ["id", "h", "rx", "ry", "rz", "cx"]

    target_sv, nq = _resolve_worker_target_sv(target_name, task.get("target_circuit_file"))
    ideal_probs = target_sv.probabilities_dict()

    qc_canon = build_analytic_canonical_circuit(target_name)
    ideal_sv = Statevector.from_instruction(qc_canon)
    ideal_fidelity = min(1.0, max(0.0, float(state_fidelity(ideal_sv, target_sv))))
    if ideal_fidelity < 1.0 - 1e-12:
        raise RuntimeError(
            f"Fidelidade ideal canonica insuficiente para {target_name}: {ideal_fidelity:.15f}"
        )

    rows: list[dict[str, Any]] = []
    for opt_level in opt_levels:
        logical_qc = transpile(
            qc_canon,
            basis_gates=logical_basis,
            optimization_level=opt_level,
            seed_transpiler=current_seed,
        )
        logical_depth = int(logical_qc.depth())
        logical_cx_count = int(logical_qc.count_ops().get("cx", 0))

        for topo_kind in ("line", "ring"):
            bundle = _WORKER_BUNDLES[(nq, topo_kind)]
            transpiled, swap_count = transpile_with_exact_swap_count(
                qc_canon,
                backend=bundle.backend,
                optimization_level=opt_level,
                seed_transpiler=current_seed,
            )
            physical_depth = int(transpiled.depth())
            routed_cx_count = int(transpiled.count_ops().get("cx", 0))
            details = evaluate_transpiled_noisy_circuit_detailed(
                transpiled=transpiled,
                sim_backend=bundle.sim_backend,
                target_sv=target_sv,
                ideal_probs=ideal_probs,
                shots=shots,
                seed_simulator=current_seed,
            )
            rows.append({
                "num_qubits": nq,
                "target": target_name,
                "method": "Analytic_Canonical",
                "topology": bundle.topology_name,
                "optimization_level": opt_level,
                "ideal_fidelity": ideal_fidelity,
                "logical_depth": logical_depth,
                "logical_cx_count": logical_cx_count,
                "logical_cx": logical_cx_count,
                "physical_depth": physical_depth,
                "routed_cx_count": routed_cx_count,
                "cx_count": routed_cx_count,
                "swap_count": swap_count,
                "tvd": details["tvd"],
                "tvd_exact": details["tvd_exact"],
                "noisy_fidelity": details["noisy_fidelity"],
                "final_layout": details["final_layout"],
                "shots": shots,
                "seed": current_seed,
            })
    return rows


def run_analytic_canonical_baselines(
    backend_bundles: dict[tuple[int, str], BackendBundle] | None = None,
    target_svs: dict[str, tuple[Statevector, int]] | None = None,
    output_path: Path = ANALYTIC_CANONICAL_JSON,
    shots: int = DEFAULT_SHOTS,
    seeds_override: tuple[int, ...] | None = None,
    target_specs: Sequence[TargetSpec] | None = None,
    opt_levels: tuple[int, ...] = NOISY_ROUTING_OPT_LEVELS,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """
    Avalia os circuitos analiticos canonicos (GHZ-4/5/6, W-4/5/6, Dicke-4-2) no pipeline
    identico do P0.2a (opt_level 0 e 3, save_density_matrix + 32.768 shots) em seeds pareadas.
    """
    canonical_specs = (
        tuple(target_specs)
        if target_specs is not None
        else tuple(s for s in TARGET_SPECS if s.name in ANALYTIC_CANONICAL_TARGETS)
    )
    tasks: list[dict[str, Any]] = []
    for spec in canonical_specs:
        if spec.name not in ANALYTIC_CANONICAL_TARGETS:
            raise ValueError(f"Alvo '{spec.name}' nao possui template analitico canonico.")
        active_seeds = seeds_override if seeds_override is not None else spec.seeds
        for current_seed in active_seeds:
            tasks.append({
                "target": spec.name,
                "target_circuit_file": str(PROJECT_ROOT / spec.target_relpath),
                "seed": int(current_seed),
                "shots": int(shots),
                "opt_levels": list(opt_levels),
            })

    records: list[dict[str, Any]] = []
    effective_workers = max(1, min(workers, len(tasks), cpu_count())) if tasks else 1

    if effective_workers == 1:
        global _WORKER_BUNDLES, _WORKER_TARGET_SVS, _WORKER_FACTORY, _WORKER_ADAPTER
        _WORKER_BUNDLES = backend_bundles if backend_bundles is not None else build_backend_pairs()
        _WORKER_TARGET_SVS = target_svs if target_svs is not None else load_target_statevectors(canonical_specs)
        if _WORKER_FACTORY is None or _WORKER_ADAPTER is None:
            qc_container = QuantumCircuitContainer()
            _WORKER_FACTORY = qc_container.circuit_factory()
            _WORKER_ADAPTER = qc_container.qiskit_adapter()
        for task in tasks:
            records.extend(_evaluate_analytic_canonical_task(task))
    else:
        with get_context("spawn").Pool(processes=effective_workers, initializer=_init_noisy_worker) as pool:
            for chunk in pool.imap(_evaluate_analytic_canonical_task, tasks):
                records.extend(chunk)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "total_records": len(records),
            "targets": [s.name for s in canonical_specs],
            "shots": shots,
            "seed_mode": "paired_target_seeds" if seeds_override is None else "override",
            "backend_calibration_seed": DEFAULT_SEED,
            "optimization_levels": [int(lvl) for lvl in opt_levels],
        },
        "records": records,
    }
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return records


def _evaluate_qiskit_baseline_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    assert _WORKER_BUNDLES is not None

    target_name: str = task["target"]
    current_seed: int = task["seed"]
    shots: int = task["shots"]
    opt_levels: tuple[int, ...] = tuple(int(lvl) for lvl in task.get("opt_levels", (0, 1, 2, 3)))
    logical_basis = ["id", "h", "rx", "ry", "rz", "cx"]

    target_sv, nq = _resolve_worker_target_sv(target_name, task.get("target_circuit_file"))
    ideal_probs = target_sv.probabilities_dict()

    qc_prep = QuantumCircuit(nq)
    qc_prep.prepare_state(target_sv.data)

    rows: list[dict[str, Any]] = []
    for opt_level in opt_levels:
        logical_qc = transpile(
            qc_prep,
            basis_gates=logical_basis,
            optimization_level=opt_level,
            seed_transpiler=current_seed,
        )
        logical_depth = int(logical_qc.depth())
        logical_cx_count = int(logical_qc.count_ops().get("cx", 0))

        for topo_kind in ("line", "ring"):
            bundle = _WORKER_BUNDLES[(nq, topo_kind)]
            transpiled, swap_count = transpile_with_exact_swap_count(
                qc_prep,
                backend=bundle.backend,
                optimization_level=opt_level,
                seed_transpiler=current_seed,
            )
            physical_depth = int(transpiled.depth())
            cx_count = int(transpiled.count_ops().get("cx", 0))

            details = evaluate_transpiled_noisy_circuit_detailed(
                transpiled=transpiled,
                sim_backend=bundle.sim_backend,
                target_sv=target_sv,
                ideal_probs=ideal_probs,
                shots=shots,
                seed_simulator=current_seed,
            )

            rows.append({
                "num_qubits": nq,
                "target": target_name,
                "topology": bundle.topology_name,
                "optimization_level": opt_level,
                "logical_depth": logical_depth,
                "logical_cx_count": logical_cx_count,
                "physical_depth": physical_depth,
                "cx_count": cx_count,
                "swap_count": swap_count,
                "tvd": details["tvd"],
                "tvd_exact": details["tvd_exact"],
                "noisy_fidelity": details["noisy_fidelity"],
                "final_layout": details["final_layout"],
                "shots": shots,
                "seed": current_seed,
            })
    return rows


def run_qiskit_deterministic_baselines(
    backend_bundles: dict[tuple[int, str], BackendBundle] | None = None,
    target_svs: dict[str, tuple[Statevector, int]] | None = None,
    output_path: Path = BASELINES_JSON,
    shots: int = DEFAULT_SHOTS,
    seeds_override: tuple[int, ...] | None = None,
    target_specs: tuple[TargetSpec, ...] = TARGET_SPECS,
    opt_levels: tuple[int, ...] = (0, 1, 2, 3),
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Executa os 1.056 baselines pareados por seed do Qiskit (132 pares alvo-seed x 2 topologias x opt_level 0..3)."""
    tasks: list[dict[str, Any]] = []
    for spec in target_specs:
        active_seeds = seeds_override if seeds_override is not None else spec.seeds
        for current_seed in active_seeds:
            tasks.append({
                "target": spec.name,
                "target_circuit_file": str(PROJECT_ROOT / spec.target_relpath),
                "seed": int(current_seed),
                "shots": int(shots),
                "opt_levels": list(opt_levels),
            })

    records: list[dict[str, Any]] = []
    effective_workers = max(1, min(workers, len(tasks), cpu_count())) if tasks else 1

    if effective_workers == 1:
        global _WORKER_BUNDLES, _WORKER_TARGET_SVS, _WORKER_FACTORY, _WORKER_ADAPTER
        _WORKER_BUNDLES = backend_bundles if backend_bundles is not None else build_backend_pairs()
        _WORKER_TARGET_SVS = target_svs if target_svs is not None else load_target_statevectors(target_specs)
        if _WORKER_FACTORY is None or _WORKER_ADAPTER is None:
            qc_container = QuantumCircuitContainer()
            _WORKER_FACTORY = qc_container.circuit_factory()
            _WORKER_ADAPTER = qc_container.qiskit_adapter()
        for task in tasks:
            records.extend(_evaluate_qiskit_baseline_task(task))
    else:
        with get_context("spawn").Pool(processes=effective_workers, initializer=_init_noisy_worker) as pool:
            for chunk in pool.imap(_evaluate_qiskit_baseline_task, tasks):
                records.extend(chunk)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "total_records": len(records),
            "shots": shots,
            "seed_mode": "paired_target_seeds" if seeds_override is None else "override",
            "seeds_4q": list(SEEDS_4Q) if seeds_override is None else list(seeds_override),
            "seeds_5q_6q": list(SEEDS_5Q_6Q) if seeds_override is None else list(seeds_override),
            "backend_calibration_seed": DEFAULT_SEED,
            "optimization_levels": [int(lvl) for lvl in opt_levels],
        },
        "records": records,
    }
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return records


def _resolve_best_circuit_path(
    last_config_path: Path,
    last_summary: dict[str, Any],
) -> Path:
    circuits_dir = Path(circuits_folder_path(last_config_path))
    best_name = last_summary.get("best_circuit_filename")
    if isinstance(best_name, str) and best_name:
        candidate = circuits_dir / best_name
        if candidate.exists():
            return candidate
    ranked = sorted(circuits_dir.glob("rank_000_*.json"))
    if ranked:
        return ranked[0]
    all_json = sorted(circuits_dir.glob("*.json"))
    if all_json:
        return all_json[0]
    raise FileNotFoundError(f"Nenhum circuito final encontrado em {circuits_dir}")


_WORKER_BUNDLES: dict[tuple[int, str], BackendBundle] | None = None
_WORKER_TARGET_SVS: dict[str, tuple[Statevector, int]] | None = None
_WORKER_FACTORY: Any = None
_WORKER_ADAPTER: Any = None


def _init_noisy_worker() -> None:
    global _WORKER_BUNDLES, _WORKER_TARGET_SVS, _WORKER_FACTORY, _WORKER_ADAPTER
    _WORKER_BUNDLES = build_backend_pairs()
    _WORKER_TARGET_SVS = load_target_statevectors()
    qc_container = QuantumCircuitContainer()
    _WORKER_FACTORY = qc_container.circuit_factory()
    _WORKER_ADAPTER = qc_container.qiskit_adapter()


def _evaluate_single_run_noisy(task: dict[str, Any]) -> list[dict[str, Any]]:
    assert _WORKER_BUNDLES is not None
    assert _WORKER_TARGET_SVS is not None
    assert _WORKER_FACTORY is not None
    assert _WORKER_ADAPTER is not None

    num_qubits: int = task["num_qubits"]
    target_name: str = task["target"]
    method: str = task["method"]
    seed: int = task["seed"]
    budget: int = task["budget"]
    shots: int = task["shots"]
    eval_seed: int = int(task.get("eval_seed", seed))
    circuit_path = Path(task["circuit_file"])
    total_evaluations: int = task["total_evaluations"]
    final_stopping_reason: str = task["final_stopping_reason"]

    target_sv, _ = _resolve_worker_target_sv(target_name, task.get("target_circuit_file"))
    ideal_probs = target_sv.probabilities_dict()

    circ_data = json.loads(circuit_path.read_text(encoding="utf-8"))
    opt_circuit = _WORKER_FACTORY.create_from_dict(circ_data)
    qiskit_opt = _WORKER_ADAPTER.from_domain(opt_circuit)

    ideal_sv = Statevector.from_instruction(qiskit_opt)
    ideal_fidelity = min(1.0, max(0.0, float(state_fidelity(ideal_sv, target_sv))))
    logical_depth = int(opt_circuit.depth)
    cx_count = int(opt_circuit.get_cx_count())
    rel_circuit_file = (
        str(circuit_path.relative_to(PROJECT_ROOT))
        if circuit_path.is_relative_to(PROJECT_ROOT)
        else str(circuit_path)
    )

    rows: list[dict[str, Any]] = []
    for topo_kind in ("line", "ring"):
        bundle = _WORKER_BUNDLES[(num_qubits, topo_kind)]
        by_opt: dict[int, dict[str, int | float]] = {}
        final_layout_by_opt: dict[int, list[int]] = {}

        for opt_level in NOISY_ROUTING_OPT_LEVELS:
            transpiled, swap_count = transpile_with_exact_swap_count(
                qiskit_opt,
                backend=bundle.backend,
                optimization_level=opt_level,
                seed_transpiler=eval_seed,
            )
            physical_depth = int(transpiled.depth())
            routed_cx_count = int(transpiled.count_ops().get("cx", 0))
            details = evaluate_transpiled_noisy_circuit_detailed(
                transpiled=transpiled,
                sim_backend=bundle.sim_backend,
                target_sv=target_sv,
                ideal_probs=ideal_probs,
                shots=shots,
                seed_simulator=eval_seed,
            )
            by_opt[opt_level] = {
                "physical_depth": physical_depth,
                "routed_cx_count": routed_cx_count,
                "swap_count": swap_count,
                "tvd": details["tvd"],
                "tvd_exact": details["tvd_exact"],
                "noisy_fidelity": details["noisy_fidelity"],
            }
            final_layout_by_opt[opt_level] = details["final_layout"]

        canon = by_opt[CANONICAL_ROUTING_OPT_LEVEL]
        opt0 = by_opt[0]
        opt3 = by_opt[3]

        rows.append({
            "num_qubits": num_qubits,
            "target": target_name,
            "method": method,
            "seed": seed,
            "topology": bundle.topology_name,
            "budget": budget,
            "ideal_fidelity": ideal_fidelity,
            "total_evaluations": total_evaluations,
            "final_stopping_reason": final_stopping_reason,
            "logical_depth": logical_depth,
            "cx_count": cx_count,
            "physical_depth": int(canon["physical_depth"]),
            "routed_cx_count": int(canon["routed_cx_count"]),
            "swap_count": int(canon["swap_count"]),
            "tvd": float(canon["tvd"]),
            "tvd_exact": float(canon["tvd_exact"]),
            "noisy_fidelity": float(canon["noisy_fidelity"]),
            "final_layout": list(final_layout_by_opt[CANONICAL_ROUTING_OPT_LEVEL]),
            "physical_depth_opt0": int(opt0["physical_depth"]),
            "routed_cx_count_opt0": int(opt0["routed_cx_count"]),
            "swap_count_opt0": int(opt0["swap_count"]),
            "tvd_opt0": float(opt0["tvd"]),
            "tvd_exact_opt0": float(opt0["tvd_exact"]),
            "noisy_fidelity_opt0": float(opt0["noisy_fidelity"]),
            "final_layout_opt0": list(final_layout_by_opt[0]),
            "physical_depth_opt3": int(opt3["physical_depth"]),
            "routed_cx_count_opt3": int(opt3["routed_cx_count"]),
            "swap_count_opt3": int(opt3["swap_count"]),
            "tvd_opt3": float(opt3["tvd"]),
            "tvd_exact_opt3": float(opt3["tvd_exact"]),
            "noisy_fidelity_opt3": float(opt3["noisy_fidelity"]),
            "final_layout_opt3": list(final_layout_by_opt[3]),
            "circuit_file": rel_circuit_file,
        })
    return rows


def collect_run_evaluation_tasks(
    suite_dir: Path = SUITE_TESTS_DIR,
    shots: int = DEFAULT_SHOTS,
    sim_seed: int | None = None,
) -> list[dict[str, Any]]:
    loader = TestConfigLoader(suite_dir)
    tasks: list[dict[str, Any]] = []

    for json_path in sorted(suite_dir.glob("*.json")):
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        meta = raw.get("metadata", {})
        exp_cfg = loader._build_experiment(raw)
        config_paths = [Path(p) for p in exp_cfg.config_file_path]

        total_evaluations = 0
        last_summary: dict[str, Any] = {}
        for cfg_path in config_paths:
            res_path = Path(str(cfg_path).replace("_config.json", "_results.json"))
            if not res_path.exists():
                raise FileNotFoundError(f"Resultado de fase ausente: {res_path}")
            res_data = json.loads(res_path.read_text(encoding="utf-8"))
            summary = res_data.get("summary", {})
            total_evaluations += int(summary.get("total_fitness_evaluations", 0))
            last_summary = summary

        best_circuit_path = _resolve_best_circuit_path(config_paths[-1], last_summary)
        run_seed = int(exp_cfg.seed)
        eval_seed = run_seed if sim_seed is None else int(sim_seed)
        tasks.append({
            "num_qubits": int(exp_cfg.num_qubits),
            "target": str(meta["target"]),
            "target_circuit_file": str(PROJECT_ROOT / raw["filename_target_circuit"]),
            "method": str(meta["method"]),
            "seed": run_seed,
            "budget": int(meta["budget"]),
            "shots": shots,
            "eval_seed": eval_seed,
            "circuit_file": str(best_circuit_path),
            "total_evaluations": total_evaluations,
            "final_stopping_reason": str(last_summary.get("stopping_reason", "")),
        })
    return tasks


def evaluate_stage7_noisy(
    suite_dir: Path = SUITE_TESTS_DIR,
    output_path: Path = NOISY_EVAL_JSON,
    workers: int = 8,
    shots: int = DEFAULT_SHOTS,
    sim_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Avalia todos os melhores circuitos de uma suite sob ruido NISQ em line_n e ring_n nos niveis O0 e O3."""
    tasks = collect_run_evaluation_tasks(suite_dir=suite_dir, shots=shots, sim_seed=sim_seed)
    all_records: list[dict[str, Any]] = []

    effective_workers = max(1, min(workers, len(tasks), cpu_count())) if tasks else 1
    if effective_workers == 1:
        _init_noisy_worker()
        for task in tasks:
            all_records.extend(_evaluate_single_run_noisy(task))
    else:
        with get_context("spawn").Pool(processes=effective_workers, initializer=_init_noisy_worker) as pool:
            for chunk in pool.imap(_evaluate_single_run_noisy, tasks):
                all_records.extend(chunk)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "total_records": len(all_records),
            "shots": shots,
            "seed_mode": "paired_run_seed" if sim_seed is None else "fixed_override",
            "seed_override": sim_seed,
            "backend_calibration_seed": DEFAULT_SEED,
            "routing_optimization_levels": list(NOISY_ROUTING_OPT_LEVELS),
            "canonical_optimization_level": CANONICAL_ROUTING_OPT_LEVEL,
        },
        "records": all_records,
    }
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return all_records


def evaluate_rq2_noisy(
    suite_dir: Path = RQ2_TESTS_DIR,
    output_path: Path = RQ2_EVAL_JSON,
    workers: int = 8,
    shots: int = DEFAULT_SHOTS,
    sim_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Avalia os 1.056 controles RQ2 sob ruido NISQ em line_n e ring_n nos niveis O0 e O3 (2.112 registros)."""
    return evaluate_stage7_noisy(
        suite_dir=suite_dir,
        output_path=output_path,
        workers=workers,
        shots=shots,
        sim_seed=sim_seed,
    )


def consolidate_telemetry_summary(
    suite_dirs: Sequence[Path] = (
        SUITE_TESTS_DIR,
        RQ2_TESTS_DIR,
        PROJECT_ROOT / "tests" / "Etapa7_RQ2_Factorial",
        PROJECT_ROOT / "tests" / "Etapa7_Regime_Sweep",
        PROJECT_ROOT / "tests" / "Etapa7_Operator_Diagnostics",
    ),
    output_path: Path = TELEMETRY_SUMMARY_JSON,
) -> dict[str, Any]:
    """Consolida telemetria de operadores (UCB1, sharing, D_5dec vs D_skel, sigma, crossover) das rodadas concluidas."""
    run_phase_records: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    for suite_dir in suite_dirs:
        if not suite_dir.exists():
            continue
        json_files = sorted(
            p for p in suite_dir.rglob("*.json") if p.parent.name not in {"tuning", "budget_horizon"}
        )
        if not json_files:
            continue
        loader = TestConfigLoader(suite_dir)
        for json_path in json_files:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            meta = raw.get("metadata", {})
            exp_cfg = loader._build_experiment(raw)
            config_paths = [Path(p) for p in exp_cfg.config_file_path]
            method = str(meta.get("method", ""))
            target = str(meta.get("target", ""))

            for phase_idx, cfg_path in enumerate(config_paths):
                res_path = Path(str(cfg_path).replace("_config.json", "_results.json"))
                if not res_path.exists():
                    continue
                res_data = json.loads(res_path.read_text(encoding="utf-8"))
                summary = res_data.get("summary", {})
                generations = res_data.get("generations", [])
                tel = summary.get("telemetry")
                if not isinstance(tel, dict):
                    for gen_entry in reversed(generations):
                        if isinstance(gen_entry.get("telemetry"), dict):
                            tel = gen_entry["telemetry"]
                            break
                if not isinstance(tel, dict):
                    continue

                checkpoint_div: list[dict[str, Any]] = []
                for gen_entry in generations:
                    gtel = gen_entry.get("telemetry")
                    if isinstance(gtel, dict):
                        checkpoint_div.append({
                            "generation": int(gen_entry.get("generation", 0)),
                            "d_5dec": gtel.get("d_5dec"),
                            "d_skel": gtel.get("d_skel", gtel.get("skeleton_diversity")),
                        })

                rec = {
                    "suite": suite_dir.name,
                    "method": method,
                    "target": target,
                    "num_qubits": int(exp_cfg.num_qubits),
                    "seed": int(exp_cfg.seed),
                    "phase_index": phase_idx,
                    "ucb1_arm_shares": tel.get("ucb1_arm_shares", {}),
                    "ucb1_mean_rewards": tel.get("ucb1_mean_rewards", {}),
                    "operator_cx_deltas": tel.get("operator_cx_deltas", {}),
                    "mutation_total_applications": tel.get("mutation_total_applications", 0),
                    "fraction_shared": tel.get("fraction_shared"),
                    "mean_niche_count": tel.get("mean_niche_count"),
                    "max_niche_count": tel.get("max_niche_count"),
                    "d_5dec": tel.get("d_5dec"),
                    "d_skel": tel.get("d_skel", tel.get("skeleton_diversity")),
                    "sigma_quantiles": tel.get("sigma_quantiles"),
                    "crossover_vs_mutation_delta_fid": tel.get("crossover_vs_mutation_delta_fid"),
                    "diversity_checkpoints": checkpoint_div,
                }
                run_phase_records.append(rec)
                grouped[(method, phase_idx)].append(rec)

    by_method_phase: list[dict[str, Any]] = []
    for (method, phase_idx), items in sorted(grouped.items()):
        arm_shares_acc: dict[str, list[float]] = defaultdict(list)
        arm_rewards_acc: dict[str, list[float]] = defaultdict(list)
        arm_cx_acc: dict[str, list[float]] = defaultdict(list)
        frac_shared_vals: list[float] = []
        niche_mean_vals: list[float] = []
        d5_vals: list[float] = []
        dskel_vals: list[float] = []
        sigma_med_vals: list[float] = []
        xover_delta_vals: list[float] = []

        for item in items:
            for k, v in (item.get("ucb1_arm_shares") or {}).items():
                if v is not None:
                    arm_shares_acc[str(k)].append(float(v))
            for k, v in (item.get("ucb1_mean_rewards") or {}).items():
                if v is not None:
                    arm_rewards_acc[str(k)].append(float(v))
            for k, v in (item.get("operator_cx_deltas") or {}).items():
                if v is not None:
                    arm_cx_acc[str(k)].append(float(v))
            if item.get("fraction_shared") is not None:
                frac_shared_vals.append(float(item["fraction_shared"]))
            if item.get("mean_niche_count") is not None:
                niche_mean_vals.append(float(item["mean_niche_count"]))
            if item.get("d_5dec") is not None:
                d5_vals.append(float(item["d_5dec"]))
            if item.get("d_skel") is not None:
                dskel_vals.append(float(item["d_skel"]))
            sq = item.get("sigma_quantiles")
            if isinstance(sq, dict) and sq.get("median") is not None:
                sigma_med_vals.append(float(sq["median"]))
            if item.get("crossover_vs_mutation_delta_fid") is not None:
                xover_delta_vals.append(float(item["crossover_vs_mutation_delta_fid"]))

        by_method_phase.append({
            "method": method,
            "phase_index": phase_idx,
            "n_runs": len(items),
            "median_ucb1_arm_shares": {k: float(np.median(vs)) for k, vs in sorted(arm_shares_acc.items()) if vs},
            "median_ucb1_mean_rewards": {k: float(np.median(vs)) for k, vs in sorted(arm_rewards_acc.items()) if vs},
            "median_operator_cx_deltas": {k: float(np.median(vs)) for k, vs in sorted(arm_cx_acc.items()) if vs},
            "median_fraction_shared": float(np.median(frac_shared_vals)) if frac_shared_vals else None,
            "median_mean_niche_count": float(np.median(niche_mean_vals)) if niche_mean_vals else None,
            "median_d_5dec_final": float(np.median(d5_vals)) if d5_vals else None,
            "median_d_skel_final": float(np.median(dskel_vals)) if dskel_vals else None,
            "median_sigma_median": float(np.median(sigma_med_vals)) if sigma_med_vals else None,
            "median_crossover_vs_mutation_delta_fid": (
                float(np.median(xover_delta_vals)) if xover_delta_vals else None
            ),
        })

    payload = {
        "metadata": {
            "total_phase_records": len(run_phase_records),
            "suites_scanned": [str(d.name) for d in suite_dirs if d.exists()],
        },
        "by_method_phase": by_method_phase,
        "runs": run_phase_records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


def _norm_upper(val: Any) -> str | None:
    if val is None:
        return None
    return str(val).upper()


def _norm_lower(val: Any) -> str | None:
    if val is None:
        return None
    return str(val).lower()


def consolidate_stages_1_to_6(output_path: Path = STAGES_1_TO_6_JSON) -> dict[str, Any]:
    """Consolida em modo somente-leitura os logs reais historicos das Etapas 1 a 6 (incluindo selecao/crossover/orcamentos)."""
    stage_dirs = sorted(
        d
        for d in (PROJECT_ROOT / "tests").glob("Etapa*")
        if d.is_dir() and not d.name.startswith("Etapa7")
    )

    stages_summary: dict[str, Any] = {}
    total_configs = 0
    all_stage_evals: list[int] = []

    for stage_dir in stage_dirs:
        runs: list[dict[str, Any]] = []
        stage_targets: set[str] = set()
        stopping_reasons: dict[str, int] = {}

        for cfg_file in sorted(stage_dir.glob("*.json")):
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            target = str(raw.get("filename_target_circuit", ""))
            if target:
                stage_targets.add(target)

            phases = raw.get("phases", [])
            phase_summaries: list[dict[str, Any]] = []
            total_evals = 0
            total_duration = 0.0
            final_best_fitness: float | None = None
            final_best_fidelity: float | None = None
            final_best_depth: int | None = None
            final_stopping_reason = ""
            best_circuit_filename = ""

            first_phase = phases[0] if phases else {}
            last_phase = phases[-1] if phases else {}
            first_parent_sel = _norm_upper(first_phase.get("parent_selection"))
            first_survivor_sel = _norm_upper(first_phase.get("survivor_selection"))
            first_crossover_strat = _norm_lower(first_phase.get("crossover_strategy"))
            final_fitness_eval = _norm_upper(last_phase.get("fitness_evaluator"))

            for idx, phase in enumerate(phases):
                rel_res = phase.get("result_filepath")
                if not rel_res:
                    continue
                res_path = PROJECT_ROOT / rel_res
                if not res_path.exists():
                    continue
                res_data = json.loads(res_path.read_text(encoding="utf-8"))
                summary = res_data.get("summary", {})
                generations = res_data.get("generations", [])
                last_gen = generations[-1] if generations else {}

                evals = int(summary.get("total_fitness_evaluations", 0))
                dur = float(summary.get("phase_duration_seconds", 0.0))
                total_evals += evals
                total_duration += dur

                phase_info = {
                    "phase_index": idx,
                    "fitness_evaluator": _norm_upper(phase.get("fitness_evaluator")),
                    "parent_selection": _norm_upper(phase.get("parent_selection")),
                    "survivor_selection": _norm_upper(phase.get("survivor_selection")),
                    "crossover_strategy": _norm_lower(phase.get("crossover_strategy")),
                    "result_filepath": rel_res,
                    "generations_executed": int(summary.get("total_generations_executed", 0)),
                    "total_fitness_evaluations": evals,
                    "duration_seconds": dur,
                    "stopping_reason": str(summary.get("stopping_reason", "")),
                    "best_fitness": last_gen.get("best_fitness"),
                    "best_fidelity": last_gen.get("best_fidelity"),
                    "best_depth": last_gen.get("best_depth"),
                }
                phase_summaries.append(phase_info)

                if idx == len(phases) - 1:
                    final_best_fitness = last_gen.get("best_fitness")
                    final_best_fidelity = last_gen.get("best_fidelity")
                    final_best_depth = last_gen.get("best_depth")
                    final_stopping_reason = str(summary.get("stopping_reason", ""))
                    best_circuit_filename = str(summary.get("best_circuit_filename", ""))

            if final_stopping_reason:
                stopping_reasons[final_stopping_reason] = stopping_reasons.get(final_stopping_reason, 0) + 1

            all_stage_evals.append(total_evals)
            runs.append({
                "config_filename": cfg_file.name,
                "seed": raw.get("seed"),
                "target": target,
                "num_phases": len(phases),
                "parent_selection": first_parent_sel,
                "survivor_selection": first_survivor_sel,
                "crossover_strategy": first_crossover_strat,
                "fitness_evaluator": final_fitness_eval,
                "first_phase_survivor_selection": first_survivor_sel,
                "final_phase_fitness_evaluator": final_fitness_eval,
                "total_evaluations": total_evals,
                "total_duration_seconds": total_duration,
                "final_best_fitness": final_best_fitness,
                "final_best_fidelity": final_best_fidelity,
                "final_best_depth": final_best_depth,
                "final_stopping_reason": final_stopping_reason,
                "best_circuit_filename": best_circuit_filename,
                "phase_summaries": phase_summaries,
            })

        total_configs += len(runs)
        fidelities = [float(r["final_best_fidelity"]) for r in runs if r["final_best_fidelity"] is not None]
        depths = [int(r["final_best_depth"]) for r in runs if r["final_best_depth"] is not None]
        evals_stage = [int(r["total_evaluations"]) for r in runs]

        stages_summary[stage_dir.name] = {
            "num_configs": len(runs),
            "targets": sorted(stage_targets),
            "stopping_reasons": stopping_reasons,
            "min_evaluations": int(min(evals_stage)) if evals_stage else None,
            "median_evaluations": float(np.median(evals_stage)) if evals_stage else None,
            "max_evaluations": int(max(evals_stage)) if evals_stage else None,
            "median_best_fidelity": float(np.median(fidelities)) if fidelities else None,
            "median_best_depth": float(np.median(depths)) if depths else None,
            "runs": runs,
        }

    ranking_files = sorted((PROJECT_ROOT / "results").glob("final_benchmark_ranking_Etapa*.json"))
    audit = {
        "metadata": {
            "num_stages": len(stages_summary),
            "total_configs": total_configs,
            "min_evaluations": int(min(all_stage_evals)) if all_stage_evals else None,
            "median_evaluations": float(np.median(all_stage_evals)) if all_stage_evals else None,
            "max_evaluations": int(max(all_stage_evals)) if all_stage_evals else None,
            "ranking_archives_found": [f.name for f in ranking_files],
        },
        "stages": stages_summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(audit, indent=4), encoding="utf-8")
    return audit


def build_zenodo_metadata() -> dict[str, Any]:
    """Gera o manifesto `.zenodo.json` para arquivamento reprodutivel antes da submissao ao SNAPP."""
    return {
        "upload_type": "dataset",
        "title": (
            "GAES4QCO Reproducibility Dataset: Adaptive Multi-Phase Evolutionary Dynamics "
            "and Failure Modes in NISQ Quantum State Preparation"
        ),
        "creators": [
            {
                "name": "França de Lima, Luiz Miguel",
                "affiliation": "Departamento de Computação, Universidade Federal Rural de Pernambuco, Recife, PE, Brazil",
                "orcid": "0009-0008-3585-6534",
            },
            {
                "name": "da Silva Alcântara, Maigan Stefanne",
                "affiliation": "Departamento de Computação, Universidade Federal Rural de Pernambuco, Recife, PE, Brazil",
                "orcid": "0000-0001-8765-3765",
            },
        ],
        "description": (
            "Consolidated benchmark evaluations, seed-matched Qiskit baselines, de-confounded RQ2 ablation "
            "summaries, operator telemetry, winning circuit genomes (best_circuits.tar.gz), and SHA-256 "
            "integrity manifests accompanying the Springer Natural Computing manuscript on GAES4QCO."
        ),
        "access_right": "open",
        "license": "MIT",
        "keywords": [
            "Evolutionary algorithms",
            "Quantum state preparation",
            "NISQ noise",
            "Multi-phase optimization",
            "Evolution strategies",
            "GAES4QCO",
        ],
        "related_identifiers": [
            {
                "identifier": "https://github.com/LuizMFL/GAES4QCO",
                "relation": "isSupplementTo",
                "scheme": "url",
            }
        ],
    }


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _collect_winning_circuit_files(
    suite_dirs: Sequence[Path],
    project_root: Path = PROJECT_ROOT,
) -> list[tuple[str, Path]]:
    collected: dict[str, Path] = {}
    for suite_dir in suite_dirs:
        if not suite_dir.exists():
            continue
        json_files = sorted(suite_dir.rglob("*.json"))
        if not json_files:
            continue
        loader = TestConfigLoader(suite_dir)
        for json_path in json_files:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            exp_cfg = loader._build_experiment(raw)
            config_paths = [Path(p) for p in exp_cfg.config_file_path]
            if not config_paths:
                continue
            last_res_path = Path(str(config_paths[-1]).replace("_config.json", "_results.json"))
            if not last_res_path.exists():
                continue
            res_data = json.loads(last_res_path.read_text(encoding="utf-8"))
            summary = res_data.get("summary", {})
            try:
                best_path = _resolve_best_circuit_path(config_paths[-1], summary)
            except FileNotFoundError:
                continue
            arcname = (
                best_path.relative_to(project_root).as_posix()
                if best_path.is_relative_to(project_root)
                else best_path.name
            )
            collected[arcname] = best_path
    return sorted(collected.items(), key=lambda kv: kv[0])


def package_artifacts(
    output_dir: Path = OUTPUT_DIR,
    suite_dirs: Sequence[Path] = (
        SUITE_TESTS_DIR,
        RQ2_TESTS_DIR,
        PROJECT_ROOT / "tests" / "Etapa7_RQ2_Factorial",
        PROJECT_ROOT / "tests" / "Etapa7_Regime_Sweep",
        PROJECT_ROOT / "tests" / "Etapa7_Operator_Diagnostics",
        P1_MEMETIC_TESTS_DIR,
        P1_HAAR_TESTS_DIR,
    ),
    project_root: Path = PROJECT_ROOT,
    include_raw_runs: bool = False,
    dist_zenodo_dir: Path = DIST_ZENODO_DIR,
) -> dict[str, Any]:
    """Empacota o bundle reprodutivel Tier A (`best_circuits.tar.gz`, `.zenodo.json`, `SHA256SUMS.txt`) e opcionalmente Tier B."""
    output_dir.mkdir(parents=True, exist_ok=True)

    zenodo_path = output_dir / ".zenodo.json"
    zenodo_path.write_text(json.dumps(build_zenodo_metadata(), indent=4, ensure_ascii=False), encoding="utf-8")

    winning_circuits = _collect_winning_circuit_files(suite_dirs=suite_dirs, project_root=project_root)
    tar_gz_path = output_dir / "best_circuits.tar.gz"
    with (
        tar_gz_path.open("wb") as raw_out,
        gzip.GzipFile(filename="best_circuits.tar", mode="wb", fileobj=raw_out, mtime=0) as gz_out,
        tarfile.open(mode="w", fileobj=gz_out, format=tarfile.PAX_FORMAT) as tf,
    ):
        for arcname, src_path in winning_circuits:
            data = src_path.read_bytes()
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(data))

    tracked_suffixes = {".json", ".csv", ".tex"}
    tier_a_files: list[Path] = []
    for entry in sorted(output_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        if entry.name == "SHA256SUMS.txt" or entry.suffix == ".log":
            continue
        if entry.name in {"best_circuits.tar.gz", ".zenodo.json"} or entry.suffix in tracked_suffixes:
            tier_a_files.append(entry)

    checksum_lines: list[str] = []
    for fpath in tier_a_files:
        digest = _sha256_file(fpath)
        rel_str = (
            fpath.relative_to(project_root).as_posix()
            if fpath.is_relative_to(project_root)
            else fpath.name
        )
        checksum_lines.append(f"{digest}  {rel_str}")

    sha256_path = output_dir / "SHA256SUMS.txt"
    sha256_path.write_text("\n".join(checksum_lines) + ("\n" if checksum_lines else ""), encoding="utf-8")

    raw_archive_path: Path | None = None
    runs_dir = output_dir / "runs"
    if include_raw_runs and runs_dir.exists():
        dist_zenodo_dir.mkdir(parents=True, exist_ok=True)
        raw_archive_path = dist_zenodo_dir / "gaes4qco-natcomp-full-runs.tar.zst"
        rel_runs = runs_dir.relative_to(project_root).as_posix() if runs_dir.is_relative_to(project_root) else str(runs_dir)
        try:
            subprocess.run(
                ["tar", "--zstd", "-cf", str(raw_archive_path), "-C", str(project_root), rel_runs],
                check=True,
                capture_output=True,
                text=True,
                timeout=900,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Falha ao empacotar arquivo bruto Tier B ({raw_archive_path}): {exc}") from exc

    return {
        "zenodo_json": str(zenodo_path),
        "best_circuits_tar_gz": str(tar_gz_path),
        "winning_circuits_archived": len(winning_circuits),
        "sha256sums_txt": str(sha256_path),
        "checksum_entries": len(checksum_lines),
        "tier_b_raw_archive": str(raw_archive_path) if raw_archive_path is not None else None,
    }


def run_smoke_test(workers: int) -> None:
    """Executa smoke test completo em diretorio temporario para validar velocidade e orcamento."""
    logging.basicConfig(level=logging.WARNING)
    print("🧪 Executando smoke test multi-escala (4q, 5q, 6q) em diretorio temporario...")

    spec_by_name = {s.name: s for s in TARGET_SPECS}
    smoke_cases: list[tuple[TargetSpec, str, int]] = [
        (spec_by_name["GHZ-4"], "MultiPhase_AdaptiveGA", 100),
        (spec_by_name["Haar-4"], "MultiPhase_StaticGA", 100),
        (spec_by_name["Haar-5"], "MultiPhase_AdaptiveGA", 100),
        (spec_by_name["GHZ-6"], "MultiPhase_AdaptiveGA", 100),
        (spec_by_name["Haar-6"], "SinglePhase_CoupledGA", 100),
        (spec_by_name["Haar-6"], "OnePlusOneES", 100),
        (spec_by_name["Haar-6"], "RandomSearch", 100),
    ]

    with tempfile.TemporaryDirectory(prefix="gaes4qco_smoke_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        smoke_tests_dir = tmp_path / "tests"
        smoke_tests_dir.mkdir(parents=True, exist_ok=True)
        smoke_results_rel = (
            str((tmp_path / "runs").relative_to(PROJECT_ROOT))
            if tmp_path.is_relative_to(PROJECT_ROOT)
            else str(tmp_path / "runs")
        )

        for spec, method, seed in smoke_cases:
            cfg = build_method_config_dict(spec, method, seed, results_subdir=smoke_results_rel)
            (smoke_tests_dir / config_filename(spec, method, seed)).write_text(
                json.dumps(cfg, indent=4), encoding="utf-8"
            )

        loader = TestConfigLoader(smoke_tests_dir)
        configs, filepaths = loader.load_all(update_json=True)
        assert len(configs) == len(smoke_cases)

        t0 = time.perf_counter()
        manager = ParallelExperimentManager(
            configs=configs,
            filepaths=filepaths,
            max_processes=min(workers, len(configs)),
        )
        results = manager.run_all()
        elapsed_opt = time.perf_counter() - t0

        tasks = collect_run_evaluation_tasks(suite_dir=smoke_tests_dir, shots=DEFAULT_SHOTS)
        for task in tasks:
            nq = task["num_qubits"]
            b = {4: 20000, 5: 25000, 6: 30000}[nq]
            total_evals = task["total_evaluations"]
            reason = task["final_stopping_reason"]
            print(
                f"  [SMOKE] {task['target']:10s} | {task['method']:21s} | "
                f"evals={total_evals}/{b} | stop={reason}"
            )
            if reason == "fidelity_threshold_reached":
                raise RuntimeError(f"Parada prematura detectada no smoke test: {task}")
            if not ((b - 100) <= total_evals <= (b + 150)):
                raise RuntimeError(f"Orcamento fora da tolerancia no smoke test: {task}")

        t1 = time.perf_counter()
        noisy_rows = evaluate_stage7_noisy(
            suite_dir=smoke_tests_dir,
            output_path=tmp_path / "smoke_noisy.json",
            workers=min(workers, len(tasks)),
            shots=DEFAULT_SHOTS,
        )
        elapsed_noisy = time.perf_counter() - t1
        assert len(noisy_rows) == 2 * len(smoke_cases)
        for row in noisy_rows:
            assert not math.isnan(row["tvd"])
            assert not math.isnan(row["ideal_fidelity"])
            assert 0.0 <= float(row["noisy_fidelity"]) <= 1.0
            assert 0.0 <= float(row["noisy_fidelity_opt0"]) <= 1.0

        max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        avg_opt_per_run = elapsed_opt / len(smoke_cases)
        projected_opt_s = avg_opt_per_run * 660
        projected_noisy_s = (elapsed_noisy / len(smoke_cases)) * 660
        print(
            f"⏱️ Smoke concluido: opt={elapsed_opt:.2f}s ({len(smoke_cases)} runs), "
            f"noisy={elapsed_noisy:.2f}s ({len(noisy_rows)} evals), max_rss={max_rss_mb:.1f} MB"
        )
        print(
            f"📈 Projecao conservadora lote completo (660 runs + 1320 noisy O0/O3): "
            f"~{(projected_opt_s + projected_noisy_s) / 60.0:.1f} min"
        )
        if not results:
            raise RuntimeError("Nenhum resultado retornado no smoke test.")


def run_rq2_controls(workers: int) -> None:
    log_path = OUTPUT_DIR / "rq2_execution.log"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - [%(processName)s] - %(message)s",
        handlers=[logging.FileHandler(log_path, mode="a", encoding="utf-8")],
    )

    t_start = time.perf_counter()
    print("📦 1/3 Gerando e validando os 1.056 JSONs de controle RQ2 em Etapa7_RQ2_Controls...")
    configs, filepaths = generate_rq2_suite(suite_dir=RQ2_TESTS_DIR, results_subdir=RQ2_RESULTS_SUBDIR)

    print(f"🚀 2/3 Executando os 1.056 controles RQ2 com {workers} workers (resume_from_checkpoint=True)...")
    manager = ParallelExperimentManager(configs=configs, filepaths=filepaths, max_processes=workers)
    manager.run_all()

    print("🔊 3/3 Avaliando controles RQ2 sob ruido NISQ (O0/O3) e consolidando telemetria...")
    rq2_records = evaluate_rq2_noisy(
        suite_dir=RQ2_TESTS_DIR,
        output_path=RQ2_EVAL_JSON,
        workers=workers,
        shots=DEFAULT_SHOTS,
    )
    tel = consolidate_telemetry_summary()
    print(
        f"   ✅ {len(rq2_records)} registros RQ2 salvos em {RQ2_EVAL_JSON} | "
        f"{tel['metadata']['total_phase_records']} fases de telemetria em {TELEMETRY_SUMMARY_JSON}"
    )
    print(f"🏁 Pipeline RQ2 completo em {time.perf_counter() - t_start:.1f}s.")


def run_all(workers: int) -> None:
    log_path = OUTPUT_DIR / "stage7_execution.log"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - [%(processName)s] - %(message)s",
        handlers=[logging.FileHandler(log_path, mode="a", encoding="utf-8")],
    )

    t_start = time.perf_counter()
    print("📦 1/5 Gerando e validando os 660 JSONs da suite Etapa7_QSP_Benchmark...")
    configs, filepaths = generate_stage7_suite(suite_dir=SUITE_TESTS_DIR, results_subdir=RESULTS_SUBDIR)

    print(f"🚀 2/5 Executando as 660 rodadas com {workers} workers (resume_from_checkpoint=True)...")
    manager = ParallelExperimentManager(configs=configs, filepaths=filepaths, max_processes=workers)
    manager.run_all()

    print("🧭 3/5 Executando os 1.056 baselines pareados por seed do Qiskit (O0..O3)...")
    baselines = run_qiskit_deterministic_baselines(
        output_path=BASELINES_JSON,
        shots=DEFAULT_SHOTS,
        workers=workers,
    )
    print(f"   ✅ {len(baselines)} registros salvos em {BASELINES_JSON}")

    print("🔊 4/5 Avaliando os 660 melhores circuitos sob ruido NISQ em O0 e O3 (1.320 registros)...")
    noisy_records = evaluate_stage7_noisy(
        suite_dir=SUITE_TESTS_DIR,
        output_path=NOISY_EVAL_JSON,
        workers=workers,
        shots=DEFAULT_SHOTS,
    )
    print(f"   ✅ {len(noisy_records)} registros salvos em {NOISY_EVAL_JSON}")

    print("📚 5/5 Consolidando auditoria somente-leitura das Etapas 1 a 6 e telemetria...")
    s16 = consolidate_stages_1_to_6(output_path=STAGES_1_TO_6_JSON)
    consolidate_telemetry_summary()
    print(
        f"   ✅ {s16['metadata']['total_configs']} configuracoes das Etapas 1-6 consolidadas em {STAGES_1_TO_6_JSON}"
    )
    print(f"🏁 Pipeline Stage 7 completo em {time.perf_counter() - t_start:.1f}s.")


def evaluate_p1_memetic_noisy(
    suite_dir: Path = P1_MEMETIC_TESTS_DIR,
    output_path: Path = P1_MEMETIC_EVAL_JSON,
    workers: int = 8,
    shots: int = DEFAULT_SHOTS,
    sim_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Avalia os baselines memetico e HEA (P1.1b) sob ruido NISQ em line_n e ring_n (O0 e O3)."""
    return evaluate_stage7_noisy(
        suite_dir=suite_dir,
        output_path=output_path,
        workers=workers,
        shots=shots,
        sim_seed=sim_seed,
    )


def run_p1_memetic_suite(workers: int) -> None:
    log_path = OUTPUT_DIR / "p1_memetic_execution.log"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - [%(processName)s] - %(message)s",
        handlers=[logging.FileHandler(log_path, mode="a", encoding="utf-8")],
    )

    t_start = time.perf_counter()
    print("📦 1/3 Gerando e validando os 264 JSONs P1.1b (OnePlusOneES_COBYLA, HEA_COBYLA)...")
    configs, filepaths = generate_p1_memetic_suite(
        suite_dir=P1_MEMETIC_TESTS_DIR,
        results_subdir=P1_MEMETIC_RESULTS_SUBDIR,
    )

    print(f"🚀 2/3 Executando os 264 runs P1.1b com {workers} workers...")
    manager = ParallelExperimentManager(configs=configs, filepaths=filepaths, max_processes=workers)
    manager.run_all()

    print("🔊 3/3 Avaliando P1.1b sob ruido NISQ (O0/O3)...")
    records = evaluate_p1_memetic_noisy(
        suite_dir=P1_MEMETIC_TESTS_DIR,
        output_path=P1_MEMETIC_EVAL_JSON,
        workers=workers,
        shots=DEFAULT_SHOTS,
    )
    print(f"   ✅ {len(records)} registros P1.1b salvos em {P1_MEMETIC_EVAL_JSON} em {time.perf_counter() - t_start:.1f}s.")


def build_haar_panel_specs(
    targets_dir: Path = DEFAULT_TARGETS_DIR,
    optimizer_seeds: tuple[int, ...] = HAAR_PANEL_OPTIMIZER_SEEDS,
    budgets_by_qubits: dict[int, int] | None = None,
) -> tuple[TargetSpec, ...]:
    """Constroi os 15 TargetSpecs (K=5 sementes Haar x 3 escalas 4/5/6q) para P1.1c."""
    budget_map = budgets_by_qubits if budgets_by_qubits is not None else {4: 20000, 5: 25000, 6: 30000}
    max_cx_map = {4: 14, 5: 35, 6: 75}
    specs: list[TargetSpec] = []
    for nq, state_seeds in sorted(HAAR_PANEL_SEEDS.items()):
        for state_idx, _ in enumerate(state_seeds):
            abs_target = targets_dir / f"target_HAAR_{nq}_s{state_idx}.json"
            rel_target = (
                str(abs_target.relative_to(PROJECT_ROOT))
                if abs_target.is_relative_to(PROJECT_ROOT)
                else str(abs_target)
            )
            specs.append(
                TargetSpec(
                    name=f"Haar-{nq}-s{state_idx}",
                    num_qubits=nq,
                    target_relpath=rel_target,
                    seeds=optimizer_seeds,
                    budget=int(budget_map[nq]),
                    min_depth=nq,
                    target_depth=5 * nq,
                    max_depth=10 * nq,
                    max_allowed_cx=max_cx_map[nq],
                )
            )
    return tuple(specs)


def _haar_state_seed_for_target(target_name: str) -> tuple[int | None, int | None]:
    if not target_name.startswith("Haar-") or "-s" not in target_name:
        return None, None
    try:
        parts = target_name.split("-")
        nq = int(parts[1])
        state_idx = int(parts[2][1:])
        return state_idx, int(HAAR_PANEL_SEEDS[nq][state_idx])
    except (IndexError, ValueError, KeyError):
        return None, None


def generate_haar_panel_suite(
    tier: int = 1,
    suite_dir: Path = P1_HAAR_TESTS_DIR,
    results_subdir: str = P1_HAAR_RESULTS_SUBDIR,
    targets_dir: Path = DEFAULT_TARGETS_DIR,
    optimizer_seeds: tuple[int, ...] = HAAR_PANEL_OPTIMIZER_SEEDS,
    target_specs_override: tuple[TargetSpec, ...] | None = None,
    methods_override: tuple[str, ...] | None = None,
) -> tuple[list[ExperimentConfig], list[str]]:
    """Gera os 15 alvos Haar (se ausentes) e as configuracoes Tier 1 ou Tier 2 em `tests/Etapa7_P1_Haar/`."""
    if tier not in (1, 2):
        raise ValueError(f"Tier Haar invalido: {tier}. Use 1 ou 2.")
    specs = (
        target_specs_override
        if target_specs_override is not None
        else build_haar_panel_specs(targets_dir=targets_dir, optimizer_seeds=optimizer_seeds)
    )
    missing = any(not (PROJECT_ROOT / s.target_relpath).exists() for s in specs)
    if missing:
        generate_haar_panel_targets(out_dir=targets_dir)

    methods = (
        methods_override
        if methods_override is not None
        else (HAAR_PANEL_TIER1_METHODS if tier == 1 else HAAR_PANEL_TIER2_METHODS)
    )
    return _generate_suite_for_methods(
        methods=methods,
        suite_dir=suite_dir,
        results_subdir=results_subdir,
        target_specs=specs,
    )


def evaluate_haar_generalization_panel_noisy(
    tier: int = 1,
    workers: int = 8,
    shots: int = DEFAULT_SHOTS,
    suite_dir: Path = P1_HAAR_TESTS_DIR,
    targets_dir: Path = DEFAULT_TARGETS_DIR,
    output_path: Path = P1_HAAR_PANEL_JSON,
    optimizer_seeds: tuple[int, ...] = HAAR_PANEL_OPTIMIZER_SEEDS,
    target_specs_override: tuple[TargetSpec, ...] | None = None,
    methods_override: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Reavalia apenas os circuitos vencedores arquivados do painel Haar P1.1c + Qiskit opt=3 (sem re-otimizar)."""
    specs = (
        target_specs_override
        if target_specs_override is not None
        else build_haar_panel_specs(targets_dir=targets_dir, optimizer_seeds=optimizer_seeds)
    )
    methods = (
        methods_override
        if methods_override is not None
        else (HAAR_PANEL_TIER1_METHODS if tier == 1 else HAAR_PANEL_TIER2_METHODS)
    )

    with tempfile.TemporaryDirectory(prefix="gaes4qco_haar_tmp_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        ea_records = evaluate_stage7_noisy(
            suite_dir=suite_dir,
            output_path=tmp_path / "ea_haar.json",
            workers=workers,
            shots=shots,
        )
        for rec in ea_records:
            state_idx, state_seed = _haar_state_seed_for_target(str(rec["target"]))
            rec["state_index"] = state_idx
            rec["state_seed"] = state_seed
            rec["optimizer_seed"] = int(rec["seed"])

        target_svs = load_target_statevectors(specs)
        qiskit_records = run_qiskit_deterministic_baselines(
            target_svs=target_svs,
            output_path=tmp_path / "qiskit_haar.json",
            shots=shots,
            target_specs=specs,
            opt_levels=(3,),
            workers=workers,
        )
        for qrec in qiskit_records:
            state_idx, state_seed = _haar_state_seed_for_target(str(qrec["target"]))
            qrec["method"] = "Qiskit_opt3"
            qrec["routed_cx_count"] = int(qrec["cx_count"])
            qrec["state_index"] = state_idx
            qrec["state_seed"] = state_seed
            qrec["optimizer_seed"] = int(qrec["seed"])

    payload = {
        "metadata": {
            "tier": tier,
            "methods": list(methods) + ["Qiskit_opt3"],
            "ea_methods": list(methods),
            "num_haar_states": len(specs),
            "optimizer_seeds": [int(s) for s in optimizer_seeds],
            "haar_panel_seeds": {str(nq): list(seeds) for nq, seeds in sorted(HAAR_PANEL_SEEDS.items())},
            "shots": shots,
            "routing_optimization_levels": list(NOISY_ROUTING_OPT_LEVELS),
            "canonical_optimization_level": CANONICAL_ROUTING_OPT_LEVEL,
            "total_ea_records": len(ea_records),
            "total_qiskit_records": len(qiskit_records),
            "total_records": len(ea_records) + len(qiskit_records),
        },
        "ea_records": ea_records,
        "qiskit_records": qiskit_records,
        "records": ea_records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


def run_haar_generalization_panel(
    tier: int = 1,
    workers: int = 8,
    shots: int = DEFAULT_SHOTS,
    suite_dir: Path = P1_HAAR_TESTS_DIR,
    results_subdir: str = P1_HAAR_RESULTS_SUBDIR,
    targets_dir: Path = DEFAULT_TARGETS_DIR,
    output_path: Path = P1_HAAR_PANEL_JSON,
    optimizer_seeds: tuple[int, ...] = HAAR_PANEL_OPTIMIZER_SEEDS,
    target_specs_override: tuple[TargetSpec, ...] | None = None,
    methods_override: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """
    Executa o painel de generalizacao Haar 5-seed (P1.1c) em modo Tier 1 (6 metodos) ou Tier 2 (4 metodos),
    incluindo Qiskit opt=3 nos mesmos 15 estados e seeds pareadas.
    """
    specs = (
        target_specs_override
        if target_specs_override is not None
        else build_haar_panel_specs(targets_dir=targets_dir, optimizer_seeds=optimizer_seeds)
    )
    methods = (
        methods_override
        if methods_override is not None
        else (HAAR_PANEL_TIER1_METHODS if tier == 1 else HAAR_PANEL_TIER2_METHODS)
    )

    configs, filepaths = generate_haar_panel_suite(
        tier=tier,
        suite_dir=suite_dir,
        results_subdir=results_subdir,
        targets_dir=targets_dir,
        optimizer_seeds=optimizer_seeds,
        target_specs_override=specs,
        methods_override=methods,
    )
    manager = ParallelExperimentManager(
        configs=configs,
        filepaths=filepaths,
        max_processes=min(workers, len(configs)) if configs else 1,
    )
    manager.run_all()

    return evaluate_haar_generalization_panel_noisy(
        tier=tier,
        workers=workers,
        shots=shots,
        suite_dir=suite_dir,
        targets_dir=targets_dir,
        output_path=output_path,
        optimizer_seeds=optimizer_seeds,
        target_specs_override=specs,
        methods_override=methods,
    )


def reevaluate_all_archived_noisy(
    workers: int = 8,
    shots: int = DEFAULT_SHOTS,
    haar_tier: int = 1,
) -> dict[str, int]:
    """
    Reavalia pos-hoc todos os 6 artefatos JSON ruidosos exclusivamente a partir dos circuitos
    vencedores ja arquivados (sem re-executar buscas evolutivas via ParallelExperimentManager).
    """
    t_start = time.perf_counter()
    counts: dict[str, int] = {}

    print("🧭 [1/6] Reavaliando qiskit_deterministic_baselines.json (1.056 registros)...")
    q_recs = run_qiskit_deterministic_baselines(
        output_path=BASELINES_JSON,
        shots=shots,
        workers=workers,
    )
    counts[BASELINES_JSON.name] = len(q_recs)
    print(f"   ✅ {len(q_recs)} registros salvos em {BASELINES_JSON}")

    print("🔊 [2/6] Reavaliando stage7_noisy_evaluation.json (1.320 registros)...")
    s7_recs = evaluate_stage7_noisy(
        suite_dir=SUITE_TESTS_DIR,
        output_path=NOISY_EVAL_JSON,
        workers=workers,
        shots=shots,
    )
    counts[NOISY_EVAL_JSON.name] = len(s7_recs)
    print(f"   ✅ {len(s7_recs)} registros salvos em {NOISY_EVAL_JSON}")

    print("🔊 [3/6] Reavaliando rq2_ablation_evaluation.json (2.112 registros)...")
    rq2_recs = evaluate_rq2_noisy(
        suite_dir=RQ2_TESTS_DIR,
        output_path=RQ2_EVAL_JSON,
        workers=workers,
        shots=shots,
    )
    counts[RQ2_EVAL_JSON.name] = len(rq2_recs)
    print(f"   ✅ {len(rq2_recs)} registros salvos em {RQ2_EVAL_JSON}")

    print("📐 [4/6] Reavaliando analytic_canonical_baselines.json (372 registros)...")
    canon_recs = run_analytic_canonical_baselines(
        output_path=ANALYTIC_CANONICAL_JSON,
        shots=shots,
        workers=workers,
    )
    counts[ANALYTIC_CANONICAL_JSON.name] = len(canon_recs)
    print(f"   ✅ {len(canon_recs)} registros salvos em {ANALYTIC_CANONICAL_JSON}")

    print("🧬 [5/6] Reavaliando p1_memetic_evaluation.json (528 registros)...")
    mem_recs = evaluate_p1_memetic_noisy(
        suite_dir=P1_MEMETIC_TESTS_DIR,
        output_path=P1_MEMETIC_EVAL_JSON,
        workers=workers,
        shots=shots,
    )
    counts[P1_MEMETIC_EVAL_JSON.name] = len(mem_recs)
    print(f"   ✅ {len(mem_recs)} registros salvos em {P1_MEMETIC_EVAL_JSON}")

    print(f"🎲 [6/6] Reavaliando haar_generalization_panel.json (Tier {haar_tier}, 1.050 registros)...")
    haar_payload = evaluate_haar_generalization_panel_noisy(
        tier=haar_tier,
        workers=workers,
        shots=shots,
        suite_dir=P1_HAAR_TESTS_DIR,
        targets_dir=DEFAULT_TARGETS_DIR,
        output_path=P1_HAAR_PANEL_JSON,
    )
    counts[P1_HAAR_PANEL_JSON.name] = int(haar_payload["metadata"]["total_records"])
    print(
        f"   ✅ {haar_payload['metadata']['total_records']} registros "
        f"({haar_payload['metadata']['total_ea_records']} EA + "
        f"{haar_payload['metadata']['total_qiskit_records']} Qiskit) salvos em {P1_HAAR_PANEL_JSON}"
    )
    print(f"🏁 Reavaliacao pos-hoc completa dos 6 datasets em {time.perf_counter() - t_start:.1f}s.")
    return counts


def run_p1_smoke_test(workers: int) -> None:
    """Executa smoke test rapido P1.1a + P1.1b + P1.1c em diretorio temporario."""
    logging.basicConfig(level=logging.WARNING)
    print("🧪 Executando smoke test P1.1 (Analytic Canonical + Memetic/HEA + 5-Seed Haar Panel)...")
    t_start = time.perf_counter()

    spec_by_name = {s.name: s for s in TARGET_SPECS}
    with tempfile.TemporaryDirectory(prefix="gaes4qco_p1_smoke_") as tmp_dir:
        tmp_path = Path(tmp_dir)

        # 1. P1.1a: Canonical analytic circuits across all 7 structured targets + noisy eval on 4q
        canon_specs = [spec_by_name["GHZ-4"], spec_by_name["W-4"], spec_by_name["Dicke-4-2"]]
        canon_rows = run_analytic_canonical_baselines(
            output_path=tmp_path / "analytic_canonical.json",
            shots=1024,
            seeds_override=(100,),
            target_specs=canon_specs,
            workers=1,
        )
        assert len(canon_rows) == 3 * 2 * 2  # 3 targets * 2 topologies * 2 opt_levels
        for row in canon_rows:
            assert row["ideal_fidelity"] >= 1.0 - 1e-12
            assert 0.0 <= row["noisy_fidelity"] <= 1.0
            assert 0.0 <= row["tvd"] <= 1.0
        for tname in ANALYTIC_CANONICAL_TARGETS:
            qc_c = build_analytic_canonical_circuit(tname)
            sv_t, _ = load_target_statevectors([spec_by_name[tname]])[tname]
            fid_c = float(state_fidelity(Statevector.from_instruction(qc_c), sv_t))
            assert fid_c >= 1.0 - 1e-12, f"{tname} ideal_fidelity={fid_c}"
        print(f"  [P1.1a] 7/7 canonical circuits F >= 1-1e-12 | {len(canon_rows)} noisy rows verified.")

        # 2. P1.1b: OnePlusOneES_COBYLA and HEA_COBYLA end-to-end with fast smoke budget
        mem_dir = tmp_path / "p1_memetic_tests"
        mem_runs = str(tmp_path / "runs" / "p1_memetic")
        smoke_4q_budget = 200
        smoke_mem_spec = TargetSpec(
            "Haar-4",
            4,
            spec_by_name["Haar-4"].target_relpath,
            (100,),
            smoke_4q_budget,
            4,
            20,
            40,
            14,
        )
        mem_configs, mem_files = generate_p1_memetic_suite(
            suite_dir=mem_dir,
            results_subdir=mem_runs,
            target_specs=(smoke_mem_spec,),
        )
        ParallelExperimentManager(
            configs=mem_configs,
            filepaths=mem_files,
            max_processes=min(workers, len(mem_configs)),
        ).run_all()
        mem_noisy = evaluate_p1_memetic_noisy(
            suite_dir=mem_dir,
            output_path=tmp_path / "p1_memetic_noisy.json",
            workers=1,
            shots=1024,
        )
        assert len(mem_noisy) == 4  # 2 methods * 2 topologies
        for row in mem_noisy:
            assert row["total_evaluations"] <= smoke_4q_budget
            assert 0.0 <= row["noisy_fidelity"] <= 1.0
        print(f"  [P1.1b] OnePlusOneES_COBYLA & HEA_COBYLA end-to-end verified ({len(mem_noisy)} rows).")

        # 3. P1.1c: Generate 15 Haar targets and execute fast 2-state x 1-seed Tier 2 smoke panel
        targets_dir = tmp_path / "targets"
        haar_paths = generate_haar_panel_targets(out_dir=targets_dir)
        assert len(haar_paths) == 15
        full_haar_specs = build_haar_panel_specs(targets_dir=targets_dir)
        assert len(full_haar_specs) == 15
        smoke_haar_specs = (
            TargetSpec("Haar-4-s0", 4, full_haar_specs[0].target_relpath, (100,), 150, 4, 20, 40, 14),
            TargetSpec("Haar-4-s1", 4, full_haar_specs[1].target_relpath, (100,), 150, 4, 20, 40, 14),
        )
        haar_payload = run_haar_generalization_panel(
            tier=2,
            workers=min(workers, 4),
            shots=1024,
            suite_dir=tmp_path / "p1_haar_tests",
            results_subdir=str(tmp_path / "runs" / "p1_haar"),
            targets_dir=targets_dir,
            output_path=tmp_path / "haar_panel.json",
            optimizer_seeds=(100,),
            target_specs_override=smoke_haar_specs,
            methods_override=("OnePlusOneES_COBYLA", "HEA_COBYLA"),
        )
        assert haar_payload["metadata"]["total_ea_records"] == 8  # 2 states * 2 methods * 2 topos
        assert haar_payload["metadata"]["total_qiskit_records"] == 4  # 2 states * 1 seed * 2 topos
        for rec in haar_payload["ea_records"]:
            assert rec["state_seed"] in (46, 146)
            assert rec["optimizer_seed"] == 100
            assert "noisy_fidelity_opt0" in rec and "noisy_fidelity_opt3" in rec
        print(
            f"  [P1.1c] 15 Haar targets + Tier 2 panel verified "
            f"({haar_payload['metadata']['total_records']} records) in {time.perf_counter() - t_start:.2f}s."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Orquestrador multi-escala (4-6q) da Etapa 7 QSP Benchmark "
            "(660 core runs + 1056 RQ2 controls + 1056 seeded Qiskit baselines + dual O0/O3 noisy)."
        )
    )
    parser.add_argument("--generate-only", action="store_true", help="Gera e valida os 660 JSONs core sem executar.")
    parser.add_argument("--generate-rq2", action="store_true", help="Gera e valida os 1.056 JSONs de controle RQ2.")
    parser.add_argument("--generate-p1-memetic", action="store_true", help="Gera os 264 JSONs P1.1b (OnePlusOneES_COBYLA e HEA_COBYLA).")
    parser.add_argument("--generate-haar-panel", action="store_true", help="Gera os 15 alvos Haar e configs P1.1c.")
    parser.add_argument("--smoke", action="store_true", help="Executa smoke test P0 em diretorio temporario.")
    parser.add_argument("--smoke-p1", action="store_true", help="Executa smoke test rapido P1.1 (P1.1a+P1.1b+P1.1c) em diretorio temporario.")
    parser.add_argument("--run-all", action="store_true", help="Executa lote core completo (660 runs + 1056 Qiskit + ruido O0/O3 + S1-6).")
    parser.add_argument("--run-rq2", action="store_true", help="Executa lote completo dos 1.056 controles RQ2 + ruido + telemetria.")
    parser.add_argument("--run-analytic-canonical", action="store_true", help="Executa P1.1a (circuitos analiticos canonicos GHZ/W/Dicke-4-2).")
    parser.add_argument("--run-p1-memetic", action="store_true", help="Executa P1.1b completo (264 runs OnePlusOneES_COBYLA + HEA_COBYLA + ruido).")
    parser.add_argument("--run-haar-panel", action="store_true", help="Executa P1.1c (painel Haar 5-seed x 3 escalas).")
    parser.add_argument("--haar-tier", type=int, choices=[1, 2], default=1, help="Tier do painel Haar P1.1c (1=6 metodos, 2=4 metodos).")
    parser.add_argument(
        "--evaluate-noisy-only",
        action="store_true",
        help="Executa apenas os 1.056 baselines Qiskit, auditoria ruidosa O0/O3, S1-6 e telemetria.",
    )
    parser.add_argument(
        "--reevaluate-all-archived-noisy",
        action="store_true",
        help=(
            "Reavalia pos-hoc todos os 6 JSONs ruidosos (Qiskit, Stage7, RQ2, Analytic_Canonical, "
            "P1_Memetic e Haar_Panel) a partir dos circuitos vencedores ja arquivados, sem re-otimizar."
        ),
    )
    parser.add_argument("--consolidate-s16", action="store_true", help="Consolida auditoria das Etapas 1 a 6.")
    parser.add_argument("--consolidate-telemetry", action="store_true", help="Consolida telemetria em telemetry_summary.json.")
    parser.add_argument(
        "--package-artifacts",
        action="store_true",
        help="Empacota best_circuits.tar.gz, .zenodo.json e SHA256SUMS.txt em results/paper_natcomp/.",
    )
    parser.add_argument(
        "--include-raw-runs",
        action="store_true",
        help="Em conjunto com --package-artifacts, gera dist_zenodo/gaes4qco-natcomp-full-runs.tar.zst.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(10, cpu_count())),
        help="Numero de processos paralelos (default: min(10, cpu_count)).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    executed = False

    if args.generate_only:
        configs, _ = generate_stage7_suite()
        print(f"✅ {len(configs)} JSONs core gerados e validados com caminhos unicos em {SUITE_TESTS_DIR}")
        executed = True
    if args.generate_rq2:
        rq2_configs, _ = generate_rq2_suite()
        print(f"✅ {len(rq2_configs)} JSONs RQ2 gerados e validados com caminhos unicos em {RQ2_TESTS_DIR}")
        executed = True
    if args.generate_p1_memetic:
        p1_mem_configs, _ = generate_p1_memetic_suite()
        print(f"✅ {len(p1_mem_configs)} JSONs P1.1b gerados e validados em {P1_MEMETIC_TESTS_DIR}")
        executed = True
    if args.generate_haar_panel:
        haar_configs, _ = generate_haar_panel_suite(tier=args.haar_tier)
        print(f"✅ {len(haar_configs)} JSONs P1.1c (Tier {args.haar_tier}) gerados em {P1_HAAR_TESTS_DIR}")
        executed = True
    if args.smoke:
        run_smoke_test(workers=args.workers)
        executed = True
    if args.smoke_p1:
        run_p1_smoke_test(workers=args.workers)
        executed = True
    if args.run_all:
        run_all(workers=args.workers)
        executed = True
    if args.run_rq2:
        run_rq2_controls(workers=args.workers)
        executed = True
    if args.run_analytic_canonical:
        canon = run_analytic_canonical_baselines(
            output_path=ANALYTIC_CANONICAL_JSON,
            shots=DEFAULT_SHOTS,
            workers=args.workers,
        )
        print(f"✅ {len(canon)} registros analiticos canonicos salvos em {ANALYTIC_CANONICAL_JSON}")
        executed = True
    if args.run_p1_memetic:
        run_p1_memetic_suite(workers=args.workers)
        executed = True
    if args.run_haar_panel:
        haar_payload = run_haar_generalization_panel(
            tier=args.haar_tier,
            workers=args.workers,
            shots=DEFAULT_SHOTS,
        )
        print(
            f"✅ Painel Haar Tier {args.haar_tier} salvo em {P1_HAAR_PANEL_JSON} "
            f"({haar_payload['metadata']['total_records']} registros)"
        )
        executed = True
    if args.reevaluate_all_archived_noisy:
        reevaluate_all_archived_noisy(
            workers=args.workers,
            shots=DEFAULT_SHOTS,
            haar_tier=args.haar_tier,
        )
        executed = True
    if args.evaluate_noisy_only:
        baselines = run_qiskit_deterministic_baselines(
            output_path=BASELINES_JSON,
            shots=DEFAULT_SHOTS,
            workers=args.workers,
        )
        print(f"✅ {len(baselines)} baselines Qiskit salvos em {BASELINES_JSON}")
        noisy = evaluate_stage7_noisy(
            suite_dir=SUITE_TESTS_DIR,
            output_path=NOISY_EVAL_JSON,
            workers=args.workers,
            shots=DEFAULT_SHOTS,
        )
        print(f"✅ {len(noisy)} registros ruidosos Stage 7 salvos em {NOISY_EVAL_JSON}")
        if RQ2_TESTS_DIR.exists() and any(RQ2_TESTS_DIR.glob("*.json")):
            try:
                rq2_noisy = evaluate_rq2_noisy(
                    suite_dir=RQ2_TESTS_DIR,
                    output_path=RQ2_EVAL_JSON,
                    workers=args.workers,
                    shots=args.shots if hasattr(args, "shots") else DEFAULT_SHOTS,
                )
                print(f"✅ {len(rq2_noisy)} registros ruidosos RQ2 salvos em {RQ2_EVAL_JSON}")
            except FileNotFoundError:
                LOGGER.warning("Suite RQ2 presente mas ainda incompleta; pulando rq2_ablation_evaluation.json.")
        consolidate_stages_1_to_6(output_path=STAGES_1_TO_6_JSON)
        consolidate_telemetry_summary()
        executed = True
    if args.consolidate_s16:
        s16 = consolidate_stages_1_to_6(output_path=STAGES_1_TO_6_JSON)
        print(f"✅ {s16['metadata']['total_configs']} configuracoes S1-6 salvas em {STAGES_1_TO_6_JSON}")
        executed = True
    if args.consolidate_telemetry:
        tel = consolidate_telemetry_summary()
        print(f"✅ {tel['metadata']['total_phase_records']} fases de telemetria salvas em {TELEMETRY_SUMMARY_JSON}")
        executed = True
    if args.package_artifacts:
        manifest = package_artifacts(include_raw_runs=args.include_raw_runs)
        print(
            f"✅ Bundle empacotado: {manifest['winning_circuits_archived']} circuitos em "
            f"{manifest['best_circuits_tar_gz']} | {manifest['checksum_entries']} hashes em {manifest['sha256sums_txt']}"
        )
        executed = True

    if not executed:
        raise SystemExit(
            "Especifique ao menos uma acao (--generate-only, --generate-rq2, --generate-p1-memetic, "
            "--generate-haar-panel, --smoke, --smoke-p1, --run-all, --run-rq2, "
            "--run-analytic-canonical, --run-p1-memetic, --run-haar-panel, "
            "--reevaluate-all-archived-noisy, --evaluate-noisy-only, --consolidate-s16, "
            "--consolidate-telemetry ou --package-artifacts)."
        )


if __name__ == "__main__":
    main()
