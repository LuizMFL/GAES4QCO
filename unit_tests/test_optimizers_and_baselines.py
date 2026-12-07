from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from containers import AppContainer
from evolutionary_algorithm.mutation import (
    GateParameterMutation,
    RandomMutationSelector,
    SwapControlTargetMutation,
)
from evolutionary_algorithm.population import Population
from evolutionary_algorithm.selection import SelectionType
from experiment.runner import ExperimentRunner
from optimization.baselines import OnePlusOneESOptimizer, RandomSearchOptimizer
from optimization.fitness import CountingFitnessEvaluator, FidelityFitnessEvaluator
from optimization.interfaces import IOptimizer
from optimization.observer import JsonProgressObserver
from optimization.optimizer import Optimizer
from qiskit.circuit.library import CPhaseGate, CUGate, CXGate, HGate
from qiskit.quantum_info import Statevector
from quantum_circuit.circuit import Circuit
from quantum_circuit.circuit_factory import CircuitFactory
from quantum_circuit.column import Column
from quantum_circuit.gate import Gate
from quantum_circuit.gate_factory import GateFactory
from quantum_circuit.qiskit_adapter import QiskitAdapter
from shared.value_objects import CrossoverType


def _bell_target_sv() -> Statevector:
    adapter = QiskitAdapter()
    bell = Circuit(
        count_qubits=2,
        columns=[Column([Gate(HGate, [0], [])]), Column([Gate(CXGate, [0, 1], [])])],
    )
    return Statevector.from_instruction(adapter.from_domain(bell))


def _make_base_app_container(
    tmp_path: Path,
    optimizer_type: str = "ga",
    max_evaluations: int | None = None,
    stepsize: bool = True,
) -> AppContainer:
    container = AppContainer()
    container.config.from_dict({
        "quantum": {
            "target_statevector_data": list(_bell_target_sv().data),
            "num_qubits": 2,
            "target_depth": 4,
            "allowed_gates": ["IGate", "HGate", "RXGate", "RYGate", "RZGate", "CXGate"],
            "backend_seed": 42,
            "coupling_map_type": None,
        },
        "selection_strategy": {
            "optimizer": optimizer_type,
            "fitness": "default",
            "fitness_shaper": "default",
            "rate_adapter": "default",
            "mutation": "default",
            "parent_selection": "roulette",
            "survivor_selection": "nsga2",
            "crossover": "blockwise",
        },
        "evolution": {
            "population_size": 6,
            "elitism_size": 2,
            "tournament_size": 2,
            "crossover_rate": 0.8,
            "mutation_rate": 0.5,
            "max_depth": 4,
            "min_depth": 2,
            "stepsize": stepsize,
            "c_factor": 0.85,
            "max_evaluations": max_evaluations,
        },
        "adaptive_rates": {
            "min_mutation_rate": 0.1,
            "max_mutation_rate": 0.9,
            "min_crossover_rate": 0.1,
            "max_crossover_rate": 0.9,
        },
        "niching": {
            "sharing_radius": 0.1,
            "alpha": 1.0,
        },
        "observer": {
            "filename": str(tmp_path / "obs.json"),
            "test_filename": "unit_test.json",
        },
    })
    return container


def test_optimizer_implements_ioptimizer_and_supports_zero_generations(tmp_path: Path) -> None:
    random.seed(10)
    np.random.seed(10)
    container = _make_base_app_container(tmp_path, optimizer_type="ga", max_evaluations=None)
    pop = container.population_fac().create(4, 2, 4, 2, False)
    opt = container.optimizer()
    assert isinstance(opt, Optimizer)
    assert isinstance(opt, IOptimizer)

    final_pop = opt.run(pop, max_generations=0, fidelity_threshold=None)
    assert len(final_pop) == 4
    saved = json.loads((tmp_path / "obs.json").read_text(encoding="utf-8"))
    assert saved["summary"]["total_generations_executed"] == 0
    assert saved["summary"]["total_fitness_evaluations"] == 4


def test_optimizer_respects_max_evaluations_budget(tmp_path: Path) -> None:
    random.seed(11)
    np.random.seed(11)
    container = _make_base_app_container(tmp_path, optimizer_type="ga", max_evaluations=10, stepsize=False)
    pop = container.population_fac().create(6, 2, 4, 2, False)
    evaluator = container.optimization.evaluator()
    assert isinstance(evaluator, CountingFitnessEvaluator)

    opt = container.optimizer()
    opt.run(pop, max_generations=20, fidelity_threshold=None)
    assert evaluator.call_count <= 10
    saved = json.loads((tmp_path / "obs.json").read_text(encoding="utf-8"))
    assert saved["summary"]["stopping_reason"] == "max_evaluations_reached"
    assert saved["summary"]["total_fitness_evaluations"] == evaluator.call_count
    assert "total_evaluations" in saved["generations"][-1]


def test_counting_fitness_evaluator_shared_with_gate_parameter_mutation(tmp_path: Path) -> None:
    random.seed(12)
    np.random.seed(12)
    container = _make_base_app_container(tmp_path, optimizer_type="one_plus_one_es", max_evaluations=15)
    evaluator = container.optimization.evaluator()
    opt = container.optimizer()
    assert isinstance(opt, OnePlusOneESOptimizer)
    assert isinstance(opt, IOptimizer)

    # Confirm the exact same CountingFitnessEvaluator instance is shared with GateParameterMutation
    gate_param_mut = next(
        s for s in opt._mutation._strategies if isinstance(s, GateParameterMutation)
    )
    assert gate_param_mut._fitness_evaluator is evaluator

    pop = container.population_fac().create(4, 2, 4, 2, True)
    opt.run(pop, max_generations=50, fidelity_threshold=None)
    assert evaluator.call_count >= 4
    # StepSize mutation can trigger internal evaluations within the shared counter; total is strictly bounded
    assert evaluator.call_count <= 17
    saved = json.loads((tmp_path / "obs.json").read_text(encoding="utf-8"))
    assert saved["summary"]["total_fitness_evaluations"] == evaluator.call_count


def test_random_search_optimizer_respects_max_evaluations_and_logs_interval(tmp_path: Path) -> None:
    random.seed(13)
    np.random.seed(13)
    adapter = QiskitAdapter()
    base_eval = FidelityFitnessEvaluator(_bell_target_sv(), adapter)
    counting_eval = CountingFitnessEvaluator(base_eval)
    gate_fac = GateFactory(["HGate", "RXGate", "RYGate", "RZGate", "CXGate"])
    circ_fac = CircuitFactory(gate_fac)
    obs = JsonProgressObserver(str(tmp_path / "rs.json"), "rs_test")

    rs = RandomSearchOptimizer(
        fitness_evaluator=counting_eval,
        circuit_factory=circ_fac,
        observer=obs,
        min_depth=2,
        max_depth=4,
        num_qubits=2,
        use_stepsize=False,
        max_evaluations=12,
        eval_log_interval=4,
    )
    assert isinstance(rs, IOptimizer)

    initial_pop = Population([circ_fac.create_random_circuit(2, 4, 2, False) for _ in range(3)])
    best_pop = rs.run(initial_pop, max_generations=100, fidelity_threshold=None)
    assert len(best_pop) == 1
    assert counting_eval.call_count == 12
    saved = json.loads((tmp_path / "rs.json").read_text(encoding="utf-8"))
    assert saved["summary"]["total_fitness_evaluations"] == 12
    assert len(saved["generations"]) >= 3
    assert saved["generations"][-1]["total_evaluations"] == 12


def test_one_plus_one_es_truncates_initial_population_if_larger_than_budget(tmp_path: Path) -> None:
    random.seed(14)
    np.random.seed(14)
    adapter = QiskitAdapter()
    counting_eval = CountingFitnessEvaluator(FidelityFitnessEvaluator(_bell_target_sv(), adapter))
    gate_fac = GateFactory(["HGate", "RXGate", "CXGate"])
    circ_fac = CircuitFactory(gate_fac)
    mut = RandomMutationSelector(
        mutation_strategies=[GateParameterMutation(counting_eval, c_factor=0.85, use_evolutionary_strategy=False)],
        mutation_rate=1.0,
    )
    obs = JsonProgressObserver(str(tmp_path / "es.json"), "es_test")
    es = OnePlusOneESOptimizer(
        fitness_evaluator=counting_eval,
        mutation=mut,
        observer=obs,
        max_evaluations=5,
        eval_log_interval=2,
    )
    initial_pop = Population([circ_fac.create_random_circuit(2, 3, 2, False) for _ in range(20)])
    es.run(initial_pop, max_generations=50, fidelity_threshold=None)
    assert counting_eval.call_count == 5


def test_experiment_runner_cumulative_budget_across_multiple_phases(tmp_path: Path) -> None:
    subdir = str(tmp_path / "runs")
    cfg = {
        "seed": 100,
        "target_statevector_data": list(_bell_target_sv().data),
        "filename_target_circuit": "results/target_circuits/target_GHZ.json",
        "resume_from_checkpoint": False,
        "num_qubits": 2,
        "min_depth": 2,
        "max_depth": 4,
        "target_depth": 4,
        "population_size": 4,
        "elitism_size": 1,
        "c_factor": 0.85,
        "optimizer_type": "ga",
        "max_evaluations": 16,
        "results_subdir": subdir,
        "allowed_gates": ["IGate", "HGate", "RXGate", "RYGate", "RZGate", "CXGate"],
        "phases": [
            {
                "use_stepsize": False,
                "fitness_evaluator": "default",
                "use_adaptive_rates": False,
                "use_bandit_mutation": False,
                "parent_selection": SelectionType.ROULETTE,
                "survivor_selection": SelectionType.NSGA2,
                "use_fitness_sharing": False,
                "crossover_strategy": CrossoverType.BLOCKWISE,
                "generations": 10,
                "fidelity_threshold_stop": None,
                "crossover_rate": 0.8,
                "mutation_rate": 0.5,
                "max_evaluations": 10,
            },
            {
                "use_stepsize": True,
                "fitness_evaluator": "cnot_penalty",
                "use_adaptive_rates": False,
                "use_bandit_mutation": False,
                "parent_selection": SelectionType.ROULETTE,
                "survivor_selection": SelectionType.NSGA2,
                "use_fitness_sharing": False,
                "crossover_strategy": CrossoverType.BLOCKWISE,
                "generations": 10,
                "fidelity_threshold_stop": None,
                "crossover_rate": 0.8,
                "mutation_rate": 0.5,
            },
        ],
    }
    runner = ExperimentRunner(cfg, "multiphase_budget.json", AppContainer)
    runner.run(position_id=0)

    result_files = sorted(Path(subdir).rglob("*_results.json"))
    assert len(result_files) == 2
    total_used = sum(
        json.loads(p.read_text(encoding="utf-8"))["summary"]["total_fitness_evaluations"]
        for p in result_files
    )
    assert total_used <= 16


def test_swap_control_target_mutation_supports_cphase_and_cu_gates() -> None:
    mut = SwapControlTargetMutation()
    circ = Circuit(
        count_qubits=2,
        columns=[
            Column([Gate(CPhaseGate, [0, 1], [0.5])]),
            Column([Gate(CUGate, [1, 0], [0.1, 0.2, 0.3, 0.0])]),
        ],
    )
    assert mut.can_apply(circ) is True
    random.seed(123)
    mutated = mut.mutate_individual(circ.copy())
    swapped = [
        col.gates[0].qubits
        for col in mutated.columns
    ]
    assert swapped != [[0, 1], [1, 0]]


def test_counting_evaluator_deduplication_with_bandit_and_gate_parameter_mutation() -> None:
    from evolutionary_algorithm.mutation import BanditMutationSelector, SwapColumnsMutation
    from qiskit.circuit.library import RXGate
    from shared.value_objects import StepSize

    adapter = QiskitAdapter()
    target_sv = _bell_target_sv()
    counting_eval = CountingFitnessEvaluator(FidelityFitnessEvaluator(target_sv, adapter))

    def _make_evaluated_circ() -> Circuit:
        c = Circuit(
            count_qubits=2,
            columns=[
                Column([Gate(HGate, [0], [])]),
                Column([Gate(RXGate, [1], [0.5], steps_sizes=[StepSize(sigma=0.3, history_len=5, history=[])])]),
                Column([Gate(CXGate, [0, 1], [])]),
            ],
        )
        c.fitness, c.fidelity = counting_eval.evaluate(c)
        c.base_fitness = c.fitness
        return c

    # 1. Calling CountingFitnessEvaluator on an already-evaluated circuit must NOT increment call_count
    evaluated = _make_evaluated_circ()
    assert counting_eval.call_count == 1
    counting_eval.evaluate(evaluated)
    assert counting_eval.call_count == 1

    # 2. RandomMutationSelector + GateParameterMutation(stepsize=True) on evaluated circuit:
    #    must perform only 1 simulation (post-mutation) and preserve evaluation flags!
    counting_eval.reset_counts()
    gate_mut = GateParameterMutation(counting_eval, c_factor=0.85, use_evolutionary_strategy=True)
    rand_sel = RandomMutationSelector(mutation_strategies=[gate_mut], mutation_rate=1.0)
    random.seed(7)
    out_pop = rand_sel.mutate(Population([_make_evaluated_circ()]))
    # 1 from _make_evaluated_circ() + 1 from post-mutation inside GateParameterMutation
    assert counting_eval.call_count == 2
    mutated = out_pop.get_individuals()[0]
    assert mutated.fitness is not None
    assert mutated.fidelity is not None
    assert mutated.base_fitness is not None

    # 3. BanditMutationSelector with GateParameterMutation(stepsize=True) on already-evaluated circuit:
    #    must skip pre-eval and skip post-eval -> total 1 new simulation!
    counting_eval.reset_counts()
    bandit_gate_only = BanditMutationSelector(
        mutation_strategies=[GateParameterMutation(counting_eval, c_factor=0.85, use_evolutionary_strategy=True)],
        mutation_rate=1.0,
        fitness_evaluator=counting_eval,
    )
    random.seed(8)
    bandit_gate_only.mutate(Population([_make_evaluated_circ()]))
    # 1 from _make_evaluated_circ() + 1 from GateParameterMutation post-mutation
    assert counting_eval.call_count == 2

    # 4. BanditMutationSelector on unevaluated circuit (e.g., crossover offspring) with structural mutation:
    #    must evaluate once pre-mutation and once post-mutation (2 evals total).
    counting_eval.reset_counts()
    uneval_circ = Circuit(
        count_qubits=2,
        columns=[
            Column([Gate(HGate, [0], [])]),
            Column([Gate(CXGate, [0, 1], [])]),
        ],
    )
    bandit_struct = BanditMutationSelector(
        mutation_strategies=[SwapColumnsMutation()],
        mutation_rate=1.0,
        fitness_evaluator=counting_eval,
    )
    random.seed(9)
    bandit_out = bandit_struct.mutate(Population([uneval_circ]))
    assert counting_eval.call_count == 2
    assert bandit_out.get_individuals()[0].fitness is not None

    # 5. SwapControlTargetMutation early return must NOT reset flags when no control gate exists
    no_ctrl = Circuit(count_qubits=2, columns=[Column([Gate(HGate, [0], [])])])
    no_ctrl.fitness, no_ctrl.base_fitness, no_ctrl.fidelity = 0.5, 0.5, 0.5
    SwapControlTargetMutation().mutate_individual(no_ctrl)
    assert no_ctrl.fitness == 0.5 and no_ctrl.fidelity == 0.5


def test_fixed_angle_sigma_wiring_validation_and_legacy_hash_invariance(tmp_path: Path) -> None:
    import math
    import pytest
    from experiment.config import ExperimentConfig, FitnessEvaluatorType, PhaseConfig
    from experiment.test_loader import TestConfigLoader
    from qiskit.circuit.library import RXGate
    from shared.exceptions import InvalidConfigurationError

    phase = PhaseConfig(
        use_stepsize=False,
        fitness_evaluator=FitnessEvaluatorType.DEFAULT,
        use_adaptive_rates=False,
        use_bandit_mutation=False,
        parent_selection=SelectionType.TOURNAMENT,
        survivor_selection=SelectionType.TOURNAMENT,
        use_fitness_sharing=False,
        crossover_strategy=CrossoverType.BLOCKWISE,
        generations=5,
        fidelity_threshold_stop=None,
        crossover_rate=0.7,
        mutation_rate=0.35,
    )
    sv_data = list(_bell_target_sv().data)
    cfg_omitted = ExperimentConfig(
        seed=100,
        target_statevector_data=sv_data,
        filename_target_circuit="results/target_circuits/target_GHZ.json",
        phases=[phase],
        resume_from_checkpoint=False,
        tournament_size=3,
    )
    cfg_none = ExperimentConfig(
        seed=100,
        target_statevector_data=sv_data,
        filename_target_circuit="results/target_circuits/target_GHZ.json",
        phases=[phase],
        resume_from_checkpoint=False,
        tournament_size=3,
        fixed_angle_sigma=None,
    )
    cfg_sigma = ExperimentConfig(
        seed=100,
        target_statevector_data=sv_data,
        filename_target_circuit="results/target_circuits/target_GHZ.json",
        phases=[phase],
        resume_from_checkpoint=False,
        tournament_size=3,
        fixed_angle_sigma=0.5,
    )
    assert list(cfg_omitted.get_config_hash()) == list(cfg_none.get_config_hash())
    assert list(cfg_sigma.get_config_hash()) != list(cfg_none.get_config_hash())
    assert "fixed_angle_sigma" not in cfg_none.to_dict()
    assert cfg_sigma.to_dict()["fixed_angle_sigma"] == pytest.approx(0.5)

    for invalid_sigma in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(InvalidConfigurationError):
            ExperimentConfig(
                seed=100,
                target_statevector_data=sv_data,
                filename_target_circuit="results/target_circuits/target_GHZ.json",
                phases=[phase],
                resume_from_checkpoint=False,
                tournament_size=3,
                fixed_angle_sigma=invalid_sigma,
            )

    loader = TestConfigLoader(tmp_path)
    built = loader._build_experiment(
        {
            "seed": 100,
            "max_depth": 10,
            "min_depth": 2,
            "filename_target_circuit": "results/target_circuits/target_GHZ.json",
            "resume_from_checkpoint": False,
            "tournament_size": 3,
            "fixed_angle_sigma": 0.5,
            "phases": [
                {
                    "use_stepsize": False,
                    "fitness_evaluator": "default",
                    "use_adaptive_rates": False,
                    "use_bandit_mutation": False,
                    "parent_selection": "tournament",
                    "survivor_selection": "tournament",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "blockwise",
                    "generations": 2,
                    "fidelity_threshold_stop": None,
                    "crossover_rate": 0.7,
                    "mutation_rate": 0.35,
                }
            ],
        }
    )
    assert built.fixed_angle_sigma == pytest.approx(0.5)

    runner = ExperimentRunner(
        {
            "seed": 100,
            "target_statevector_data": sv_data,
            "filename_target_circuit": "results/target_circuits/target_GHZ.json",
            "resume_from_checkpoint": False,
            "tournament_size": 3,
            "fixed_angle_sigma": 0.5,
            "phases": [
                {
                    "use_stepsize": False,
                    "fitness_evaluator": FitnessEvaluatorType.DEFAULT,
                    "use_adaptive_rates": False,
                    "use_bandit_mutation": False,
                    "parent_selection": SelectionType.TOURNAMENT,
                    "survivor_selection": SelectionType.TOURNAMENT,
                    "use_fitness_sharing": False,
                    "crossover_strategy": CrossoverType.BLOCKWISE,
                    "generations": 2,
                    "fidelity_threshold_stop": None,
                    "crossover_rate": 0.7,
                    "mutation_rate": 0.35,
                }
            ],
        },
        "sigma_test.json",
        AppContainer,
    )
    runner._configure_container_for_phase(runner.config.phases[0], str(tmp_path / "obs.json"))
    opt = runner.container.optimizer()
    gate_mut = next(s for s in opt._mutation._strategies if isinstance(s, GateParameterMutation))
    assert gate_mut._fixed_angle_sigma == pytest.approx(0.5)

    # Confirm exact perturbation std dev: 0.5 vs legacy pi/4 when None
    adapter = QiskitAdapter()
    counting_eval = CountingFitnessEvaluator(FidelityFitnessEvaluator(_bell_target_sv(), adapter))
    base_circ = Circuit(count_qubits=2, columns=[Column([Gate(RXGate, [0], [1.0])])])

    random.seed(1234)
    random.choice([(0, 0, 0)])
    expected_delta_05 = random.gauss(0, 0.5)
    random.seed(1234)
    mut_05 = GateParameterMutation(counting_eval, c_factor=None, use_evolutionary_strategy=False, fixed_angle_sigma=0.5)
    c_05 = mut_05.mutate_individual(base_circ.copy())
    assert c_05.columns[0].gates[0].parameters[0] == pytest.approx((1.0 + expected_delta_05) % (2 * math.pi))

    random.seed(1234)
    random.choice([(0, 0, 0)])
    expected_delta_pi4 = random.gauss(0, math.pi / 4)
    random.seed(1234)
    mut_default = GateParameterMutation(counting_eval, c_factor=None, use_evolutionary_strategy=False)
    c_def = mut_default.mutate_individual(base_circ.copy())
    assert c_def.columns[0].gates[0].parameters[0] == pytest.approx((1.0 + expected_delta_pi4) % (2 * math.pi))


def test_observer_diversity_none_safety_and_levenshtein_deduplication(tmp_path: Path, caplog) -> None:
    import logging
    from analysis.distance_metrics import LevenshteinCircuitDistance
    from analysis.wrappers import DistanceMetricProfilerWrapper

    wrapper = DistanceMetricProfilerWrapper(LevenshteinCircuitDistance())
    c1 = Circuit(count_qubits=2, columns=[Column([Gate(HGate, [0], [])])])
    c2 = Circuit(count_qubits=2, columns=[Column([Gate(CXGate, [0, 1], [])])])
    c1.fitness = c1.base_fitness = c1.fidelity = 0.7
    c2.fitness = c2.base_fitness = c2.fidelity = 0.5
    pop = Population([c1, c2], distance_metric=wrapper)

    div_calls = {"count": 0}
    orig_calc = pop.calculate_structural_diversity

    def _counting_div(*args, **kwargs):
        div_calls["count"] += 1
        return orig_calc(*args, **kwargs)

    pop.calculate_structural_diversity = _counting_div  # type: ignore[method-assign]

    obs = JsonProgressObserver(str(tmp_path / "div_safe.json"), "div_safe")
    # Non-logging generation with structural_diversity=None must NOT compute Levenshtein diversity
    obs.update(1, pop, 0.3, 0.7, total_evaluations=2, structural_diversity=None)
    assert div_calls["count"] == 0
    assert obs._generations_data[-1]["structural_diversity"] is None

    # Logging generation where diversity resolves to None must NOT raise TypeError at L69
    pop.calculate_structural_diversity = lambda *a, **kw: None  # type: ignore[method-assign,assignment]
    with caplog.at_level(logging.INFO):
        obs.update(25, pop, 0.3, 0.7, total_evaluations=4, structural_diversity=None)
    assert "Div: N/A" in caplog.text

    # Verify Optimizer deduplicates Levenshtein diversity calls (1 per required gen, 0 on intermediate FixedRate gens)
    for rate_mode, expected_calls in (("default", 2), ("adaptive", 5)):
        call_counter = {"n": 0}
        orig_pop_div = Population.calculate_structural_diversity

        def _wrapped_pop_div(self, *args, **kwargs):
            call_counter["n"] += 1
            return orig_pop_div(self, *args, **kwargs)

        container = _make_base_app_container(tmp_path / rate_mode, optimizer_type="ga", max_evaluations=None, stepsize=False)
        (tmp_path / rate_mode).mkdir(parents=True, exist_ok=True)
        container.config.from_dict({"selection_strategy": {"rate_adapter": rate_mode}})
        init_pop = container.population_fac().create(4, 2, 4, 2, False)
        opt = container.optimizer()
        Population.calculate_structural_diversity = _wrapped_pop_div  # type: ignore[method-assign]
        try:
            opt.run(init_pop, max_generations=4, fidelity_threshold=None)
        finally:
            Population.calculate_structural_diversity = orig_pop_div  # type: ignore[method-assign]
        # FixedRateAdapter: gen 0 + final_gen = 2 calls; DiversityAdaptiveRateAdapter: gens 0..3 + final_gen = 5 calls
        assert call_counter["n"] == expected_calls


def test_pc_zero_mu_plus_mu_behavior_and_p10_budget_parity(tmp_path: Path) -> None:
    random.seed(21)
    np.random.seed(21)
    container = _make_base_app_container(tmp_path, optimizer_type="ga", max_evaluations=50, stepsize=False)
    container.config.from_dict({
        "evolution": {
            "population_size": 10,
            "elitism_size": 2,
            "tournament_size": 3,
            "crossover_rate": 0.0,
            "mutation_rate": 1.0,
            "max_depth": 4,
            "min_depth": 2,
            "stepsize": False,
            "c_factor": 0.85,
            "max_evaluations": 50,
        },
    })
    pop = container.population_fac().create(10, 2, 4, 2, False)
    evaluator = container.optimization.evaluator()
    opt = container.optimizer()
    final_pop = opt.run(pop, max_generations=20, fidelity_threshold=None)

    assert len(final_pop) == 10
    assert evaluator.call_count == 50
    saved = json.loads((tmp_path / "obs.json").read_text(encoding="utf-8"))
    assert saved["summary"]["total_fitness_evaluations"] == 50
    assert saved["summary"]["stopping_reason"] == "max_evaluations_reached"
    # With p_c = 0.0, all offspring come from forced 100% mutation of uncrossed parents (0 crossover offspring)
    xover_stats = saved["summary"]["telemetry"]["crossover_stats"]
    assert xover_stats["crossover_offspring_count"] == 0
    assert xover_stats["mutation_only_offspring_count"] >= 40
    # After 1 full (10+10) generation, unique evaluations are bounded by 10 initial + 10 offspring <= 20
    assert 10 < saved["generations"][1]["total_evaluations"] <= 20


def test_skeleton_diversity_and_operator_sharing_telemetry(tmp_path: Path) -> None:
    import pytest
    from analysis.distance_metrics import LevenshteinCircuitDistance
    from analysis.wrappers import DistanceMetricProfilerWrapper
    from evolutionary_algorithm.mutation import BanditMutationSelector, ChangeDepthMutation
    from optimization.fitness_shaper import FitnessSharingShaper
    from qiskit.circuit.library import RXGate
    from shared.value_objects import StepSize

    wrapper = DistanceMetricProfilerWrapper(LevenshteinCircuitDistance())
    c_a = Circuit(count_qubits=2, columns=[Column([Gate(HGate, [0], [])]), Column([Gate(RXGate, [0], [0.1])])])
    c_b = Circuit(count_qubits=2, columns=[Column([Gate(HGate, [0], [])]), Column([Gate(RXGate, [0], [2.4])])])
    pop = Population([c_a, c_b], distance_metric=wrapper)
    assert pop.calculate_structural_diversity() > 0.0
    assert pop.calculate_skeleton_diversity() == pytest.approx(0.0)
    assert LevenshteinCircuitDistance.get_skeleton_key(c_a) == LevenshteinCircuitDistance.get_skeleton_key(c_b)

    # RandomMutationSelector and BanditMutationSelector telemetry
    adapter = QiskitAdapter()
    counting_eval = CountingFitnessEvaluator(FidelityFitnessEvaluator(_bell_target_sv(), adapter))
    gate_fac = GateFactory(["HGate", "RXGate", "CXGate"])
    depth_mut = ChangeDepthMutation(min_depth=1, max_depth=6, gate_factory=gate_fac, use_evolutionary_strategy=False)

    random.seed(31)
    rand_sel = RandomMutationSelector(mutation_strategies=[depth_mut], mutation_rate=1.0)
    rand_sel.mutate(Population([c_a.copy(), c_b.copy()]))
    rand_tel = rand_sel.get_telemetry()
    assert rand_tel["total_applications"] == 2
    assert set(rand_tel.keys()) >= {"arm_counts", "arm_shares", "arm_mean_rewards", "arm_cx_deltas", "total_applications"}
    assert rand_tel["arm_counts"]["ChangeDepthMutation"] == 2
    assert rand_tel["arm_shares"]["ChangeDepthMutation"] == pytest.approx(1.0)

    random.seed(32)
    bandit_sel = BanditMutationSelector(
        mutation_strategies=[depth_mut, SwapControlTargetMutation()],
        mutation_rate=1.0,
        fitness_evaluator=counting_eval,
    )
    bandit_sel.mutate(Population([c_a.copy(), c_b.copy()]))
    bandit_tel = bandit_sel.get_telemetry()
    assert bandit_tel["total_applications"] == 2
    assert set(bandit_tel.keys()) >= {"arm_counts", "arm_shares", "arm_mean_rewards", "arm_cx_deltas", "total_applications"}
    assert sum(bandit_tel["arm_counts"].values()) == 2

    # FitnessSharingShaper niche telemetry (m_i > 1 on identical circuits)
    dup1 = c_a.copy()
    dup2 = c_a.copy()
    dup1.fitness = dup1.base_fitness = 0.8
    dup2.fitness = dup2.base_fitness = 0.8
    shaper = FitnessSharingShaper(sharing_radius=0.35, alpha=1.0, distance_metric=wrapper, sample_size=10)
    shaper.shape(Population([dup1, dup2]))
    shaper_tel = shaper.get_telemetry()
    assert shaper_tel["mean_niche_count"] >= 1.0
    assert shaper_tel["max_niche_count"] >= 1.0
    assert shaper_tel["fraction_shared"] == pytest.approx(1.0)

    # Full Optimizer telemetry integration into observer JSON
    random.seed(33)
    np.random.seed(33)
    container = _make_base_app_container(tmp_path, optimizer_type="ga", max_evaluations=None, stepsize=True)
    container.config.from_dict({
        "selection_strategy": {
            "mutation": "bandit",
            "fitness_shaper": "sharing",
            "rate_adapter": "adaptive",
        },
        "evolution": {
            "population_size": 4,
            "elitism_size": 1,
            "tournament_size": 2,
            "crossover_rate": 0.7,
            "mutation_rate": 0.5,
            "max_depth": 4,
            "min_depth": 2,
            "stepsize": True,
            "c_factor": 0.85,
            "max_evaluations": None,
        },
    })
    init_pop = container.population_fac().create(4, 2, 4, 2, True)
    # Ensure at least one gate has StepSize so sigma_quantiles is populated
    for ind in init_pop.get_individuals():
        for col in ind.columns:
            for g in col.get_gates():
                if g.parameters and not g.steps_sizes:
                    g.steps_sizes = [StepSize(sigma=0.5) for _ in g.parameters]
    opt = container.optimizer()
    opt.run(init_pop, max_generations=2, fidelity_threshold=None)

    saved = json.loads((tmp_path / "obs.json").read_text(encoding="utf-8"))
    gen0_tel = saved["generations"][0]["telemetry"]
    summary_tel = saved["summary"]["telemetry"]
    for key in (
        "d_5dec",
        "d_skel",
        "skeleton_diversity",
        "ucb1_arm_shares",
        "ucb1_mean_rewards",
        "operator_cx_deltas",
        "fraction_shared",
        "sigma_quantiles",
        "crossover_vs_mutation_delta_fid",
    ):
        assert key in gen0_tel
        assert key in summary_tel
    assert saved["generations"][0]["skeleton_diversity"] == pytest.approx(gen0_tel["d_skel"])


def test_memetic_one_plus_one_es_budget_accounting_and_b8_guards(tmp_path: Path) -> None:
    import math

    from optimization.baselines import FixedAnsatzVQEBaseline, MemeticOnePlusOneESOptimizer
    from qiskit.circuit.library import RXGate, RYGate
    from shared.value_objects import StepSize

    adapter = QiskitAdapter()
    target_sv = _bell_target_sv()

    # Guard 1a: m == 0 continuous parameters -> skip COBYLA and continue (1+1)-ES without wasting budget
    eval_m0 = CountingFitnessEvaluator(FidelityFitnessEvaluator(target_sv, adapter))
    mut_m0 = RandomMutationSelector(
        mutation_strategies=[SwapControlTargetMutation()],
        mutation_rate=1.0,
    )
    obs_m0 = JsonProgressObserver(str(tmp_path / "mem_m0.json"), "mem_m0")
    opt_m0 = MemeticOnePlusOneESOptimizer(
        fitness_evaluator=eval_m0,
        mutation=mut_m0,
        observer=obs_m0,
        max_evaluations=15,
        phase_a_fraction=0.80,
        eval_log_interval=5,
    )
    no_param_init = Population([
        Circuit(count_qubits=2, columns=[Column([Gate(HGate, [0], [])]), Column([Gate(CXGate, [0, 1], [])])])
    ])
    pop_m0 = opt_m0.run(no_param_init, max_generations=50, fidelity_threshold=None)
    assert len(pop_m0) == 1
    assert eval_m0.call_count == 15
    saved_m0 = json.loads((tmp_path / "mem_m0.json").read_text(encoding="utf-8"))
    assert saved_m0["summary"]["total_fitness_evaluations"] == 15

    # Guard 1b: remaining_budget <= m + 1 -> skip COBYLA and continue (1+1)-ES mutations
    eval_low = CountingFitnessEvaluator(FidelityFitnessEvaluator(target_sv, adapter))
    mut_low = RandomMutationSelector(
        mutation_strategies=[GateParameterMutation(eval_low, c_factor=0.85, use_evolutionary_strategy=False)],
        mutation_rate=1.0,
    )
    obs_low = JsonProgressObserver(str(tmp_path / "mem_low.json"), "mem_low")
    opt_low = MemeticOnePlusOneESOptimizer(
        fitness_evaluator=eval_low,
        mutation=mut_low,
        observer=obs_low,
        max_evaluations=10,
        phase_a_fraction=0.60,
        eval_log_interval=3,
    )
    four_param_circ = Circuit(
        count_qubits=2,
        columns=[
            Column([Gate(RXGate, [0], [0.2]), Gate(RYGate, [1], [0.4])]),
            Column([Gate(CXGate, [0, 1], [])]),
            Column([Gate(RXGate, [0], [0.6]), Gate(RYGate, [1], [0.8])]),
        ],
    )
    random.seed(51)
    opt_low.run(Population([four_param_circ]), max_generations=50, fidelity_threshold=None)
    assert eval_low.call_count == 10

    # Guards 2, 3, 4, 5: _reset_circuit_eval_flags before CountingFitnessEvaluator,
    # no mid-loop mod 2*pi wrapping (wrapped once on final persistence),
    # _BudgetExhaustedStop hard cap, and single observer save().
    raw_seen_angles: list[float] = []
    base_eval = FidelityFitnessEvaluator(target_sv, adapter)

    class _SpyFitnessEvaluator(CountingFitnessEvaluator):
        def evaluate(self, circuit: Circuit):
            for col in circuit.columns:
                for g in col.get_gates():
                    for p in g.parameters:
                        raw_seen_angles.append(float(p))
            return super().evaluate(circuit)

    spy_eval = _SpyFitnessEvaluator(base_eval)
    mut_b8 = RandomMutationSelector(
        mutation_strategies=[
            GateParameterMutation(spy_eval, c_factor=0.85, use_evolutionary_strategy=True),
        ],
        mutation_rate=1.0,
    )

    class _CountingObserver(JsonProgressObserver):
        def __init__(self, filename: str, test_filename: str = "") -> None:
            super().__init__(filename, test_filename)
            self.save_calls = 0
            self.summary_calls = 0

        def set_summary(self, *args, **kwargs) -> None:
            self.summary_calls += 1
            super().set_summary(*args, **kwargs)

        def save(self) -> None:
            self.save_calls += 1
            super().save()

    obs_b8 = _CountingObserver(str(tmp_path / "mem_b8.json"), "mem_b8")
    opt_b8 = MemeticOnePlusOneESOptimizer(
        fitness_evaluator=spy_eval,
        mutation=mut_b8,
        observer=obs_b8,
        max_evaluations=30,
        phase_a_fraction=0.20,
        cobyla_rhobeg=0.5,
        eval_log_interval=5,
    )
    # Near-zero angle so COBYLA's rhobeg=0.5 steps naturally cross 0 into negative unwrapped values
    near_zero_circ = Circuit(
        count_qubits=2,
        columns=[
            Column([
                Gate(RYGate, [0], [0.02], steps_sizes=[StepSize(sigma=0.001)]),
                Gate(RXGate, [1], [6.26], steps_sizes=[StepSize(sigma=0.001)]),
            ]),
            Column([Gate(CXGate, [0, 1], [])]),
        ],
    )
    random.seed(52)
    np.random.seed(52)
    final_pop = opt_b8.run(Population([near_zero_circ]), max_generations=100, fidelity_threshold=None)
    assert spy_eval.call_count <= 30
    assert spy_eval.call_count == 30
    assert obs_b8.summary_calls == 1
    assert obs_b8.save_calls == 1

    # Verify unwrapped mid-loop parameters occurred (either < 0 or >= 2*pi) during COBYLA
    assert any(a < 0.0 or a >= 2.0 * math.pi for a in raw_seen_angles)

    # Verify final persisted angles are wrapped once into [0, 2*pi)
    best_c = final_pop.get_fittest()
    assert best_c is not None
    for col in best_c.columns:
        for g in col.get_gates():
            for p in g.parameters:
                assert 0.0 <= p < 2.0 * math.pi

    saved_b8 = json.loads((tmp_path / "mem_b8.json").read_text(encoding="utf-8"))
    eval_seq = [g["total_evaluations"] for g in saved_b8["generations"]]
    assert eval_seq == sorted(eval_seq)
    assert saved_b8["summary"]["total_fitness_evaluations"] == spy_eval.call_count

    # Sanity check FixedAnsatzVQEBaseline isn't polluted by stray imports
    assert FixedAnsatzVQEBaseline.build_hea_circuit(2).count_qubits == 2


def test_hea_cobyla_disjoint_columns_architecture_and_multistart_budget(tmp_path: Path) -> None:
    import math

    from optimization.baselines import FixedAnsatzVQEBaseline

    # 1. Verify exact 6n+2 pairwise-disjoint columns, 2n(2n+1) params, and NN-only CX for n=2,4,5,6
    for n in (2, 4, 5, 6):
        hea = FixedAnsatzVQEBaseline.build_hea_circuit(num_qubits=n)
        assert hea.count_qubits == n
        assert hea.depth == 6 * n + 2
        assert hea.depth <= 10 * n

        total_params = 0
        for col in hea.columns:
            seen_qubits: list[int] = []
            for g in col.get_gates():
                seen_qubits.extend(g.qubits)
                total_params += len(g.parameters)
                if g.gate_class.__name__ == "CXGate":
                    assert abs(g.qubits[0] - g.qubits[1]) == 1
            assert len(seen_qubits) == len(set(seen_qubits))
        assert total_params == 2 * n * (2 * n + 1)

    # 2. Verify multi-start policy exhausts budget via restarts when COBYLA converges early
    adapter = QiskitAdapter()
    counting_eval = CountingFitnessEvaluator(FidelityFitnessEvaluator(_bell_target_sv(), adapter))
    obs = JsonProgressObserver(str(tmp_path / "hea_ms.json"), "hea_ms")
    hea_opt = FixedAnsatzVQEBaseline(
        fitness_evaluator=counting_eval,
        observer=obs,
        num_qubits=2,
        num_layers=1,
        max_evaluations=45,
        cobyla_rhobeg=0.5,
        cobyla_tol=0.1,
        eval_log_interval=10,
    )
    random.seed(71)
    np.random.seed(71)
    best_pop = hea_opt.run(Population(), max_generations=100, fidelity_threshold=None)
    assert len(best_pop) == 1
    assert counting_eval.call_count == 45
    saved = json.loads((tmp_path / "hea_ms.json").read_text(encoding="utf-8"))
    assert saved["summary"]["total_fitness_evaluations"] == 45
    for col in best_pop.get_fittest().columns:
        for g in col.get_gates():
            for p in g.parameters:
                assert 0.0 <= p < 2.0 * math.pi


def test_p1_memetic_container_runner_loader_and_legacy_hash_invariance(tmp_path: Path) -> None:
    import pytest
    from experiment.config import ExperimentConfig, FitnessEvaluatorType, PhaseConfig
    from experiment.test_loader import TestConfigLoader
    from shared.exceptions import InvalidConfigurationError

    phase = PhaseConfig(
        use_stepsize=True,
        fitness_evaluator=FitnessEvaluatorType.CNOT_PENALTY,
        use_adaptive_rates=False,
        use_bandit_mutation=False,
        parent_selection=SelectionType.TOURNAMENT,
        survivor_selection=SelectionType.TOURNAMENT,
        use_fitness_sharing=False,
        crossover_strategy=CrossoverType.SINGLEPOINT,
        generations=10,
        fidelity_threshold_stop=None,
        crossover_rate=0.0,
        mutation_rate=1.0,
    )
    sv_data = list(_bell_target_sv().data)
    cfg_omitted = ExperimentConfig(
        seed=100,
        target_statevector_data=sv_data,
        filename_target_circuit="results/target_circuits/target_GHZ.json",
        phases=[phase],
        resume_from_checkpoint=False,
        tournament_size=1,
        c_factor=0.85,
    )
    cfg_nones = ExperimentConfig(
        seed=100,
        target_statevector_data=sv_data,
        filename_target_circuit="results/target_circuits/target_GHZ.json",
        phases=[phase],
        resume_from_checkpoint=False,
        tournament_size=1,
        c_factor=0.85,
        memetic_phase_a_fraction=None,
        cobyla_rhobeg=None,
        hea_layers=None,
    )
    assert list(cfg_omitted.get_config_hash()) == list(cfg_nones.get_config_hash())

    for bad_kwargs in (
        {"memetic_phase_a_fraction": 1.5},
        {"cobyla_rhobeg": 0.0},
        {"hea_layers": 0},
    ):
        with pytest.raises(InvalidConfigurationError):
            ExperimentConfig(
                seed=100,
                target_statevector_data=sv_data,
                filename_target_circuit="results/target_circuits/target_GHZ.json",
                phases=[phase],
                resume_from_checkpoint=False,
                tournament_size=1,
                c_factor=0.85,
                **bad_kwargs,
            )

    loader = TestConfigLoader(tmp_path)
    for opt_type in ("one_plus_one_es_cobyla", "hea_cobyla"):
        subdir = str(tmp_path / f"runs_{opt_type}")
        raw_cfg = {
            "seed": 100,
            "target_statevector_data": sv_data,
            "filename_target_circuit": "results/target_circuits/target_GHZ.json",
            "resume_from_checkpoint": False,
            "num_qubits": 2,
            "min_depth": 2,
            "max_depth": 4,
            "target_depth": 4,
            "population_size": 1,
            "elitism_size": 1,
            "tournament_size": 1,
            "c_factor": 0.85,
            "optimizer_type": opt_type,
            "max_evaluations": 20,
            "results_subdir": subdir,
            "allowed_gates": ["IGate", "HGate", "RXGate", "RYGate", "RZGate", "CXGate"],
            "phases": [
                {
                    "use_stepsize": opt_type == "one_plus_one_es_cobyla",
                    "fitness_evaluator": "cnot_penalty",
                    "use_adaptive_rates": False,
                    "use_bandit_mutation": False,
                    "parent_selection": "TOURNAMENT",
                    "survivor_selection": "TOURNAMENT",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "singlepoint",
                    "generations": 20,
                    "fidelity_threshold_stop": None,
                    "crossover_rate": 0.0,
                    "mutation_rate": 1.0 if opt_type == "one_plus_one_es_cobyla" else 0.0,
                }
            ],
        }
        built = loader._build_experiment({**raw_cfg, "max_depth": 4, "min_depth": 2})
        assert built.optimizer_type == opt_type

        runner_cfg = {
            **raw_cfg,
            "phases": [
                {
                    "use_stepsize": opt_type == "one_plus_one_es_cobyla",
                    "fitness_evaluator": FitnessEvaluatorType.CNOT_PENALTY,
                    "use_adaptive_rates": False,
                    "use_bandit_mutation": False,
                    "parent_selection": SelectionType.TOURNAMENT,
                    "survivor_selection": SelectionType.TOURNAMENT,
                    "use_fitness_sharing": False,
                    "crossover_strategy": CrossoverType.SINGLEPOINT,
                    "generations": 20,
                    "fidelity_threshold_stop": None,
                    "crossover_rate": 0.0,
                    "mutation_rate": 1.0 if opt_type == "one_plus_one_es_cobyla" else 0.0,
                }
            ],
        }
        runner = ExperimentRunner(runner_cfg, f"{opt_type}.json", AppContainer)
        res = runner.run(position_id=0)
        assert 1 <= res["total_evaluations"] <= 20
