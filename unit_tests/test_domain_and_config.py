import json
import math
from pathlib import Path

import numpy as np
import pytest
from containers import QuantumCircuitContainer
from evolutionary_algorithm.selection import SelectionType
from experiment.config import ExperimentConfig, FitnessEvaluatorType, PhaseConfig
from experiment.test_loader import TestConfigLoader
from optimization.fitness import (
    CNOTPenaltyFitnessEvaluator,
    FidelityFitnessEvaluator,
    WeightedFidelityFitnessEvaluator,
)
from qiskit.circuit.library import CPhaseGate, CUGate, CXGate, HGate, RXGate
from qiskit.quantum_info import Statevector, state_fidelity
from quantum_circuit.circuit import Circuit
from quantum_circuit.column import Column
from quantum_circuit.gate import Gate
from quantum_circuit.qiskit_adapter import QiskitAdapter
from shared.exceptions import InvalidConfigurationError, TargetCircuitError
from shared.value_objects import CrossoverType, StepSize


def _make_phase(**overrides) -> PhaseConfig:
    defaults = {
        "use_stepsize": False,
        "fitness_evaluator": FitnessEvaluatorType.DEFAULT,
        "use_adaptive_rates": False,
        "use_bandit_mutation": False,
        "parent_selection": SelectionType.ROULETTE,
        "survivor_selection": SelectionType.NSGA2,
        "use_fitness_sharing": False,
        "crossover_strategy": CrossoverType.BLOCKWISE,
        "generations": 10,
        "fidelity_threshold_stop": 0.99999,
        "crossover_rate": 0.8,
        "mutation_rate": 0.25,
    }
    defaults.update(overrides)
    return PhaseConfig(**defaults)


def test_circuit_preserves_distinct_fitness_and_base_fitness() -> None:
    gate = Gate(gate_class=HGate, qubits=[0], parameters=[])
    circ = Circuit(
        count_qubits=2,
        columns=[Column([gate])],
        fitness=0.42,
        base_fitness=0.84,
        fidelity=0.85,
    )
    assert circ.fitness == pytest.approx(0.42)
    assert circ.base_fitness == pytest.approx(0.84)
    assert circ.fidelity == pytest.approx(0.85)


def test_gate_factory_json_round_trip_with_stepsize() -> None:
    original = Circuit(
        count_qubits=2,
        columns=[
            Column([Gate(HGate, [0], [])]),
            Column([
                Gate(RXGate, [0], [1.2345], steps_sizes=[StepSize(sigma=0.35, history_len=5, history=[1, 0])]),
                Gate(CXGate, [0, 1], []),
            ]),
        ],
        fitness=0.9,
        base_fitness=0.9,
        fidelity=0.9,
    )
    circ_dict = original.to_dict()

    qc_container = QuantumCircuitContainer()
    qc_container.config.from_dict({"quantum": {"allowed_gates": ["HGate", "RXGate", "CXGate"]}})
    reconstructed = qc_container.circuit_factory().create_from_dict(circ_dict)

    assert reconstructed.count_qubits == 2
    assert reconstructed.depth == 2
    rx_gate = next(iter(reconstructed.columns[1].get_gates()))
    assert rx_gate.gate_class is RXGate
    assert rx_gate.parameters == pytest.approx([1.2345])
    assert rx_gate.steps_sizes is not None
    assert rx_gate.steps_sizes[0].sigma == pytest.approx(0.35)
    assert rx_gate.steps_sizes[0].history == [1, 0]


def test_experiment_config_validation_and_invalid_optimizer_error() -> None:
    phase = _make_phase()
    with pytest.raises(ValueError, match="tournament_size"):
        ExperimentConfig(
            seed=100,
            target_statevector_data=[1.0, 0.0, 0.0, 0.0],
            filename_target_circuit="results/target_circuits/target_GHZ.json",
            phases=[_make_phase(parent_selection=SelectionType.TOURNAMENT)],
            resume_from_checkpoint=False,
        )

    with pytest.raises(InvalidConfigurationError):
        ExperimentConfig(
            seed=100,
            target_statevector_data=[1.0, 0.0, 0.0, 0.0],
            filename_target_circuit="results/target_circuits/target_GHZ.json",
            phases=[phase],
            resume_from_checkpoint=False,
            optimizer_type="invalid_optimizer",
        )


def test_experiment_config_legacy_hash_invariance() -> None:
    etapa1_dir = Path("tests/Etapa1:Avaliação_de_Operadores_Geneticos_Fundamentais")
    etapa1_cfgs, _ = TestConfigLoader(etapa1_dir).load_all(update_json=False)
    assert len(etapa1_cfgs) > 0

    etapa7_dir = Path("tests/Etapa7:Configuracoes_Especificas_por_Alvo")
    configs, filenames = TestConfigLoader(etapa7_dir).load_all(update_json=False)
    assert len(configs) > 0

    for cfg, fname in zip(configs, filenames):
        raw_json = json.loads((etapa7_dir / fname).read_text(encoding="utf-8"))
        expected_result_filepath = raw_json["phases"][-1]["result_filepath"]
        expected_hash = Path(expected_result_filepath).name.split("_")[0]
        actual_hashes = list(cfg.get_config_hash())
        assert actual_hashes[-1] == expected_hash


def test_test_loader_raises_target_circuit_error_on_malformed_json(tmp_path: Path) -> None:
    bad_target = tmp_path / "bad_target.json"
    bad_target.write_text("{invalid json", encoding="utf-8")
    with pytest.raises(TargetCircuitError):
        TestConfigLoader._load_target_from_file(bad_target)


def test_experiment_config_results_subdir_isolation() -> None:
    phase = _make_phase()
    cfg = ExperimentConfig(
        seed=100,
        target_statevector_data=[1.0, 0.0, 0.0, 0.0],
        filename_target_circuit="results/target_circuits/target_GHZ.json",
        phases=[phase],
        resume_from_checkpoint=False,
        results_subdir="results/paper_natcomp/runs",
    )
    paths = list(cfg.config_file_path)
    assert len(paths) == 1
    assert "results/paper_natcomp/runs/" in paths[0]
    assert "/results/pha=" not in paths[0]


def test_fitness_evaluators_fidelity_and_cnot_penalty() -> None:
    adapter = QiskitAdapter()
    bell_circ = Circuit(
        count_qubits=2,
        columns=[
            Column([Gate(HGate, [0], [])]),
            Column([Gate(CXGate, [0, 1], [])]),
        ],
    )
    target_sv = Statevector.from_instruction(adapter.from_domain(bell_circ))

    fidelity_eval = FidelityFitnessEvaluator(target_sv, adapter)
    fit, fid = fidelity_eval.evaluate(bell_circ)
    assert fit == pytest.approx(1.0, abs=1e-9)
    assert fid == pytest.approx(1.0, abs=1e-9)

    cnot_legacy = CNOTPenaltyFitnessEvaluator(
        target_sv, adapter, max_allowed_cx=2, mode="legacy_nonmonotone"
    )
    assert cnot_legacy.mode == "legacy_nonmonotone"
    leg_fit, leg_fid = cnot_legacy.evaluate(bell_circ)
    assert leg_fid == pytest.approx(1.0, abs=1e-9)
    # Legacy: 1 CX out of max_allowed_cx=2 => cx_penalty = 1.0 - 0.15 * 0.5 = 0.925
    assert leg_fit == pytest.approx(0.925, abs=1e-6)

    cnot_eval = CNOTPenaltyFitnessEvaluator(target_sv, adapter, max_allowed_cx=2)
    assert cnot_eval.mode == "monotone"
    pen_fit, pen_fid = cnot_eval.evaluate(bell_circ)
    assert pen_fid == pytest.approx(1.0, abs=1e-9)
    # Monotone: (1.0 + 0.05 / (1.0 + 0.5)) / 1.05 = 0.9841269841269842
    assert pen_fit == pytest.approx((1.0 + 0.05 / 1.5) / 1.05, abs=1e-9)
    assert pen_fit == pytest.approx(0.984126984, abs=1e-9)

    weighted_legacy = WeightedFidelityFitnessEvaluator(
        target_sv, adapter, target_depth=4, mode="legacy_nonmonotone"
    )
    assert weighted_legacy.mode == "legacy_nonmonotone"
    w_leg_fit, w_leg_fid = weighted_legacy.evaluate(bell_circ)
    assert w_leg_fid == pytest.approx(1.0, abs=1e-9)
    assert w_leg_fit == pytest.approx(0.95, abs=1e-9)

    weighted_eval = WeightedFidelityFitnessEvaluator(target_sv, adapter, target_depth=4)
    assert weighted_eval.mode == "monotone"
    w_fit, w_fid = weighted_eval.evaluate(bell_circ)
    assert w_fid == pytest.approx(1.0, abs=1e-9)
    assert w_fit == pytest.approx((1.0 + 0.03 / 1.5) / 1.03, abs=1e-9)

    with pytest.raises(InvalidConfigurationError):
        CNOTPenaltyFitnessEvaluator(target_sv, adapter, max_allowed_cx=2, mode="invalid")
    with pytest.raises(InvalidConfigurationError):
        WeightedFidelityFitnessEvaluator(target_sv, adapter, target_depth=4, mode="invalid")


def _build_cx_and_depth_circuit(num_cx_and_cols: int, fidelity: float) -> Circuit:
    columns = [Column([Gate(CXGate, [0, 1], [])]) for _ in range(num_cx_and_cols)]
    return Circuit(count_qubits=2, columns=columns, fidelity=fidelity)


def test_monotone_fitness_strictly_increasing_in_f_and_decreasing_in_r() -> None:
    adapter = QiskitAdapter()
    target_sv = Statevector([1.0, 0.0, 0.0, 0.0])

    ref_scale = 20
    cnot_eval = CNOTPenaltyFitnessEvaluator(target_sv, adapter, max_allowed_cx=ref_scale)
    weighted_eval = WeightedFidelityFitnessEvaluator(target_sv, adapter, target_depth=ref_scale)

    ratios = [0.0, 0.05, 0.5, 1.0, 2.0, 5.0]
    counts = [round(r * ref_scale) for r in ratios]
    f_grid = np.linspace(0.0, 1.0, 1001)

    for evaluator, eta in ((cnot_eval, 0.05), (weighted_eval, 0.03)):
        grid_matrix = np.zeros((len(ratios), len(f_grid)), dtype=float)

        for r_idx, (r, k) in enumerate(zip(ratios, counts)):
            # 1. Exact [0, 1] clamping on float roundoff inputs (-1e-15 and 1.0 + 1e-15)
            fit_neg_eps, fid_neg_eps = evaluator.evaluate(_build_cx_and_depth_circuit(k, -1e-15))
            assert fid_neg_eps == pytest.approx(-1e-15, abs=1e-18)
            assert fit_neg_eps == 0.0

            fit_zero, _ = evaluator.evaluate(_build_cx_and_depth_circuit(k, 0.0))
            assert fit_zero == 0.0

            expected_at_one = (1.0 + eta / (1.0 + r)) / (1.0 + eta)
            fit_one, _ = evaluator.evaluate(_build_cx_and_depth_circuit(k, 1.0))
            assert fit_one == pytest.approx(expected_at_one, abs=1e-15)
            if r == 0.0:
                assert fit_one == 1.0
            else:
                assert 0.0 < fit_one < 1.0

            fit_pos_eps, fid_pos_eps = evaluator.evaluate(
                _build_cx_and_depth_circuit(k, 1.0 + 1e-15)
            )
            assert fid_pos_eps == pytest.approx(1.0 + 1e-15, abs=1e-18)
            assert fit_pos_eps == pytest.approx(fit_one, abs=1e-15)
            assert 0.0 <= fit_pos_eps <= 1.0

            # 2. Evaluate full 1,001-point grid F in [0, 1]
            for f_idx, f_val in enumerate(f_grid):
                fit_val, _ = evaluator.evaluate(_build_cx_and_depth_circuit(k, float(f_val)))
                assert 0.0 <= fit_val <= 1.0
                grid_matrix[r_idx, f_idx] = fit_val

            # Strict F-monotonicity everywhere on [0, 1]: df/dF > 1 / (1 + eta) > 0
            f_diffs = np.diff(grid_matrix[r_idx])
            assert np.all(f_diffs > 0.0)
            numerical_df_df = f_diffs / np.diff(f_grid)
            assert np.all(numerical_df_df >= (1.0 / (1.0 + eta)) - 1e-12)

            # Analytical derivative df_mono/dF >= 1/(1+eta) > 0 on (0, 1] in float64
            pos_f = f_grid[1:]
            analytical_df_df = (1.0 + eta * 101.0 * (1.0 / (1.0 + r)) * (pos_f**100)) / (
                1.0 + eta
            )
            assert np.all(analytical_df_df >= 1.0 / (1.0 + eta))
            assert np.all(analytical_df_df > 0.0)
            assert np.all(analytical_df_df[pos_f >= 0.76] > 1.0 / (1.0 + eta))
            assert int(np.argmax(grid_matrix[r_idx])) == len(f_grid) - 1

        # 3. Structural parsimony across unclamped r in {0.0, 0.05, 0.5, 1.0, 2.0, 5.0}
        # Never increases with r anywhere on [0, 1], and strictly decreases on high-fidelity
        # active gating regime (including r = 1.0 -> 2.0 -> 5.0 > 1, proving no plateau).
        r_diffs = np.diff(grid_matrix, axis=0)
        assert np.all(r_diffs <= 0.0)
        high_fidelity_mask = f_grid >= 0.76
        assert np.all(r_diffs[:, high_fidelity_mask] < 0.0)

        # Analytical derivative df_mono/dr = -eta * F^101 / ((1 + eta) * (1 + r)^2) < 0
        active_f = f_grid[f_grid >= 0.01]
        for r in ratios:
            analytical_df_dr = -(eta * (active_f**101)) / ((1.0 + eta) * ((1.0 + r) ** 2))
            assert np.all(analytical_df_dr < 0.0)


def test_propositions_1_and_2_stationary_points_and_dominance_thresholds() -> None:
    adapter = QiskitAdapter()
    target_sv = Statevector([1.0, 0.0, 0.0, 0.0])

    # Proposition 1: Legacy CNOT_PENALTY interior maximizers F*(k) < 1 on GHZ-4 (max_cx = 14)
    cnot_leg_4q = CNOTPenaltyFitnessEvaluator(
        target_sv, adapter, max_allowed_cx=14, mode="legacy_nonmonotone"
    )
    cnot_mono_4q = CNOTPenaltyFitnessEvaluator(
        target_sv, adapter, max_allowed_cx=14, mode="monotone"
    )

    expected_stationary_4q = {
        3: 0.9882935055955829,
        5: 0.9832579216076347,
        6: 0.9814668636961337,
        9: 0.9774954148767748,
    }
    empirical_ghz4_values = {
        3: 0.98830,
        5: 0.98326,
        6: 0.98147,
        9: 0.97750,
    }
    for k, expected_f_star in expected_stationary_4q.items():
        r = k / 14.0
        f_star = (15.15 * r) ** (-0.01)
        assert f_star == pytest.approx(expected_f_star, abs=1e-12)
        assert f_star == pytest.approx(empirical_ghz4_values[k], abs=1e-5)
        assert f_star < 1.0

        leg_at_star, _ = cnot_leg_4q.evaluate(_build_cx_and_depth_circuit(k, f_star))
        leg_at_one, _ = cnot_leg_4q.evaluate(_build_cx_and_depth_circuit(k, 1.0))
        assert leg_at_star > leg_at_one  # Legacy strictly penalizes F -> 1 above F*(k)

        mono_at_star, _ = cnot_mono_4q.evaluate(_build_cx_and_depth_circuit(k, f_star))
        mono_at_one, _ = cnot_mono_4q.evaluate(_build_cx_and_depth_circuit(k, 1.0))
        assert mono_at_one > mono_at_star  # Monotone uniquely maximizes at F = 1.0

    # Proposition 1 critical ratio r_crit = 1 / 15.15 across 4q (14), 5q (35), 6q (75)
    r_crit = 1.0 / 15.15
    assert (1 / 14) > r_crit
    assert (3 / 35) > r_crit and (2 / 35) < r_crit
    assert (5 / 75) > r_crit and (4 / 75) < r_crit

    # Proposition 1: Legacy WEIGHTED at minimal legal depth ratio r_d = 0.20 (d_min=n, d_target=5n)
    w_leg = WeightedFidelityFitnessEvaluator(
        target_sv, adapter, target_depth=20, mode="legacy_nonmonotone"
    )
    w_mono = WeightedFidelityFitnessEvaluator(
        target_sv, adapter, target_depth=20, mode="monotone"
    )
    f_star_w = (10.1 * 0.20) ** (-0.01)
    assert f_star_w == pytest.approx(0.992994, abs=1e-6)
    w_leg_star, _ = w_leg.evaluate(_build_cx_and_depth_circuit(4, f_star_w))
    w_leg_one, _ = w_leg.evaluate(_build_cx_and_depth_circuit(4, 1.0))
    assert w_leg_star > w_leg_one == pytest.approx(0.98, abs=1e-12)
    w_mono_star, _ = w_mono.evaluate(_build_cx_and_depth_circuit(4, f_star_w))
    w_mono_one, _ = w_mono.evaluate(_build_cx_and_depth_circuit(4, 1.0))
    assert w_mono_one > w_mono_star

    # Proposition 2 Property 4: Low-fidelity dormancy & near-lexicographic dominance at ~0.99497
    assert 0.05 * (0.50**101) == pytest.approx(1.9721522630525295e-32, rel=1e-12)
    dormant_r0, _ = cnot_mono_4q.evaluate(_build_cx_and_depth_circuit(0, 0.50))
    dormant_r5, _ = cnot_mono_4q.evaluate(_build_cx_and_depth_circuit(70, 0.50))
    assert dormant_r0 == dormant_r5

    ceiling_exact, _ = cnot_mono_4q.evaluate(_build_cx_and_depth_circuit(14, 1.0))
    assert ceiling_exact == pytest.approx(1.025 / 1.05, abs=1e-12)
    zero_cx_below, _ = cnot_mono_4q.evaluate(_build_cx_and_depth_circuit(0, 0.99496))
    zero_cx_above, _ = cnot_mono_4q.evaluate(_build_cx_and_depth_circuit(0, 0.99497))
    assert zero_cx_below < ceiling_exact < zero_cx_above


def test_dicke_statevector_norm_and_amplitudes() -> None:
    from generate_benchmarks import dicke_statevector

    vec = dicke_statevector(num_qubits=4, hamming_weight=2)
    assert len(vec) == 16
    assert math.isclose(float(np.linalg.norm(vec)), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    expected_amp = 1.0 / math.sqrt(6.0)
    non_zero = [i for i, v in enumerate(vec) if abs(v) > 1e-12]
    assert len(non_zero) == 6
    for idx in non_zero:
        assert bin(idx).count("1") == 2
        assert vec[idx] == pytest.approx(expected_amp, rel=1e-9)


def test_qiskit_version_satisfies_cve_floor() -> None:
    import qiskit
    import qiskit_aer

    version_tuple = tuple(int(part) for part in qiskit.__version__.split(".")[:3])
    assert (1, 4, 2) <= version_tuple < (2, 0, 0)
    aer_tuple = tuple(int(part) for part in qiskit_aer.__version__.split(".")[:3])
    assert (0, 15, 1) <= aer_tuple < (0, 17, 0)


def test_gate_factory_all_27_gates_instantiate_and_simulate() -> None:
    from quantum_circuit.gate_factory import GateFactory

    factory = GateFactory(allowed_gates=None)
    all_classes = [cls for gate_list in factory._gate_class_map.values() for cls in gate_list]
    assert len(all_classes) == 27

    adapter = QiskitAdapter()
    for num_qubits, gate_list in factory._gate_class_map.items():
        for gate_class in gate_list:
            params = GateFactory._generate_random_params_for_gate(gate_class)
            domain_gate = Gate(gate_class=gate_class, qubits=list(range(num_qubits)), parameters=params)
            circ = Circuit(count_qubits=num_qubits, columns=[Column([domain_gate])])
            qc = adapter.from_domain(circ)
            sv = Statevector.from_instruction(qc)
            assert math.isclose(float(np.linalg.norm(sv.data)), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_gate_factory_legacy_cu1_and_cu3_aliases() -> None:
    from quantum_circuit.gate_factory import GateFactory

    factory = GateFactory(allowed_gates=None)
    adapter = QiskitAdapter()

    cu1_gate = factory.create_from_dict({
        "gate_class_name": "CU1Gate",
        "qubits": [0, 1],
        "parameters": [0.75],
        "step_sizes": [],
    })
    assert cu1_gate.gate_class is CPhaseGate
    assert cu1_gate.parameters == pytest.approx([0.75])

    cu3_gate = factory.create_from_dict({
        "gate_class_name": "CU3Gate",
        "qubits": [0, 1],
        "parameters": [0.5, 1.1, 2.2],
        "step_sizes": [],
    })
    assert cu3_gate.gate_class is CUGate
    assert cu3_gate.parameters == pytest.approx([0.5, 1.1, 2.2, 0.0])

    restricted_factory = GateFactory(allowed_gates=["CPhaseGate", "CUGate"])
    assert restricted_factory.create_from_dict({
        "gate_class_name": "CU1Gate",
        "qubits": [0, 1],
        "parameters": [0.25],
    }).gate_class is CPhaseGate
    assert restricted_factory.create_from_dict({
        "gate_class_name": "CU3Gate",
        "qubits": [0, 1],
        "parameters": [0.1, 0.2, 0.3],
    }).parameters == pytest.approx([0.1, 0.2, 0.3, 0.0])

    circ = Circuit(count_qubits=2, columns=[Column([cu1_gate]), Column([cu3_gate])])
    sv = Statevector.from_instruction(adapter.from_domain(circ))
    assert math.isclose(float(np.linalg.norm(sv.data)), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_regenerated_dicke_target_reproduces_exact_statevector() -> None:
    from generate_benchmarks import dicke_statevector
    from quantum_circuit.circuit_factory import CircuitFactory
    from quantum_circuit.gate_factory import GateFactory

    target_path = Path("results/target_circuits/target_DICKE_4_2.json")
    target_data = json.loads(target_path.read_text(encoding="utf-8"))

    factory = CircuitFactory(GateFactory(allowed_gates=None))
    domain_circ = factory.create_from_dict(target_data)
    adapter = QiskitAdapter()
    qc = adapter.from_domain(domain_circ)
    actual_sv = Statevector.from_instruction(qc)
    expected_sv = Statevector(dicke_statevector(num_qubits=4, hamming_weight=2))

    assert state_fidelity(actual_sv, expected_sv) == pytest.approx(1.0, abs=1e-9)


def test_experiment_config_max_allowed_cx_validation_hash_and_wiring(tmp_path: Path) -> None:
    from containers import AppContainer
    from experiment.runner import ExperimentRunner

    phase = _make_phase(fitness_evaluator=FitnessEvaluatorType.CNOT_PENALTY)
    cfg_default = ExperimentConfig(
        seed=100,
        target_statevector_data=[1.0, 0.0, 0.0, 0.0],
        filename_target_circuit="results/target_circuits/target_GHZ.json",
        phases=[phase],
        resume_from_checkpoint=False,
    )
    assert cfg_default.max_allowed_cx == 14

    with pytest.raises(InvalidConfigurationError):
        ExperimentConfig(
            seed=100,
            target_statevector_data=[1.0, 0.0, 0.0, 0.0],
            filename_target_circuit="results/target_circuits/target_GHZ.json",
            phases=[phase],
            resume_from_checkpoint=False,
            max_allowed_cx=0,
        )

    with pytest.raises(InvalidConfigurationError):
        ExperimentConfig(
            seed=100,
            target_statevector_data=[1.0, 0.0, 0.0, 0.0],
            filename_target_circuit="results/target_circuits/target_GHZ.json",
            phases=[phase],
            resume_from_checkpoint=False,
            max_allowed_cx=-3,
        )

    cfg_custom = ExperimentConfig(
        seed=100,
        target_statevector_data=[1.0, 0.0, 0.0, 0.0],
        filename_target_circuit="results/target_circuits/target_GHZ.json",
        phases=[phase],
        resume_from_checkpoint=False,
        max_allowed_cx=75,
    )
    assert list(cfg_custom.get_config_hash()) != list(cfg_default.get_config_hash())

    runner = ExperimentRunner(
        {
            "seed": 100,
            "target_statevector_data": [1.0, 0.0, 0.0, 0.0],
            "filename_target_circuit": "results/target_circuits/target_GHZ.json",
            "resume_from_checkpoint": False,
            "max_allowed_cx": 75,
            "phases": [
                {
                    "use_stepsize": False,
                    "fitness_evaluator": FitnessEvaluatorType.CNOT_PENALTY,
                    "use_adaptive_rates": False,
                    "use_bandit_mutation": False,
                    "parent_selection": SelectionType.ROULETTE,
                    "survivor_selection": SelectionType.NSGA2,
                    "use_fitness_sharing": False,
                    "crossover_strategy": CrossoverType.BLOCKWISE,
                    "generations": 1,
                    "fidelity_threshold_stop": None,
                    "crossover_rate": 0.8,
                    "mutation_rate": 0.25,
                }
            ],
        },
        "test_cx.json",
        AppContainer,
    )
    runner._configure_container_for_phase(runner.config.phases[0], str(tmp_path / "obs.json"))
    evaluator = runner.container.optimization.evaluator()
    assert evaluator._decorated._decorated._max_cx == 75

    loader = TestConfigLoader(tmp_path)
    built = loader._build_experiment(
        {
            "seed": 100,
            "max_depth": 20,
            "min_depth": 4,
            "filename_target_circuit": "results/target_circuits/target_GHZ.json",
            "resume_from_checkpoint": False,
            "max_allowed_cx": 75,
            "phases": [
                {
                    "use_stepsize": False,
                    "fitness_evaluator": "cnot_penalty",
                    "use_adaptive_rates": False,
                    "use_bandit_mutation": False,
                    "parent_selection": "roulette",
                    "survivor_selection": "nsga2",
                    "use_fitness_sharing": False,
                    "crossover_strategy": "blockwise",
                    "generations": 1,
                    "fidelity_threshold_stop": None,
                    "crossover_rate": 0.8,
                    "mutation_rate": 0.25,
                }
            ],
        }
    )
    assert built.max_allowed_cx == 75


def _ref_levenshtein_2d(seq1, seq2) -> int:
    sx, sy = len(seq1) + 1, len(seq2) + 1
    m = [[0] * sy for _ in range(sx)]
    for x in range(sx):
        m[x][0] = x
    for y in range(sy):
        m[0][y] = y
    for x in range(1, sx):
        for y in range(1, sy):
            if seq1[x - 1] == seq2[y - 1]:
                m[x][y] = m[x - 1][y - 1]
            else:
                m[x][y] = min(m[x - 1][y] + 1, m[x - 1][y - 1] + 1, m[x][y - 1] + 1)
    return m[sx - 1][sy - 1]


def test_levenshtein_distance_exact_equivalence_and_key_precomputation() -> None:
    from analysis.distance_metrics import LevenshteinCircuitDistance, levenshtein_distance
    from analysis.wrappers import DistanceMetricProfilerWrapper
    from evolutionary_algorithm.population import Population
    from optimization.fitness_shaper import FitnessSharingShaper

    cases = [
        ((), ()),
        ((), ("a", "b")),
        (("a", "b"), ()),
        (("a", "b", "c"), ("a", "b", "c")),
        (("a", "b", "c"), ("a", "c")),
        (("a", "b", "a"), ("a",)),
        (("a",), ("a", "b", "a")),
        ("kitten", "sitting"),
        ("saturday", "sunday"),
        (("c1", "c2", "c3", "c4"), ("c1", "x2", "c3", "y4", "c4")),
        (tuple(range(12)), tuple(range(3, 15))),
    ]
    for s1, s2 in cases:
        assert levenshtein_distance(s1, s2) == _ref_levenshtein_2d(s1, s2)
        assert levenshtein_distance(s2, s1) == _ref_levenshtein_2d(s2, s1)

    c1 = Circuit(count_qubits=2, columns=[Column([Gate(HGate, [0], [])]), Column([Gate(CXGate, [0, 1], [])])])
    c2 = Circuit(count_qubits=2, columns=[Column([Gate(HGate, [0], [])]), Column([Gate(RXGate, [1], [0.5])])])
    c1.fitness = c1.base_fitness = 0.8
    c2.fitness = c2.base_fitness = 0.6

    wrapper = DistanceMetricProfilerWrapper(LevenshteinCircuitDistance())
    k1 = wrapper.get_key(c1)
    k2 = wrapper.get_key(c2)
    assert wrapper.calculate_from_keys(k1, k2) == pytest.approx(LevenshteinCircuitDistance.calculate(c1, c2))
    assert wrapper.calculate_from_keys(k1, k1) == 0.0

    pop = Population([c1, c2], distance_metric=wrapper)
    div = pop.calculate_structural_diversity()
    assert div == pytest.approx(LevenshteinCircuitDistance.calculate(c1, c2))

    shaper = FitnessSharingShaper(sharing_radius=0.8, alpha=1.0, distance_metric=wrapper, sample_size=2)
    shaper.shape(pop)
    assert c1.fitness is not None and c1.fitness > 0.0


def test_multiscale_statevectors_and_save_target_roundtrip(tmp_path: Path) -> None:
    from generate_benchmarks import (
        dicke_statevector,
        ghz_statevector,
        haar_statevector,
        save_target_statevector,
        w_statevector,
    )
    from quantum_circuit.circuit_factory import CircuitFactory
    from quantum_circuit.gate_factory import GateFactory

    assert math.isclose(float(np.linalg.norm(dicke_statevector(4, 2))), 1.0, rel_tol=1e-9)

    adapter = QiskitAdapter()
    factory = CircuitFactory(GateFactory(allowed_gates=None))

    for nq in (4, 5, 6):
        ghz = ghz_statevector(nq)
        assert len(ghz) == 2 ** nq
        assert math.isclose(float(np.linalg.norm(ghz)), 1.0, rel_tol=1e-9)
        assert ghz[0] == pytest.approx(1.0 / math.sqrt(2.0))
        assert ghz[-1] == pytest.approx(1.0 / math.sqrt(2.0))

        w = w_statevector(nq)
        assert len(w) == 2 ** nq
        assert math.isclose(float(np.linalg.norm(w)), 1.0, rel_tol=1e-9)
        assert sum(1 for v in w if abs(v) > 1e-12) == nq

        haar = haar_statevector(nq, seed=42 + nq)
        assert len(haar) == 2 ** nq
        assert math.isclose(float(np.linalg.norm(haar)), 1.0, rel_tol=1e-9)
        assert np.allclose(haar, haar_statevector(nq, seed=42 + nq))

        json_path = save_target_statevector(haar, nq, tmp_path / f"target_HAAR_{nq}")
        assert json_path.exists()
        assert json_path.with_suffix(".txt").exists()
        circ = factory.create_from_dict(json.loads(json_path.read_text(encoding="utf-8")))
        assert circ.count_qubits == nq
        sv = Statevector.from_instruction(adapter.from_domain(circ))
        assert state_fidelity(sv, Statevector(haar)) == pytest.approx(1.0, abs=1e-9)
