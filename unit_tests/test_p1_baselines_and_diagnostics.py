from __future__ import annotations

import random

from build_stage7_qsp_suite import ALLOWED_GATES, load_target_statevectors
from evolutionary_algorithm.crossover import BlockwiseCrossover
from evolutionary_algorithm.mutation import (
    ArityTransitionGateMutation,
    GateParameterMutation,
    SlidingRankBanditMutationSelector,
    SwapColumnsMutation,
)
from evolutionary_algorithm.population import Population
from optimization.fitness import CountingFitnessEvaluator, FidelityFitnessEvaluator
from p1_baselines_and_diagnostics import (
    build_approx_sparse_qsp_circuit,
    build_shared_calibration_backend_pairs,
    build_sparse_qsp_circuit,
    compute_circuit_active_depth_metrics,
    measure_blockwise_cx_severance_event,
)
from qiskit import transpile
from qiskit.circuit.library import CXGate, HGate, IGate, RXGate, RZGate
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit_aer import AerSimulator
from quantum_circuit.circuit import Circuit
from quantum_circuit.column import Column
from quantum_circuit.gate import Gate
from quantum_circuit.gate_factory import GateFactory
from quantum_circuit.qiskit_adapter import QiskitAdapter


def _assert_valid_column_partition(circuit: Circuit) -> None:
    for col in circuit.columns:
        used_qubits: list[int] = []
        for gate in col.get_gates():
            assert len(gate.qubits) == len(set(gate.qubits))
            for q in gate.qubits:
                assert 0 <= q < circuit.count_qubits
            used_qubits.extend(gate.qubits)
        assert len(used_qubits) == len(set(used_qubits))
        assert sum(len(g.qubits) for g in col.get_gates()) <= circuit.count_qubits


def test_build_sparse_qsp_circuit_exact_fidelity_and_ghz_sparsity() -> None:
    target_svs = load_target_statevectors()
    logical_basis = ["id", "h", "rx", "ry", "rz", "cx"]

    for target_name, (target_sv, nq) in target_svs.items():
        qc = build_sparse_qsp_circuit(target_sv)
        assert qc.num_qubits == nq
        qc_basis = transpile(
            qc,
            basis_gates=logical_basis,
            optimization_level=3,
            seed_transpiler=42,
        )
        synth_sv = Statevector.from_instruction(qc_basis)
        fid = float(state_fidelity(synth_sv, target_sv))
        assert fid >= 1.0 - 1e-10, f"{target_name} fidelity={fid}"
        if target_name.startswith("GHZ-"):
            cx_count = int(qc_basis.count_ops().get("cx", 0))
            assert cx_count <= nq - 1, f"{target_name} used {cx_count} CX > {nq - 1}"


def test_build_approx_sparse_qsp_circuit_truncates_support_and_reduces_cx() -> None:
    target_svs = load_target_statevectors()
    haar4_sv, _ = target_svs["Haar-4"]
    logical_basis = ["id", "h", "rx", "ry", "rz", "cx"]

    qc_exact = transpile(
        build_sparse_qsp_circuit(haar4_sv),
        basis_gates=logical_basis,
        optimization_level=3,
        seed_transpiler=42,
    )
    qc_approx = transpile(
        build_approx_sparse_qsp_circuit(haar4_sv, support_k=4),
        basis_gates=logical_basis,
        optimization_level=3,
        seed_transpiler=42,
    )
    exact_cx = int(qc_exact.count_ops().get("cx", 0))
    approx_cx = int(qc_approx.count_ops().get("cx", 0))
    assert approx_cx < exact_cx
    fid_approx = float(state_fidelity(Statevector.from_instruction(qc_approx), haar4_sv))
    assert 0.3 < fid_approx < 1.0


def test_build_shared_calibration_backend_pairs_exact_parity() -> None:
    one_q_ops = ("id", "rz", "sx", "x", "reset", "delay", "measure")
    for nq in (4, 5):
        for seed in (42, 142):
            line_b, ring_b, line_sim, ring_sim = build_shared_calibration_backend_pairs(nq, seed)
            assert isinstance(line_sim, AerSimulator)
            assert isinstance(ring_sim, AerSimulator)

            line_edges = set(line_b.coupling_map.get_edges())
            ring_edges = set(ring_b.coupling_map.get_edges())
            expected_linear = {(q, q + 1) for q in range(nq - 1)} | {(q + 1, q) for q in range(nq - 1)}
            expected_closing = {(0, nq - 1), (nq - 1, 0)}
            assert line_edges == expected_linear
            assert ring_edges == expected_linear | expected_closing

            assert len(line_b.target.qubit_properties) == nq
            for q in range(nq):
                lp = line_b.target.qubit_properties[q]
                rp = ring_b.target.qubit_properties[q]
                assert (lp.t1, lp.t2, lp.frequency) == (rp.t1, rp.t2, rp.frequency)

            for op_name in one_q_ops:
                assert set(line_b.target[op_name].keys()) == set(ring_b.target[op_name].keys())
                for qargs, r_props in ring_b.target[op_name].items():
                    l_props = line_b.target[op_name][qargs]
                    assert (l_props.duration, l_props.error) == (r_props.duration, r_props.error)

            assert set(line_b.target["cx"].keys()) == expected_linear
            for edge in expected_linear:
                l_cx = line_b.target["cx"][edge]
                r_cx = ring_b.target["cx"][edge]
                assert (l_cx.duration, l_cx.error) == (r_cx.duration, r_cx.error)


def test_arity_transition_gate_mutation_merge_and_split_preserve_partitions() -> None:
    gf = GateFactory(ALLOWED_GATES)
    mut = ArityTransitionGateMutation(gate_factory=gf, use_evolutionary_strategy=True)

    # Single-qubit circuit cannot apply
    one_q = Circuit(count_qubits=1, columns=[Column([Gate(HGate, [0], [])])])
    assert not mut.can_apply(one_q)

    # Pure 1q circuit -> must merge two 1q gates into a CXGate
    random.seed(11)
    c_merge = Circuit(
        count_qubits=4,
        columns=[
            Column([
                Gate(HGate, [0], []),
                Gate(RXGate, [1], [0.4]),
                Gate(IGate, [2], []),
                Gate(RZGate, [3], [1.1]),
            ])
        ],
        fitness=0.5,
        base_fitness=0.5,
        fidelity=0.5,
    )
    assert mut.can_apply(c_merge)
    c_merged = mut.mutate_individual(c_merge)
    _assert_valid_column_partition(c_merged)
    assert c_merged.get_cx_count() == 1
    assert len(c_merged.columns[0].gates) == 3
    assert c_merged.fitness is None and c_merged.fidelity is None

    # Pure 2q-packed circuit -> must split a CXGate into two 1q gates
    random.seed(13)
    c_split = Circuit(
        count_qubits=4,
        columns=[
            Column([
                Gate(CXGate, [0, 2], []),
                Gate(CXGate, [1, 3], []),
            ])
        ],
        fitness=0.7,
        base_fitness=0.7,
        fidelity=0.7,
    )
    assert mut.can_apply(c_split)
    c_splitted = mut.mutate_individual(c_split)
    _assert_valid_column_partition(c_splitted)
    assert c_splitted.get_cx_count() == 1
    assert len(c_splitted.columns[0].gates) == 3
    assert c_splitted.fitness is None and c_splitted.fidelity is None


def test_sliding_rank_bandit_counting_and_starvation_resistance() -> None:
    adapter = QiskitAdapter()
    bell = Circuit(
        count_qubits=2,
        columns=[Column([Gate(HGate, [0], [])]), Column([Gate(CXGate, [0, 1], [])])],
    )
    target_sv = Statevector.from_instruction(adapter.from_domain(bell))
    counting_eval = CountingFitnessEvaluator(FidelityFitnessEvaluator(target_sv, adapter))

    class _AlwaysZeroOrDropMutation(SwapColumnsMutation):
        """Structural move that creates a suboptimal circuit (negative delta f)."""

        def mutate_individual(self, circuit: Circuit) -> Circuit:
            circuit.columns = [
                Column([Gate(IGate, [0], []), Gate(IGate, [1], [])]),
                Column([Gate(IGate, [0], []), Gate(IGate, [1], [])]),
            ]
            circuit.fitness = None
            circuit.base_fitness = None
            circuit.fidelity = None
            return circuit

    gate_mut = GateParameterMutation(counting_eval, c_factor=0.85, use_evolutionary_strategy=False, fixed_angle_sigma=0.2)
    drop_mut = _AlwaysZeroOrDropMutation()
    selector = SlidingRankBanditMutationSelector(
        mutation_strategies=[gate_mut, drop_mut],
        mutation_rate=1.0,
        fitness_evaluator=counting_eval,
        window_size=50,
        exploration_scale=0.5,
    )

    def _make_base_circ() -> Circuit:
        c = Circuit(
            count_qubits=2,
            columns=[
                Column([Gate(HGate, [0], [])]),
                Column([Gate(RXGate, [1], [0.2])]),
                Column([Gate(CXGate, [0, 1], [])]),
            ],
        )
        c.fitness, c.fidelity = counting_eval.evaluate(c)
        c.base_fitness = c.fitness
        return c

    # 1. Verify counting discipline: already-evaluated circuit + structural drop_mut => 1 eval per step
    counting_eval.reset_counts()
    eval_c = _make_base_circ()
    assert counting_eval.call_count == 1
    counting_eval.reset_counts()

    random.seed(21)
    for _ in range(120):
        out = selector.mutate(Population([eval_c]))
        assert out.get_individuals()[0].fitness is not None

    # Every mutation step did exactly 1 post-mutation evaluation (no uncounted evals, no redundant pre-eval)
    assert counting_eval.call_count == 120
    tel = selector.get_telemetry()
    assert tel["total_applications"] == 120
    for name, share in tel["arm_shares"].items():
        assert share > 0.0, f"Arm {name} starved to 0.0: {tel}"
    assert tel["arm_counts"]["_AlwaysZeroOrDropMutation"] >= 2


def test_active_depth_and_blockwise_cx_severance_metrics() -> None:
    adapter = QiskitAdapter()
    gf = GateFactory(ALLOWED_GATES)
    c1 = Circuit(
        count_qubits=4,
        columns=[
            Column([Gate(HGate, [0], []), Gate(IGate, [1], []), Gate(IGate, [2], []), Gate(IGate, [3], [])]),
            Column([Gate(IGate, [0], []), Gate(IGate, [1], []), Gate(IGate, [2], []), Gate(IGate, [3], [])]),
            Column([Gate(CXGate, [0, 3], []), Gate(IGate, [1], []), Gate(IGate, [2], [])]),
        ],
    )
    metrics = compute_circuit_active_depth_metrics(c1, adapter)
    assert metrics["raw_depth"] == 3
    assert metrics["active_non_identity_columns"] == 2
    assert metrics["qiskit_stripped_depth"] == 2

    c2 = Circuit(
        count_qubits=4,
        columns=[
            Column([Gate(CXGate, [0, 1], []), Gate(CXGate, [2, 3], [])]),
            Column([Gate(IGate, [0], []), Gate(IGate, [1], []), Gate(IGate, [2], []), Gate(IGate, [3], [])]),
        ],
    )
    random.seed(5)
    sev = measure_blockwise_cx_severance_event(c1, c2, BlockwiseCrossover(gf))
    assert sev["parent_cx_pair"] == 3
    assert sev["severed_cx_total"] == (3 - (sev["child1_cx"] + sev["child2_cx"]))
    assert sev["severed_cx_total"] >= 0
