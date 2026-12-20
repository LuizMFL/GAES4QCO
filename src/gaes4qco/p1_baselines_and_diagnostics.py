from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
import json
import logging
from multiprocessing import cpu_count, get_context
from pathlib import Path
import random
from typing import Any

from build_stage7_qsp_suite import (
    ALLOWED_GATES,
    CANONICAL_ROUTING_OPT_LEVEL,
    DEFAULT_SEED,
    DEFAULT_SHOTS,
    NOISY_ROUTING_OPT_LEVELS,
    OUTPUT_DIR,
    PROJECT_ROOT,
    SUITE_TESTS_DIR,
    TARGET_SPECS,
    BackendBundle,
    TargetSpec,
    _resolve_best_circuit_path,
    _two_phase_matched_static_phases,
    build_backend_pairs,
    build_method_config_dict,
    collect_run_evaluation_tasks,
    config_filename,
    evaluate_transpiled_noisy_circuit_detailed,
    load_target_statevectors,
    transpile_with_exact_swap_count,
)
from containers import (
    ExperimentContainer,
    QuantumCircuitContainer,
    _build_simulation_backend,
)
from dependency_injector import providers
from evolutionary_algorithm import mutation
from evolutionary_algorithm.crossover import BlockwiseCrossover
from experiment.config import ExperimentConfig
from experiment.test_loader import TestConfigLoader
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit.transpiler import CouplingMap, InstructionProperties, QubitProperties
from qiskit_aer import AerSimulator
from quantum_circuit.circuit import Circuit
from quantum_circuit.gate_factory import GateFactory
from quantum_circuit.qiskit_adapter import QiskitAdapter

LOGGER = logging.getLogger(__name__)

SPARSE_AND_APPROX_JSON = OUTPUT_DIR / "sparse_and_approx_baselines.json"
RQ3_SHARED_NOISE_JSON = OUTPUT_DIR / "rq3_shared_noise_control.json"
OPERATOR_DIAGNOSTICS_JSON = OUTPUT_DIR / "operator_diagnostics_evaluation.json"

OPERATOR_DIAGNOSTICS_TESTS_DIR = PROJECT_ROOT / "tests" / "Etapa7_Operator_Diagnostics"
OPERATOR_DIAGNOSTICS_RESULTS_SUBDIR = "results/paper_natcomp/runs/operator_diagnostics"

CALIBRATION_SEEDS: tuple[int, ...] = (42, 142, 242, 342, 442)
RQ3_CIRCUIT_SEEDS: tuple[int, ...] = (100, 101, 102, 103, 104)
RQ3_METHODS: tuple[str, ...] = (
    "OnePlusOneES",
    "OnePlusOneES_COBYLA",
    "HEA_COBYLA",
    "MultiPhase_StaticGA",
    "MultiPhase_AdaptiveGA",
    "Qiskit_opt3",
)

DIAGNOSTIC_TARGETS: tuple[str, ...] = ("GHZ-4", "W-4", "Haar-4", "GHZ-5", "W-5")
DIAGNOSTIC_SEEDS: tuple[int, ...] = (100, 101, 102, 103, 104)
DIAGNOSTIC_METHODS: tuple[str, ...] = (
    "StaticGA_PlusArity",
    "StaticGA_PlusSlidingRankUCB1",
    "StaticGA_PlusArityAndSlidingRankUCB1",
    "OnePlusOneES_PlusArity",
)

LOGICAL_BASIS: list[str] = ["id", "h", "rx", "ry", "rz", "cx"]
ONE_Q_TARGET_OPS: tuple[str, ...] = ("id", "rz", "sx", "x", "reset", "delay", "measure")

# Fallback (1+1)-ES median logical CX budgets if stage7_noisy_evaluation.json is absent
DEFAULT_APPROX_LOGICAL_CX_BUDGET: dict[str, int] = {
    "GHZ-4": 3,
    "W-4": 5,
    "Dicke-4-2": 9,
    "Haar-4": 9,
    "GHZ-5": 4,
    "W-5": 12,
    "Haar-5": 12,
    "GHZ-6": 5,
    "W-6": 17,
    "Haar-6": 19,
}

# =============================================================================
# 1. Structure-Aware Sparse QSP (Gleinig & Hoefler 2021) + Top-K Approx QSP
# =============================================================================


def build_sparse_qsp_circuit(target_sv: Statevector, tol: float = 1e-10) -> QuantumCircuit:
    """
    Synthesize an exact state-preparation circuit for `target_sv` using the
    structure-aware sparse state-elimination algorithm of Gleinig & Hoefler (DAC 2021).
    Exploits computational-basis sparsity without target-specific templates.
    """
    n = int(target_sv.num_qubits)
    amps = np.asarray(target_sv.data, dtype=np.complex128)
    support: dict[int, complex] = {x: complex(amps[x]) for x in range(len(amps)) if abs(amps[x]) > tol}
    qc_inv = QuantumCircuit(n)
    if not support:
        return qc_inv

    def _apply_x(q: int) -> None:
        nonlocal support
        qc_inv.x(q)
        mask = 1 << q
        support = {x ^ mask: amp for x, amp in support.items()}

    def _apply_cx(ctrl: int, tgt: int) -> None:
        nonlocal support
        qc_inv.cx(ctrl, tgt)
        cmask = 1 << ctrl
        tmask = 1 << tgt
        support = {(x ^ tmask if (x & cmask) else x): amp for x, amp in support.items()}

    def _minimal_control_bits(x1: int, dif: int, others: list[int]) -> list[int]:
        controls: list[int] = []
        rem = others
        avail = [q for q in range(n) if q != dif]
        while rem:
            best_q = min(
                avail,
                key=lambda q: sum(1 for y in rem if ((y >> q) & 1) == ((x1 >> q) & 1)),
            )
            controls.append(best_q)
            avail.remove(best_q)
            x1_bit = (x1 >> best_q) & 1
            rem = [y for y in rem if ((y >> best_q) & 1) == x1_bit]
        return controls

    while len(support) > 1:
        keys = list(support.keys())
        for q in range(n):
            if all((x >> q) & 1 for x in keys):
                _apply_x(q)
        keys = list(support.keys())

        best_choice: tuple[tuple[int, int, int, int], int, int, int] | None = None
        for dif in range(n):
            s0 = [x for x in keys if ((x >> dif) & 1) == 0]
            s1 = [x for x in keys if ((x >> dif) & 1) == 1]
            if not s0 or not s1:
                continue

            min_hd = n + 1
            cand_pairs: list[tuple[int, int]] = []
            for x1 in s0:
                for x2 in s1:
                    hd = (x1 ^ x2).bit_count()
                    if hd < min_hd:
                        min_hd = hd
                        cand_pairs = [(x1, x2)]
                    elif hd <= min_hd + 1:
                        cand_pairs.append((x1, x2))

            cand_pairs = [p for p in cand_pairs if (p[0] ^ p[1]).bit_count() <= min_hd + 1][:32]
            for x1, x2 in cand_pairs:
                hd = (x1 ^ x2).bit_count()
                diff_mask = (x1 ^ x2) & ~(1 << dif)
                others = [
                    (x ^ diff_mask if ((x >> dif) & 1) else x)
                    for x in keys
                    if x != x1 and x != x2
                ]
                controls = _minimal_control_bits(x1, dif, others)
                d_len = len(controls)
                mc_cost = 0 if d_len == 0 else (2 if d_len == 1 else (6 if d_len == 2 else 8 * d_len))
                score = (mc_cost + (hd - 1), d_len, hd, x1.bit_count())
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, dif, x1, x2)

        assert best_choice is not None
        _, dif, x1, x2 = best_choice

        for q in range(n):
            if q != dif and ((x1 >> q) & 1) != ((x2 >> q) & 1):
                _apply_cx(dif, q)

        x2_aligned = x1 ^ (1 << dif)
        others = [x for x in support if x != x1 and x != x2_aligned]
        controls = _minimal_control_bits(x1, dif, others)

        amp_a = support[x1]
        amp_b = support[x2_aligned]
        norm = float(np.hypot(abs(amp_a), abs(amp_b)))
        u_mat = np.array(
            [
                [np.conj(amp_a) / norm, np.conj(amp_b) / norm],
                [-amp_b / norm, amp_a / norm],
            ],
            dtype=np.complex128,
        )
        u_gate = UnitaryGate(u_mat)

        if not controls:
            qc_inv.append(u_gate, [dif])
        else:
            ctrl_state = "".join(str((x1 >> q) & 1) for q in reversed(controls))
            qc_inv.append(u_gate.control(len(controls), ctrl_state=ctrl_state), controls + [dif])

        del support[x2_aligned]
        support[x1] = complex(norm, 0.0)

    (only_x, only_amp), = support.items()
    for q in range(n):
        if (only_x >> q) & 1:
            qc_inv.x(q)
    qc_inv.global_phase = -float(np.angle(only_amp))
    return qc_inv.inverse()


def build_approx_sparse_qsp_circuit(target_sv: Statevector, support_k: int) -> QuantumCircuit:
    """
    Truncate `target_sv` to its `support_k` largest-magnitude amplitudes, renormalize to
    unit l2 norm, and synthesize via `build_sparse_qsp_circuit`.
    """
    if support_k <= 0:
        raise ValueError("support_k must be positive.")
    amps = np.asarray(target_sv.data, dtype=np.complex128)
    k_eff = min(int(support_k), len(amps))
    top_idx = np.argsort(np.abs(amps))[::-1][:k_eff]
    vec = np.zeros_like(amps)
    vec[top_idx] = amps[top_idx]
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    else:
        vec[0] = 1.0
    return build_sparse_qsp_circuit(Statevector(vec))


def _load_one_plus_one_es_cx_budgets() -> dict[str, int]:
    budgets = dict(DEFAULT_APPROX_LOGICAL_CX_BUDGET)
    eval_path = OUTPUT_DIR / "stage7_noisy_evaluation.json"
    if not eval_path.exists():
        return budgets
    try:
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        by_target: dict[str, list[int]] = defaultdict(list)
        seen_runs: set[tuple[str, int]] = set()
        for rec in data.get("records", []):
            if rec.get("method") != "OnePlusOneES":
                continue
            key = (str(rec.get("target")), int(rec.get("seed", 0)))
            if key in seen_runs:
                continue
            seen_runs.add(key)
            by_target[key[0]].append(int(rec.get("cx_count", 0)))
        for t_name, cxs in by_target.items():
            if cxs:
                budgets[t_name] = max(1, round(float(np.median(cxs))))
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        pass
    return budgets


def select_approx_support_k(
    target_sv: Statevector,
    target_name: str,
    logical_cx_budget: int | None = None,
    tol: float = 1e-10,
) -> int:
    """
    Select top-K support size whose opt_level=3 logical CNOT count matches `(1+1)-ES`'s
    median logical CNOT budget without exceeding it (or full support if already below budget).
    """
    amps = np.asarray(target_sv.data, dtype=np.complex128)
    full_k = int(np.sum(np.abs(amps) > tol))
    if logical_cx_budget is None:
        logical_cx_budget = _load_one_plus_one_es_cx_budgets().get(target_name, 10)

    if full_k <= 2:
        return full_k

    # Check if exact synthesis is already within budget
    qc_full = transpile(
        build_sparse_qsp_circuit(target_sv, tol=tol),
        basis_gates=LOGICAL_BASIS,
        optimization_level=3,
        seed_transpiler=DEFAULT_SEED,
    )
    full_cx = int(qc_full.count_ops().get("cx", 0))
    if full_cx <= logical_cx_budget:
        return full_k

    best_k = 2
    for k_cand in range(2, min(full_k, 17)):
        qc_cand = transpile(
            build_approx_sparse_qsp_circuit(target_sv, support_k=k_cand),
            basis_gates=LOGICAL_BASIS,
            optimization_level=3,
            seed_transpiler=DEFAULT_SEED,
        )
        cx_cand = int(qc_cand.count_ops().get("cx", 0))
        if cx_cand <= logical_cx_budget:
            best_k = k_cand
        else:
            break
    return best_k


_SPARSE_WORKER_BUNDLES: dict[tuple[int, str], BackendBundle] | None = None
_SPARSE_WORKER_SVS: dict[str, tuple[Statevector, int]] | None = None


def _init_sparse_worker() -> None:
    global _SPARSE_WORKER_BUNDLES, _SPARSE_WORKER_SVS
    _SPARSE_WORKER_BUNDLES = build_backend_pairs()
    _SPARSE_WORKER_SVS = load_target_statevectors()


def _evaluate_sparse_approx_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    assert _SPARSE_WORKER_BUNDLES is not None
    assert _SPARSE_WORKER_SVS is not None

    target_name = str(task["target"])
    method = str(task["method"])
    seed = int(task["seed"])
    shots = int(task["shots"])
    support_k = int(task["support_k"])
    full_support_k = int(task["full_support_k"])

    target_sv, nq = _SPARSE_WORKER_SVS[target_name]
    ideal_probs = target_sv.probabilities_dict()

    if method == "Sparse_GleinigHoefler":
        qc_synth = build_sparse_qsp_circuit(target_sv)
    elif method == "Approx_SparseQSP":
        qc_synth = build_approx_sparse_qsp_circuit(target_sv, support_k=support_k)
    else:
        raise ValueError(f"Unknown sparse baseline method: {method}")

    ideal_fidelity = min(
        1.0,
        max(0.0, float(state_fidelity(Statevector.from_instruction(qc_synth), target_sv))),
    )

    rows: list[dict[str, Any]] = []
    for opt_level in NOISY_ROUTING_OPT_LEVELS:
        logical_qc = transpile(
            qc_synth,
            basis_gates=LOGICAL_BASIS,
            optimization_level=opt_level,
            seed_transpiler=seed,
        )
        logical_depth = int(logical_qc.depth())
        logical_cx_count = int(logical_qc.count_ops().get("cx", 0))

        for topo_kind in ("line", "ring"):
            bundle = _SPARSE_WORKER_BUNDLES[(nq, topo_kind)]
            transpiled, swap_count = transpile_with_exact_swap_count(
                qc_synth,
                backend=bundle.backend,
                optimization_level=opt_level,
                seed_transpiler=seed,
            )
            physical_depth = int(transpiled.depth())
            routed_cx_count = int(transpiled.count_ops().get("cx", 0))
            details = evaluate_transpiled_noisy_circuit_detailed(
                transpiled=transpiled,
                sim_backend=bundle.sim_backend,
                target_sv=target_sv,
                ideal_probs=ideal_probs,
                shots=shots,
                seed_simulator=seed,
            )
            rows.append({
                "num_qubits": nq,
                "target": target_name,
                "method": method,
                "support_k": support_k,
                "full_support_k": full_support_k,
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
                "seed": seed,
            })
    return rows


def run_sparse_and_approx_baselines(
    output_path: Path = SPARSE_AND_APPROX_JSON,
    shots: int = DEFAULT_SHOTS,
    workers: int = 3,
    target_specs: Sequence[TargetSpec] = TARGET_SPECS,
) -> dict[str, Any]:
    target_svs = load_target_statevectors(target_specs)
    es_budgets = _load_one_plus_one_es_cx_budgets()

    support_map: dict[str, dict[str, int]] = {}
    tasks: list[dict[str, Any]] = []
    for spec in target_specs:
        sv, _ = target_svs[spec.name]
        full_k = int(np.sum(np.abs(np.asarray(sv.data)) > 1e-10))
        approx_k = select_approx_support_k(sv, spec.name, logical_cx_budget=es_budgets.get(spec.name))
        support_map[spec.name] = {
            "full_support_k": full_k,
            "approx_support_k": approx_k,
            "one_plus_one_es_median_logical_cx": int(es_budgets.get(spec.name, 0)),
        }
        for seed in spec.seeds:
            tasks.append({
                "target": spec.name,
                "method": "Sparse_GleinigHoefler",
                "seed": int(seed),
                "shots": int(shots),
                "support_k": full_k,
                "full_support_k": full_k,
            })
            tasks.append({
                "target": spec.name,
                "method": "Approx_SparseQSP",
                "seed": int(seed),
                "shots": int(shots),
                "support_k": approx_k,
                "full_support_k": full_k,
            })

    records: list[dict[str, Any]] = []
    eff_workers = max(1, min(int(workers), len(tasks), cpu_count())) if tasks else 1
    if eff_workers == 1:
        _init_sparse_worker()
        for t in tasks:
            records.extend(_evaluate_sparse_approx_task(t))
    else:
        with get_context("spawn").Pool(processes=eff_workers, initializer=_init_sparse_worker) as pool:
            for chunk in pool.imap(_evaluate_sparse_approx_task, tasks):
                records.extend(chunk)

    payload = {
        "metadata": {
            "total_records": len(records),
            "methods": ["Sparse_GleinigHoefler", "Approx_SparseQSP"],
            "shots": shots,
            "backend_calibration_seed": DEFAULT_SEED,
            "optimization_levels": list(NOISY_ROUTING_OPT_LEVELS),
            "approx_support_selection": support_map,
        },
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


# =============================================================================
# 2. De-Confounded RQ3 Shared-Calibration Multi-Seed Control
# =============================================================================


def build_shared_calibration_backend_pairs(
    num_qubits: int,
    seed: int,
) -> tuple[GenericBackendV2, GenericBackendV2, AerSimulator, AerSimulator]:
    """
    Construct `(line_backend, ring_backend, line_sim, ring_sim)` where `line_backend`
    inherits 100% identical qubit T1/T2/frequency, 1q gate properties, readout properties,
    and shared linear-edge CX properties from `ring_backend`, eliminating GenericBackendV2's
    topology-dependent RNG offset.
    """
    ring_backend = GenericBackendV2(
        num_qubits=num_qubits,
        coupling_map=CouplingMap.from_ring(num_qubits),
        seed=seed,
    )
    line_backend = GenericBackendV2(
        num_qubits=num_qubits,
        coupling_map=CouplingMap.from_line(num_qubits),
        seed=seed,
    )

    ring_qprops = ring_backend.target.qubit_properties
    if ring_qprops is not None:
        line_backend.target.qubit_properties = [
            QubitProperties(t1=qp.t1, t2=qp.t2, frequency=qp.frequency)
            for qp in ring_qprops
        ]

    for op_name in ONE_Q_TARGET_OPS:
        if op_name in ring_backend.target and op_name in line_backend.target:
            for qargs, props in ring_backend.target[op_name].items():
                if props is None:
                    continue
                cloned = InstructionProperties(duration=props.duration, error=props.error)
                line_backend.target.update_instruction_properties(op_name, qargs, cloned)

    linear_edges = {(q, q + 1) for q in range(num_qubits - 1)} | {(q + 1, q) for q in range(num_qubits - 1)}
    for edge in linear_edges:
        props = ring_backend.target["cx"][edge]
        if props is not None:
            cloned = InstructionProperties(duration=props.duration, error=props.error)
            line_backend.target.update_instruction_properties("cx", edge, cloned)

    line_sim = _build_simulation_backend(line_backend, preferred_device="AUTO")
    ring_sim = _build_simulation_backend(ring_backend, preferred_device="AUTO")
    return line_backend, ring_backend, line_sim, ring_sim


def verify_shared_calibration_parity(
    line_backend: GenericBackendV2,
    ring_backend: GenericBackendV2,
) -> bool:
    nq = int(ring_backend.num_qubits)
    l_qprops = line_backend.target.qubit_properties
    r_qprops = ring_backend.target.qubit_properties
    if l_qprops is None or r_qprops is None or len(l_qprops) != nq or len(r_qprops) != nq:
        return False
    for lp, rp in zip(l_qprops, r_qprops):
        if (lp.t1, lp.t2, lp.frequency) != (rp.t1, rp.t2, rp.frequency):
            return False

    for op_name in ONE_Q_TARGET_OPS:
        if set(line_backend.target[op_name].keys()) != set(ring_backend.target[op_name].keys()):
            return False
        for qargs, r_props in ring_backend.target[op_name].items():
            l_props = line_backend.target[op_name][qargs]
            if r_props is None or l_props is None:
                return False
            if (l_props.duration, l_props.error) != (r_props.duration, r_props.error):
                return False

    expected_linear = {(q, q + 1) for q in range(nq - 1)} | {(q + 1, q) for q in range(nq - 1)}
    if set(line_backend.target["cx"].keys()) != expected_linear:
        return False
    for edge in expected_linear:
        l_cx = line_backend.target["cx"][edge]
        r_cx = ring_backend.target["cx"][edge]
        if l_cx is None or r_cx is None:
            return False
        if (l_cx.duration, l_cx.error) != (r_cx.duration, r_cx.error):
            return False

    return True


_RQ3_WORKERS_BACKENDS: dict[tuple[int, int], tuple[GenericBackendV2, GenericBackendV2, AerSimulator, AerSimulator]] | None = None
_RQ3_WORKER_SVS: dict[str, tuple[Statevector, int]] | None = None
_RQ3_WORKER_FACTORY: Any = None
_RQ3_WORKER_ADAPTER: Any = None


def _init_rq3_worker() -> None:
    global _RQ3_WORKERS_BACKENDS, _RQ3_WORKER_SVS, _RQ3_WORKER_FACTORY, _RQ3_WORKER_ADAPTER
    _RQ3_WORKERS_BACKENDS = {}
    for nq in (4, 5, 6):
        for cal_seed in CALIBRATION_SEEDS:
            _RQ3_WORKERS_BACKENDS[(nq, cal_seed)] = build_shared_calibration_backend_pairs(nq, cal_seed)
    _RQ3_WORKER_SVS = load_target_statevectors()
    qc_container = QuantumCircuitContainer()
    _RQ3_WORKER_FACTORY = qc_container.circuit_factory()
    _RQ3_WORKER_ADAPTER = qc_container.qiskit_adapter()


def _evaluate_rq3_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    assert _RQ3_WORKERS_BACKENDS is not None
    assert _RQ3_WORKER_SVS is not None
    assert _RQ3_WORKER_FACTORY is not None
    assert _RQ3_WORKER_ADAPTER is not None

    target_name = str(task["target"])
    method = str(task["method"])
    circuit_seed = int(task["circuit_seed"])
    shots = int(task["shots"])
    circuit_file = task.get("circuit_file")

    target_sv, nq = _RQ3_WORKER_SVS[target_name]
    ideal_probs = target_sv.probabilities_dict()

    if method == "Qiskit_opt3":
        qc_logic = QuantumCircuit(nq)
        qc_logic.prepare_state(target_sv.data)
        logical_qc = transpile(
            qc_logic,
            basis_gates=LOGICAL_BASIS,
            optimization_level=CANONICAL_ROUTING_OPT_LEVEL,
            seed_transpiler=circuit_seed,
        )
        logical_depth = int(logical_qc.depth())
        logical_cx_count = int(logical_qc.count_ops().get("cx", 0))
        ideal_fidelity = 1.0
    else:
        assert circuit_file is not None
        circ_data = json.loads(Path(circuit_file).read_text(encoding="utf-8"))
        dom_circ = _RQ3_WORKER_FACTORY.create_from_dict(circ_data)
        qc_logic = _RQ3_WORKER_ADAPTER.from_domain(dom_circ)
        logical_depth = int(dom_circ.depth)
        logical_cx_count = int(dom_circ.get_cx_count())
        ideal_fidelity = min(
            1.0,
            max(0.0, float(state_fidelity(Statevector.from_instruction(qc_logic), target_sv))),
        )

    rows: list[dict[str, Any]] = []
    for cal_seed in CALIBRATION_SEEDS:
        line_b, ring_b, line_sim, ring_sim = _RQ3_WORKERS_BACKENDS[(nq, cal_seed)]
        for topo_kind, backend, sim_backend in (
            ("line", line_b, line_sim),
            ("ring", ring_b, ring_sim),
        ):
            transpiled, swap_count = transpile_with_exact_swap_count(
                qc_logic,
                backend=backend,
                optimization_level=CANONICAL_ROUTING_OPT_LEVEL,
                seed_transpiler=circuit_seed,
            )
            physical_depth = int(transpiled.depth())
            routed_cx_count = int(transpiled.count_ops().get("cx", 0))
            details = evaluate_transpiled_noisy_circuit_detailed(
                transpiled=transpiled,
                sim_backend=sim_backend,
                target_sv=target_sv,
                ideal_probs=ideal_probs,
                shots=shots,
                seed_simulator=circuit_seed,
            )
            rows.append({
                "num_qubits": nq,
                "target": target_name,
                "method": method,
                "circuit_seed": circuit_seed,
                "calibration_seed": cal_seed,
                "topology": f"{topo_kind}_{nq}",
                "topology_kind": topo_kind,
                "optimization_level": CANONICAL_ROUTING_OPT_LEVEL,
                "ideal_fidelity": ideal_fidelity,
                "logical_depth": logical_depth,
                "logical_cx_count": logical_cx_count,
                "physical_depth": physical_depth,
                "routed_cx_count": routed_cx_count,
                "swap_count": swap_count,
                "tvd": details["tvd"],
                "tvd_exact": details["tvd_exact"],
                "noisy_fidelity": details["noisy_fidelity"],
                "final_layout": details["final_layout"],
                "shots": shots,
            })
    return rows


def _collect_rq3_archived_circuit_map() -> dict[tuple[str, str, int], str]:
    circuit_map: dict[tuple[str, str, int], str] = {}
    for suite_dir in (SUITE_TESTS_DIR, PROJECT_ROOT / "tests" / "Etapa7_P1_Memetic"):
        if not suite_dir.exists():
            continue
        loader = TestConfigLoader(suite_dir)
        for json_path in sorted(suite_dir.glob("*.json")):
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            meta = raw.get("metadata", {})
            method = str(meta.get("method", ""))
            target = str(meta.get("target", ""))
            seed = int(raw["seed"])
            if method not in RQ3_METHODS or seed not in RQ3_CIRCUIT_SEEDS:
                continue
            exp_cfg = loader._build_experiment(raw)
            last_cfg_path = Path(list(exp_cfg.config_file_path)[-1])
            last_res_path = Path(str(last_cfg_path).replace("_config.json", "_results.json"))
            last_summary = json.loads(last_res_path.read_text(encoding="utf-8")).get("summary", {})
            best_path = _resolve_best_circuit_path(last_cfg_path, last_summary)
            circuit_map[(method, target, seed)] = str(best_path)
    return circuit_map


def run_rq3_shared_noise_control(
    output_path: Path = RQ3_SHARED_NOISE_JSON,
    shots: int = DEFAULT_SHOTS,
    workers: int = 3,
    target_specs: Sequence[TargetSpec] = TARGET_SPECS,
) -> dict[str, Any]:
    parity_verified = True
    for nq in (4, 5, 6):
        for cal_seed in CALIBRATION_SEEDS:
            line_b, ring_b, _, _ = build_shared_calibration_backend_pairs(nq, cal_seed)
            if not verify_shared_calibration_parity(line_b, ring_b):
                parity_verified = False

    if not parity_verified:
        raise RuntimeError("Shared calibration parity verification failed between line and ring backends.")

    circuit_map = _collect_rq3_archived_circuit_map()
    tasks: list[dict[str, Any]] = []
    for spec in target_specs:
        for method in RQ3_METHODS:
            for c_seed in RQ3_CIRCUIT_SEEDS:
                circ_file = None if method == "Qiskit_opt3" else circuit_map[(method, spec.name, c_seed)]
                tasks.append({
                    "target": spec.name,
                    "method": method,
                    "circuit_seed": int(c_seed),
                    "shots": int(shots),
                    "circuit_file": circ_file,
                })

    records: list[dict[str, Any]] = []
    eff_workers = max(1, min(int(workers), len(tasks), cpu_count())) if tasks else 1
    if eff_workers == 1:
        _init_rq3_worker()
        for t in tasks:
            records.extend(_evaluate_rq3_task(t))
    else:
        with get_context("spawn").Pool(processes=eff_workers, initializer=_init_rq3_worker) as pool:
            for chunk in pool.imap(_evaluate_rq3_task, tasks):
                records.extend(chunk)

    # Summary paired differences (ring - line) across shared calibrations
    by_pair: dict[tuple[str, str, int, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        pkey = (str(rec["method"]), str(rec["target"]), int(rec["circuit_seed"]), int(rec["calibration_seed"]))
        by_pair[pkey][str(rec["topology_kind"])] = rec

    paired_deltas: list[dict[str, Any]] = []
    by_method_summary: dict[str, dict[str, Any]] = {}
    method_deltas: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for (method, target, c_seed, cal_seed), pair in sorted(by_pair.items()):
        if "line" not in pair or "ring" not in pair:
            continue
        l_rec = pair["line"]
        r_rec = pair["ring"]
        d_fid = float(r_rec["noisy_fidelity"]) - float(l_rec["noisy_fidelity"])
        d_tvd = float(r_rec["tvd"]) - float(l_rec["tvd"])
        d_swap = float(r_rec["swap_count"]) - float(l_rec["swap_count"])
        d_cx = float(r_rec["routed_cx_count"]) - float(l_rec["routed_cx_count"])
        paired_deltas.append({
            "method": method,
            "target": target,
            "circuit_seed": c_seed,
            "calibration_seed": cal_seed,
            "delta_noisy_fidelity_ring_minus_line": d_fid,
            "delta_tvd_ring_minus_line": d_tvd,
            "delta_swap_ring_minus_line": d_swap,
            "delta_routed_cx_ring_minus_line": d_cx,
        })
        method_deltas[method]["delta_fid"].append(d_fid)
        method_deltas[method]["delta_tvd"].append(d_tvd)
        method_deltas[method]["delta_swap"].append(d_swap)
        method_deltas[method]["delta_cx"].append(d_cx)

    for method, m_dict in sorted(method_deltas.items()):
        by_method_summary[method] = {
            "n_pairs": len(m_dict["delta_fid"]),
            "median_delta_noisy_fidelity": float(np.median(m_dict["delta_fid"])),
            "mean_delta_noisy_fidelity": float(np.mean(m_dict["delta_fid"])),
            "median_delta_tvd": float(np.median(m_dict["delta_tvd"])),
            "mean_delta_tvd": float(np.mean(m_dict["delta_tvd"])),
            "median_delta_swap": float(np.median(m_dict["delta_swap"])),
            "mean_delta_swap": float(np.mean(m_dict["delta_swap"])),
            "median_delta_routed_cx": float(np.median(m_dict["delta_cx"])),
        }

    payload = {
        "metadata": {
            "total_records": len(records),
            "total_paired_comparisons": len(paired_deltas),
            "calibration_seeds": list(CALIBRATION_SEEDS),
            "circuit_seeds": list(RQ3_CIRCUIT_SEEDS),
            "methods": list(RQ3_METHODS),
            "optimization_level": CANONICAL_ROUTING_OPT_LEVEL,
            "shots": shots,
            "shared_edge_property_parity_verified": parity_verified,
        },
        "summary_by_method": by_method_summary,
        "paired_deltas": paired_deltas,
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


# =============================================================================
# 3. Operator Bias, Blockwise CX Severance, Active Depth & Paired Ablation
# =============================================================================


def compute_circuit_active_depth_metrics(circuit: Circuit, adapter: QiskitAdapter) -> dict[str, int | float]:
    """
    Compute raw genome column count d(C), active non-identity column count d_eff(C),
    and Qiskit uncompiled circuit depth after stripping IGate instances.
    """
    raw_depth = int(circuit.depth)
    active_cols = sum(
        1
        for col in circuit.columns
        if any(g.gate_class.__name__ != "IGate" for g in col.get_gates())
    )
    qc_raw = adapter.from_domain(circuit)
    qc_stripped = QuantumCircuit(circuit.count_qubits)
    for inst in qc_raw.data:
        if inst.operation.name != "id":
            qc_stripped.append(inst.operation, inst.qubits, inst.clbits)
    stripped_depth = int(qc_stripped.depth())
    idle_cols = raw_depth - active_cols
    ratio = (float(active_cols) / float(raw_depth)) if raw_depth > 0 else 0.0
    return {
        "raw_depth": raw_depth,
        "active_non_identity_columns": active_cols,
        "qiskit_stripped_depth": stripped_depth,
        "idle_columns": idle_cols,
        "active_depth_ratio": ratio,
    }


def scan_active_non_identity_depths(suite_dir: Path = SUITE_TESTS_DIR) -> dict[str, Any]:
    """Scan all 660 archived core winning circuits for active non-identity depth vs raw depth."""
    tasks = collect_run_evaluation_tasks(suite_dir=suite_dir)
    qc_container = QuantumCircuitContainer()
    factory = qc_container.circuit_factory()
    adapter = qc_container.qiskit_adapter()

    per_run: list[dict[str, Any]] = []
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for task in tasks:
        circ_data = json.loads(Path(task["circuit_file"]).read_text(encoding="utf-8"))
        dom_circ = factory.create_from_dict(circ_data)
        metrics = compute_circuit_active_depth_metrics(dom_circ, adapter)
        rec: dict[str, Any] = {
            "num_qubits": int(task["num_qubits"]),
            "target": str(task["target"]),
            "method": str(task["method"]),
            "seed": int(task["seed"]),
            **metrics,
        }
        per_run.append(rec)
        by_method[str(rec["method"])].append(rec)

    method_summary: dict[str, dict[str, Any]] = {}
    for method, items in sorted(by_method.items()):
        raw_d = [float(x["raw_depth"]) for x in items]
        eff_d = [float(x["active_non_identity_columns"]) for x in items]
        str_d = [float(x["qiskit_stripped_depth"]) for x in items]
        ratios = [float(x["active_depth_ratio"]) for x in items]
        method_summary[method] = {
            "n_circuits": len(items),
            "mean_raw_depth": float(np.mean(raw_d)),
            "median_raw_depth": float(np.median(raw_d)),
            "mean_active_non_identity_columns": float(np.mean(eff_d)),
            "median_active_non_identity_columns": float(np.median(eff_d)),
            "mean_qiskit_stripped_depth": float(np.mean(str_d)),
            "median_qiskit_stripped_depth": float(np.median(str_d)),
            "mean_active_depth_ratio": float(np.mean(ratios)),
            "median_active_depth_ratio": float(np.median(ratios)),
        }

    return {
        "total_circuits_scanned": len(per_run),
        "overall": {
            "mean_raw_depth": float(np.mean([x["raw_depth"] for x in per_run])),
            "median_raw_depth": float(np.median([x["raw_depth"] for x in per_run])),
            "mean_active_non_identity_columns": float(
                np.mean([x["active_non_identity_columns"] for x in per_run])
            ),
            "median_active_non_identity_columns": float(
                np.median([x["active_non_identity_columns"] for x in per_run])
            ),
            "mean_qiskit_stripped_depth": float(np.mean([x["qiskit_stripped_depth"] for x in per_run])),
            "median_qiskit_stripped_depth": float(np.median([x["qiskit_stripped_depth"] for x in per_run])),
            "mean_active_depth_ratio": float(np.mean([x["active_depth_ratio"] for x in per_run])),
        },
        "by_method": method_summary,
    }


def measure_blockwise_cx_severance_event(
    parent_1: Circuit,
    parent_2: Circuit,
    crossover: BlockwiseCrossover,
) -> dict[str, Any]:
    """Run one BlockwiseCrossover recombination and measure exact CNOTs severed."""
    p1_cx = int(parent_1.get_cx_count())
    p2_cx = int(parent_2.get_cx_count())
    child_1, child_2 = crossover.crossover(parent_1, parent_2)
    c1_cx = int(child_1.get_cx_count())
    c2_cx = int(child_2.get_cx_count())
    parent_pair_cx = p1_cx + p2_cx
    severed_total = max(0, parent_pair_cx - (c1_cx + c2_cx))
    frac_lost = (float(severed_total) / float(parent_pair_cx)) if parent_pair_cx > 0 else 0.0
    return {
        "parent_cx_pair": parent_pair_cx,
        "child1_cx": c1_cx,
        "child2_cx": c2_cx,
        "severed_cx_total": severed_total,
        "severed_cx_per_child": float(severed_total) / 2.0,
        "fraction_cx_lost": frac_lost,
    }


def quantify_blockwise_cx_severance(
    suite_dir: Path = SUITE_TESTS_DIR,
    num_samples: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """
    Deterministically sample `num_samples` BlockwiseCrossover recombinations across archived
    entangling circuits at 4, 5, and 6 qubits and quantify severed CNOTs replaced with IGate padding.
    """
    tasks = collect_run_evaluation_tasks(suite_dir=suite_dir)
    qc_container = QuantumCircuitContainer()
    factory = qc_container.circuit_factory()

    entangling_by_nq: dict[int, list[Circuit]] = defaultdict(list)
    for task in tasks:
        circ_data = json.loads(Path(task["circuit_file"]).read_text(encoding="utf-8"))
        dom_circ = factory.create_from_dict(circ_data)
        if dom_circ.get_cx_count() > 0:
            entangling_by_nq[int(dom_circ.count_qubits)].append(dom_circ)

    rng = random.Random(seed)
    random.seed(seed)
    crossover = BlockwiseCrossover(GateFactory(ALLOWED_GATES))

    counts_per_nq = {4: num_samples // 3 + (1 if num_samples % 3 > 0 else 0),
                     5: num_samples // 3 + (1 if num_samples % 3 > 1 else 0),
                     6: num_samples // 3}

    all_events: list[dict[str, Any]] = []
    events_by_nq: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for nq in (4, 5, 6):
        pool = entangling_by_nq.get(nq, [])
        if len(pool) < 2:
            raise RuntimeError(f"Insufficient entangling circuits at {nq}q for severance scan.")
        for _ in range(counts_per_nq[nq]):
            p1, p2 = rng.sample(pool, 2)
            ev = measure_blockwise_cx_severance_event(p1, p2, crossover)
            ev["num_qubits"] = nq
            all_events.append(ev)
            events_by_nq[nq].append(ev)

    def _summarize(evs: list[dict[str, Any]]) -> dict[str, Any]:
        sev_tot = [float(e["severed_cx_total"]) for e in evs]
        sev_child = [float(e["severed_cx_per_child"]) for e in evs]
        fracs = [float(e["fraction_cx_lost"]) for e in evs]
        parent_tot = [float(e["parent_cx_pair"]) for e in evs]
        has_sev = [1.0 if e["severed_cx_total"] > 0 else 0.0 for e in evs]
        return {
            "num_events": len(evs),
            "mean_parent_cx_pair": float(np.mean(parent_tot)),
            "mean_severed_cx_total": float(np.mean(sev_tot)),
            "median_severed_cx_total": float(np.median(sev_tot)),
            "mean_severed_cx_per_child": float(np.mean(sev_child)),
            "mean_fraction_cx_lost": float(np.mean(fracs)),
            "median_fraction_cx_lost": float(np.median(fracs)),
            "events_with_severance_fraction": float(np.mean(has_sev)),
        }

    return {
        "seed": seed,
        "overall": _summarize(all_events),
        "by_num_qubits": {str(nq): _summarize(events_by_nq[nq]) for nq in (4, 5, 6)},
    }


def build_diagnostic_method_config_dict(spec: TargetSpec, method: str, seed: int) -> dict[str, Any]:
    if method not in DIAGNOSTIC_METHODS:
        raise ValueError(f"Unknown diagnostic method: {method}")

    subdir = f"{OPERATOR_DIAGNOSTICS_RESULTS_SUBDIR}/{method}"
    if method == "OnePlusOneES_PlusArity":
        cfg = build_method_config_dict(spec, "OnePlusOneES", seed, results_subdir=subdir)
        cfg["metadata"]["method"] = method
        return cfg

    phase0_budget = round(0.4 * spec.budget)
    use_bandit = method in ("StaticGA_PlusSlidingRankUCB1", "StaticGA_PlusArityAndSlidingRankUCB1")
    cfg = {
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
        "results_subdir": subdir,
        "backend_seed": DEFAULT_SEED,
        "optimizer_type": "ga",
        "population_size": 100,
        "elitism_size": 10,
        "tournament_size": 3,
        "fixed_angle_sigma": 0.5,
        "phases": _two_phase_matched_static_phases(
            phase0_budget,
            use_bandit_mutation=use_bandit,
        ),
        "metadata": {
            "target": spec.name,
            "method": method,
            "num_qubits": spec.num_qubits,
            "budget": spec.budget,
        },
    }
    return cfg


def generate_operator_diagnostics_suite(
    suite_dir: Path = OPERATOR_DIAGNOSTICS_TESTS_DIR,
) -> tuple[list[ExperimentConfig], list[str], dict[str, str]]:
    suite_dir.mkdir(parents=True, exist_ok=True)
    target_map = {spec.name: spec for spec in TARGET_SPECS}
    selected_specs = [target_map[name] for name in DIAGNOSTIC_TARGETS]

    expected_filenames: set[str] = set()
    method_by_filename: dict[str, str] = {}
    for spec in selected_specs:
        for method in DIAGNOSTIC_METHODS:
            for seed in DIAGNOSTIC_SEEDS:
                fname = config_filename(spec, method, seed)
                expected_filenames.add(fname)
                method_by_filename[fname] = method
                cfg_dict = build_diagnostic_method_config_dict(spec, method, seed)
                (suite_dir / fname).write_text(json.dumps(cfg_dict, indent=4), encoding="utf-8")

    for stale_path in suite_dir.glob("*.json"):
        if stale_path.name not in expected_filenames:
            stale_path.unlink()

    loader = TestConfigLoader(suite_dir)
    configs, filepaths = loader.load_all(update_json=True)
    expected_count = len(DIAGNOSTIC_TARGETS) * len(DIAGNOSTIC_METHODS) * len(DIAGNOSTIC_SEEDS)
    if len(configs) != expected_count:
        raise RuntimeError(f"Expected {expected_count} diagnostic configs, got {len(configs)}.")

    unique_last_paths = {list(cfg.config_file_path)[-1] for cfg in configs}
    if len(unique_last_paths) != expected_count:
        raise RuntimeError(f"Result path collision detected in diagnostics suite: {len(unique_last_paths)} != {expected_count}.")

    return configs, filepaths, method_by_filename


def _wire_diagnostic_container(runner: Any, method_name: str) -> None:
    """
    Inject ArityTransitionGateMutation and/or SlidingRankBanditMutationSelector directly into the
    per-run AppContainer instance without mutating global containers.py defaults.
    """
    ea = runner.container.evolutionary_algorithm
    factories = runner.container.circuit
    opt = runner.container.optimization
    cfg = runner.container.config

    include_arity = method_name in (
        "StaticGA_PlusArity",
        "StaticGA_PlusArityAndSlidingRankUCB1",
        "OnePlusOneES_PlusArity",
    )
    use_sliding_rank = method_name in (
        "StaticGA_PlusSlidingRankUCB1",
        "StaticGA_PlusArityAndSlidingRankUCB1",
    )

    if include_arity:
        augmented_pool = providers.List(
            providers.Factory(mutation.SwapColumnsMutation),
            providers.Factory(
                mutation.SingleGateFlipMutation,
                gate_factory=factories.gate_factory,
                use_evolutionary_strategy=cfg.evolution.stepsize,
            ),
            providers.Factory(
                mutation.ChangeDepthMutation,
                min_depth=cfg.evolution.min_depth,
                max_depth=cfg.evolution.max_depth,
                gate_factory=factories.gate_factory,
                use_evolutionary_strategy=cfg.evolution.stepsize,
            ),
            providers.Factory(
                mutation.GateParameterMutation,
                fitness_evaluator=opt.evaluator,
                c_factor=cfg.evolution.c_factor,
                use_evolutionary_strategy=cfg.evolution.stepsize,
                fixed_angle_sigma=cfg.evolution.fixed_angle_sigma,
            ),
            providers.Factory(mutation.SwapControlTargetMutation),
            providers.Factory(
                mutation.ArityTransitionGateMutation,
                gate_factory=factories.gate_factory,
                use_evolutionary_strategy=cfg.evolution.stepsize,
            ),
        )
        ea._mutation_pool.override(augmented_pool)
        ea.random_mutation_selector.override(
            providers.Factory(
                mutation.RandomMutationSelector,
                mutation_strategies=ea._mutation_pool,
                mutation_rate=cfg.evolution.mutation_rate,
            )
        )

    if use_sliding_rank:
        ea.mutation_selector.override(
            providers.Factory(
                mutation.SlidingRankBanditMutationSelector,
                mutation_strategies=ea._mutation_pool,
                mutation_rate=cfg.evolution.mutation_rate,
                fitness_evaluator=opt.evaluator,
                window_size=50,
                exploration_scale=0.5,
            )
        )


def _run_diagnostic_task(args: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
    config_dict, filepath, method_name = args
    exp_container = ExperimentContainer()
    exp_container.config.from_dict(config_dict)
    runner = exp_container.runner(test_filename=Path(filepath).name)
    _wire_diagnostic_container(runner, method_name)
    res = runner.run(position_id=1)
    res["filename"] = filepath
    res["method"] = method_name
    return res


def _evaluate_diagnostic_run_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    assert _SPARSE_WORKER_BUNDLES is not None
    assert _SPARSE_WORKER_SVS is not None

    qc_container = QuantumCircuitContainer()
    factory = qc_container.circuit_factory()
    adapter = qc_container.qiskit_adapter()

    target_name = str(task["target"])
    method = str(task["method"])
    seed = int(task["seed"])
    budget = int(task["budget"])
    shots = int(task["shots"])
    circuit_path = Path(task["circuit_file"])

    target_sv, nq = _SPARSE_WORKER_SVS[target_name]
    ideal_probs = target_sv.probabilities_dict()

    circ_data = json.loads(circuit_path.read_text(encoding="utf-8"))
    opt_circuit = factory.create_from_dict(circ_data)
    qiskit_opt = adapter.from_domain(opt_circuit)

    ideal_fidelity = min(
        1.0,
        max(0.0, float(state_fidelity(Statevector.from_instruction(qiskit_opt), target_sv))),
    )
    logical_depth = int(opt_circuit.depth)
    cx_count = int(opt_circuit.get_cx_count())
    active_metrics = compute_circuit_active_depth_metrics(opt_circuit, adapter)

    rows: list[dict[str, Any]] = []
    for topo_kind in ("line", "ring"):
        bundle = _SPARSE_WORKER_BUNDLES[(nq, topo_kind)]
        transpiled, swap_count = transpile_with_exact_swap_count(
            qiskit_opt,
            backend=bundle.backend,
            optimization_level=CANONICAL_ROUTING_OPT_LEVEL,
            seed_transpiler=seed,
        )
        physical_depth = int(transpiled.depth())
        routed_cx_count = int(transpiled.count_ops().get("cx", 0))
        details = evaluate_transpiled_noisy_circuit_detailed(
            transpiled=transpiled,
            sim_backend=bundle.sim_backend,
            target_sv=target_sv,
            ideal_probs=ideal_probs,
            shots=shots,
            seed_simulator=seed,
        )
        rows.append({
            "num_qubits": nq,
            "target": target_name,
            "method": method,
            "seed": seed,
            "topology": bundle.topology_name,
            "budget": budget,
            "ideal_fidelity": ideal_fidelity,
            "total_evaluations": int(task["total_evaluations"]),
            "final_stopping_reason": str(task["final_stopping_reason"]),
            "logical_depth": logical_depth,
            "active_non_identity_columns": int(active_metrics["active_non_identity_columns"]),
            "qiskit_stripped_depth": int(active_metrics["qiskit_stripped_depth"]),
            "cx_count": cx_count,
            "physical_depth": physical_depth,
            "routed_cx_count": routed_cx_count,
            "swap_count": swap_count,
            "tvd": details["tvd"],
            "tvd_exact": details["tvd_exact"],
            "noisy_fidelity": details["noisy_fidelity"],
            "final_layout": details["final_layout"],
            "ucb1_arm_shares": task.get("ucb1_arm_shares", {}),
            "ucb1_mean_rewards": task.get("ucb1_mean_rewards", {}),
            "operator_cx_deltas": task.get("operator_cx_deltas", {}),
            "phase_telemetry": task.get("phase_telemetry", []),
            "shots": shots,
        })
    return rows


def _extract_phase_telemetry(suite_dir: Path) -> dict[tuple[str, str, int], list[dict[str, Any]]]:
    out: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    loader = TestConfigLoader(suite_dir)
    for json_path in sorted(suite_dir.glob("*.json")):
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        meta = raw.get("metadata", {})
        method = str(meta.get("method", ""))
        target = str(meta.get("target", ""))
        seed = int(raw["seed"])
        exp_cfg = loader._build_experiment(raw)
        phase_tels: list[dict[str, Any]] = []
        for idx, cfg_path_str in enumerate(exp_cfg.config_file_path):
            res_path = Path(str(cfg_path_str).replace("_config.json", "_results.json"))
            if not res_path.exists():
                continue
            res_data = json.loads(res_path.read_text(encoding="utf-8"))
            tel = res_data.get("summary", {}).get("telemetry")
            if not isinstance(tel, dict):
                for gen_entry in reversed(res_data.get("generations", [])):
                    if isinstance(gen_entry.get("telemetry"), dict):
                        tel = gen_entry["telemetry"]
                        break
            if isinstance(tel, dict):
                phase_tels.append({
                    "phase_index": idx,
                    "ucb1_arm_shares": tel.get("ucb1_arm_shares", {}),
                    "ucb1_mean_rewards": tel.get("ucb1_mean_rewards", {}),
                    "operator_cx_deltas": tel.get("operator_cx_deltas", {}),
                    "mutation_total_applications": tel.get("mutation_total_applications", 0),
                })
        out[(method, target, seed)] = phase_tels
    return out


def run_operator_diagnostics(
    output_path: Path = OPERATOR_DIAGNOSTICS_JSON,
    suite_dir: Path = OPERATOR_DIAGNOSTICS_TESTS_DIR,
    shots: int = DEFAULT_SHOTS,
    workers: int = 3,
    severance_samples: int = 2000,
) -> dict[str, Any]:
    LOGGER.info("Scanning active non-identity depths on core 660 runs...")
    active_depth_summary = scan_active_non_identity_depths(SUITE_TESTS_DIR)

    LOGGER.info("Quantifying BlockwiseCrossover CNOT severance across %d samples...", severance_samples)
    blockwise_severance = quantify_blockwise_cx_severance(
        suite_dir=SUITE_TESTS_DIR,
        num_samples=severance_samples,
        seed=DEFAULT_SEED,
    )

    LOGGER.info("Generating and executing 100 paired operator ablation runs...")
    configs, filepaths, method_by_filename = generate_operator_diagnostics_suite(suite_dir=suite_dir)
    run_tasks = [
        (asdict(cfg), fpath, method_by_filename[Path(fpath).name])
        for cfg, fpath in zip(configs, filepaths)
    ]

    eff_workers = max(1, min(int(workers), len(run_tasks), cpu_count())) if run_tasks else 1
    if eff_workers == 1:
        for t in run_tasks:
            _run_diagnostic_task(t)
    else:
        with get_context("spawn").Pool(processes=eff_workers) as pool:
            for _ in pool.imap_unordered(_run_diagnostic_task, run_tasks):
                pass

    LOGGER.info("Evaluating noisy fidelity/TVD and collecting telemetry for diagnostic runs...")
    eval_tasks = collect_run_evaluation_tasks(suite_dir=suite_dir, shots=shots)
    phase_tel_map = _extract_phase_telemetry(suite_dir)
    for t in eval_tasks:
        key = (str(t["method"]), str(t["target"]), int(t["seed"]))
        p_tels = phase_tel_map.get(key, [])
        t["phase_telemetry"] = p_tels
        if p_tels:
            last_tel = p_tels[-1]
            t["ucb1_arm_shares"] = last_tel.get("ucb1_arm_shares", {})
            t["ucb1_mean_rewards"] = last_tel.get("ucb1_mean_rewards", {})
            t["operator_cx_deltas"] = last_tel.get("operator_cx_deltas", {})

    ablation_records: list[dict[str, Any]] = []
    if eff_workers == 1:
        _init_sparse_worker()
        for t in eval_tasks:
            ablation_records.extend(_evaluate_diagnostic_run_task(t))
    else:
        with get_context("spawn").Pool(processes=eff_workers, initializer=_init_sparse_worker) as pool:
            for chunk in pool.imap(_evaluate_diagnostic_run_task, eval_tasks):
                ablation_records.extend(chunk)

    # Summarize ablation by method (using line_n deduplicated for ideal metrics + per topo for noisy)
    by_method_summary: dict[str, dict[str, Any]] = {}
    grouped_ablation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in ablation_records:
        grouped_ablation[str(rec["method"])].append(rec)

    for method, items in sorted(grouped_ablation.items()):
        line_items = [r for r in items if str(r["topology"]).startswith("line_")]
        ring_items = [r for r in items if str(r["topology"]).startswith("ring_")]
        arm_shares_acc: dict[str, list[float]] = defaultdict(list)
        for r in line_items:
            for k, v in (r.get("ucb1_arm_shares") or {}).items():
                arm_shares_acc[str(k)].append(float(v))
        by_method_summary[method] = {
            "n_runs": len(line_items),
            "median_ideal_fidelity": float(np.median([r["ideal_fidelity"] for r in line_items])),
            "mean_ideal_fidelity": float(np.mean([r["ideal_fidelity"] for r in line_items])),
            "median_logical_cx": float(np.median([r["cx_count"] for r in line_items])),
            "median_line_noisy_fidelity": float(np.median([r["noisy_fidelity"] for r in line_items])),
            "median_ring_noisy_fidelity": float(np.median([r["noisy_fidelity"] for r in ring_items])),
            "median_ucb1_arm_shares": {
                k: float(np.median(vs)) for k, vs in sorted(arm_shares_acc.items()) if vs
            },
        }

    payload = {
        "metadata": {
            "diagnostic_targets": list(DIAGNOSTIC_TARGETS),
            "diagnostic_seeds": list(DIAGNOSTIC_SEEDS),
            "diagnostic_methods": list(DIAGNOSTIC_METHODS),
            "total_ablation_runs": len(eval_tasks),
            "total_ablation_records": len(ablation_records),
            "severance_samples": severance_samples,
            "shots": shots,
            "optimization_level": CANONICAL_ROUTING_OPT_LEVEL,
        },
        "active_depth_summary": active_depth_summary,
        "blockwise_cx_severance": blockwise_severance,
        "ablation_summary_by_method": by_method_summary,
        "ablation_records": ablation_records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PHASE_04 P1 Baselines (Sparse/Approx QSP), RQ3 Shared-Noise Control, and Operator Diagnostics."
    )
    parser.add_argument("--run-sparse", action="store_true", help="Run Sparse & Approx QSP baselines.")
    parser.add_argument("--run-rq3", action="store_true", help="Run 5-seed shared-calibration RQ3 control.")
    parser.add_argument("--run-diagnostics", action="store_true", help="Run active-depth, severance & operator ablation.")
    parser.add_argument("--run-all", action="store_true", help="Run all 3 PHASE_04 studies.")
    parser.add_argument("--workers", type=int, default=3, help="Number of worker processes.")
    parser.add_argument("--shots", type=int, default=DEFAULT_SHOTS, help="AerSimulator measurement shots.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_any = args.run_all or args.run_sparse or args.run_rq3 or args.run_diagnostics
    if not run_any:
        args.run_all = True

    if args.run_all or args.run_sparse:
        LOGGER.info("=== PHASE_04.1: Sparse_GleinigHoefler & Approx_SparseQSP ===")
        run_sparse_and_approx_baselines(shots=args.shots, workers=args.workers)

    if args.run_all or args.run_rq3:
        LOGGER.info("=== PHASE_04.2: De-Confounded RQ3 Shared-Calibration Multi-Seed Control ===")
        run_rq3_shared_noise_control(shots=args.shots, workers=args.workers)

    if args.run_all or args.run_diagnostics:
        LOGGER.info("=== PHASE_04.3: Operator Diagnostics, Severance & Paired Ablation ===")
        run_operator_diagnostics(shots=args.shots, workers=args.workers)


if __name__ == "__main__":
    main()
