from __future__ import annotations

import json
import subprocess
import tarfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import build_stage7_qsp_suite as suite
import containers
import experiment.test_loader as test_loader_mod
import numpy as np
import pytest
import verify_circuit_error
from experiment.runner import circuits_folder_path
from generate_benchmarks import evaluate_qiskit_deterministic_baselines
from optimization.baselines import FixedAnsatzVQEBaseline
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CXGate, HGate
from qiskit.quantum_info import DensityMatrix, Statevector, state_fidelity
from qiskit.transpiler import StagedPassManager
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from quantum_circuit.circuit import Circuit
from quantum_circuit.column import Column
from quantum_circuit.executor import QiskitExecutor
from quantum_circuit.gate import Gate
from quantum_circuit.qiskit_adapter import QiskitAdapter
from shared.exceptions import QuantumExecutionError


def _bell_circuit() -> Circuit:
    return Circuit(
        count_qubits=2,
        columns=[Column([Gate(HGate, [0], [])]), Column([Gate(CXGate, [0, 1], [])])],
    )


def _ghz4_circuit(minus_phase: bool = False) -> QuantumCircuit:
    qc = QuantumCircuit(4)
    if minus_phase:
        qc.x(0)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(2, 3)
    return qc


def _k4_nonplanar_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    for q in range(4):
        qc.h(q)
    for i in range(4):
        for j in range(i + 1, 4):
            qc.cx(i, j)
            qc.ry(0.3 * (i + j + 1), j)
    return qc


def test_qiskit_executor_deterministic_seed_simulator() -> None:
    adapter = QiskitAdapter()
    backend = containers._build_generic_backend(num_qubits=2, coupling_map_type="line", seed=42)
    sim = containers._build_simulation_backend(backend, preferred_device="CPU")
    executor = QiskitExecutor(adapter=adapter, backend=sim, default_seed_simulator=42, seed_transpiler=42)

    circ = _bell_circuit()
    counts_a = executor.execute(circ, shots=256, measure=True, verbose=False, seed_simulator=77)
    counts_b = executor.execute(circ, shots=256, measure=True, verbose=False, seed_simulator=77)
    assert counts_a == counts_b
    assert sum(counts_a.values()) == 256


def test_qiskit_executor_wraps_errors_in_quantum_execution_error() -> None:
    adapter = QiskitAdapter()
    backend = containers._build_generic_backend(num_qubits=2, seed=42)
    executor = QiskitExecutor(adapter=adapter, backend=backend)

    with (
        patch.object(backend, "run", side_effect=RuntimeError("simulated backend crash")),
        pytest.raises(QuantumExecutionError, match="simulated backend crash"),
    ):
        executor.execute(_bell_circuit(), shots=64, measure=True, verbose=False)


def test_simulation_backend_gpu_to_cpu_fallback() -> None:
    backend = containers._build_generic_backend(num_qubits=2, coupling_map_type="ring", seed=42)

    with patch.object(AerSimulator, "available_devices", return_value=("CPU",)):
        sim = containers._build_simulation_backend(backend, preferred_device="GPU")
    assert isinstance(sim, AerSimulator)
    assert sim.options.device == "CPU"


def test_verify_circuit_error_cache_composite_key_prevents_collision(tmp_path: Path) -> None:
    target_path = tmp_path / "target.json"
    bell_dict = _bell_circuit().to_dict()
    target_path.write_text(json.dumps(bell_dict), encoding="utf-8")

    circ_dir_a = tmp_path / "test_a_circuits"
    circ_dir_b = tmp_path / "test_b_circuits"
    circ_dir_a.mkdir()
    circ_dir_b.mkdir()
    shared_name = "rank_000_fit_1.0000_fid_1.0000_depth_2.json"
    (circ_dir_a / shared_name).write_text(json.dumps(bell_dict), encoding="utf-8")
    (circ_dir_b / shared_name).write_text(json.dumps(bell_dict), encoding="utf-8")

    existing_data = {
        "target_error": 0.01,
        "target_logical_depth": 2,
        "target_physical_depth": 2,
        "optimized_circuits": [
            {
                "test_name": "test_a",
                "filename": shared_name,
                "error_rate": 0.0123,
                "logical_depth": 2,
                "physical_depth": 2,
                "fidelity_approx": 1.0,
            }
        ],
    }

    payload = {
        "target_key": "target.json",
        "target_path": target_path,
        "associated_tests": [
            {"test_name": "test_a", "circuits_dir": str(circ_dir_a)},
            {"test_name": "test_b", "circuits_dir": str(circ_dir_b)},
        ],
        "position": 1,
        "existing_data": existing_data,
    }

    report = verify_circuit_error.process_target(payload)
    by_test = {entry["test_name"]: entry for entry in report["optimized_circuits"]}
    assert set(by_test.keys()) == {"test_a", "test_b"}
    assert by_test["test_a"]["error_rate"] == pytest.approx(0.0123)
    assert by_test["test_b"]["error_rate"] != pytest.approx(0.0123)


def test_qiskit_deterministic_baselines_opt_levels() -> None:
    adapter = QiskitAdapter()
    target_sv = Statevector.from_instruction(adapter.from_domain(_bell_circuit()))
    backend = containers._build_generic_backend(num_qubits=2, coupling_map_type="line", seed=42)

    baselines = evaluate_qiskit_deterministic_baselines(target_sv, backend, shots=512, seed=42)
    assert [b["optimization_level"] for b in baselines] == [0, 1, 2, 3]
    for entry in baselines:
        assert 0.0 <= entry["error_rate"] <= 1.0
        assert entry["physical_depth"] >= 0
        assert entry["cx_count"] >= 0


def test_transpile_with_exact_swap_count_callback_invariance_and_o0_to_o3_agreement() -> None:
    assert not hasattr(suite, "compute_swap_count")

    target_svs = suite.load_target_statevectors()
    haar4_sv, _ = target_svs["Haar-4"]
    qc_stateprep = QuantumCircuit(4)
    qc_stateprep.prepare_state(haar4_sv.data)

    test_circuits = {
        "k4_nonplanar": _k4_nonplanar_circuit(),
        "haar4_stateprep": qc_stateprep,
        "ghz4_linear": _ghz4_circuit(minus_phase=False),
    }

    for topo_kind in ("line", "ring"):
        backend = containers._build_generic_backend(num_qubits=4, coupling_map_type=topo_kind, seed=42)
        for cname, qc in test_circuits.items():
            for opt_level in (0, 1, 2, 3):
                seed = 100 + opt_level
                t_cb, swap_count = suite.transpile_with_exact_swap_count(
                    qc,
                    backend=backend,
                    optimization_level=opt_level,
                    seed_transpiler=seed,
                )
                t_ref = transpile(
                    qc,
                    backend=backend,
                    optimization_level=opt_level,
                    seed_transpiler=seed,
                )
                assert t_ref == t_cb, f"Callback altered transpiled circuit on {cname} ({topo_kind}, O{opt_level})"

                pm = generate_preset_pass_manager(
                    optimization_level=opt_level,
                    backend=backend,
                    seed_transpiler=seed,
                )
                routed_only_pm = StagedPassManager(
                    stages=["init", "layout", "routing"],
                    init=pm.init,
                    layout=pm.layout,
                    routing=pm.routing,
                )
                routed_qc = routed_only_pm.run(qc)
                expected_swaps = int(routed_qc.count_ops().get("swap", 0))
                assert swap_count == expected_swaps, (
                    f"SWAP mismatch on {cname} ({topo_kind}, O{opt_level}): {swap_count} != {expected_swaps}"
                )

                if cname == "ghz4_linear" and topo_kind == "line":
                    assert swap_count == 0
                if cname == "k4_nonplanar" and topo_kind == "line":
                    assert swap_count >= 3


def test_evaluate_transpiled_noisy_circuit_phase_sensitive_ghz4_plus_vs_minus() -> None:
    backend = containers._build_generic_backend(num_qubits=4, coupling_map_type="line", seed=42)
    sim_backend = containers._build_simulation_backend(backend, preferred_device="CPU")

    qc_plus = _ghz4_circuit(minus_phase=False)
    qc_minus = _ghz4_circuit(minus_phase=True)
    sv_plus = Statevector.from_instruction(qc_plus)
    sv_minus = Statevector.from_instruction(qc_minus)
    assert state_fidelity(sv_plus, sv_minus) == pytest.approx(0.0, abs=1e-12)

    ideal_probs = sv_plus.probabilities_dict()
    shots = 8192
    seed = 104

    t_plus, swaps_plus = suite.transpile_with_exact_swap_count(
        qc_plus, backend=backend, optimization_level=3, seed_transpiler=seed
    )
    t_minus, swaps_minus = suite.transpile_with_exact_swap_count(
        qc_minus, backend=backend, optimization_level=3, seed_transpiler=seed
    )
    assert swaps_plus == 0
    assert swaps_minus == 0

    noisy_fid_plus, tvd_plus, counts_plus = suite.evaluate_transpiled_noisy_circuit(
        transpiled=t_plus,
        sim_backend=sim_backend,
        target_sv=sv_plus,
        ideal_probs=ideal_probs,
        shots=shots,
        seed_simulator=seed,
    )
    noisy_fid_minus, tvd_minus, _ = suite.evaluate_transpiled_noisy_circuit(
        transpiled=t_minus,
        sim_backend=sim_backend,
        target_sv=sv_plus,
        ideal_probs=ideal_probs,
        shots=shots,
        seed_simulator=seed,
    )

    # Pre-readout density-matrix fidelity preserves off-diagonal quantum coherence (> 0.85, not 0.5 mixture)
    # and strictly rejects orthogonal relative phase |GHZ_4-> (< 0.05), whereas Z-basis TVD is phase-blind (< 0.05).
    assert 0.85 < noisy_fid_plus <= 1.0
    assert 0.0 <= noisy_fid_minus < 0.05
    assert tvd_plus < 0.05
    assert tvd_minus < 0.05

    # Verify save_density_matrix before measure_all preserves exact shot-sampling RNG stream
    qc_standalone = t_plus.copy()
    qc_standalone.measure_all()
    standalone_counts = sim_backend.run(qc_standalone, shots=shots, seed_simulator=seed).result().get_counts(qc_standalone)
    assert counts_plus == {str(k): int(v) for k, v in standalone_counts.items()}


def test_seeded_qiskit_baselines_and_dual_opt_stage7_noisy_evaluation(tmp_path: Path) -> None:
    expected_full_rows = sum(len(s.seeds) for s in suite.TARGET_SPECS) * 4 * 2
    assert expected_full_rows == 1056

    ghz4_spec = next(s for s in suite.TARGET_SPECS if s.name == "GHZ-4")
    bundles = suite.build_backend_pairs()
    target_svs = suite.load_target_statevectors()

    qiskit_out = tmp_path / "qiskit_baselines.json"
    q_rows = suite.run_qiskit_deterministic_baselines(
        backend_bundles=bundles,
        target_svs=target_svs,
        output_path=qiskit_out,
        shots=1024,
        seeds_override=(100, 101),
        target_specs=(ghz4_spec,),
        workers=1,
    )
    assert len(q_rows) == 16  # 1 target * 2 seeds * 4 opt_levels * 2 topologies
    assert {r["seed"] for r in q_rows} == {100, 101}
    for row in q_rows:
        assert 0.0 <= float(row["noisy_fidelity"]) <= 1.0
        assert 0.0 <= float(row["tvd"]) <= 1.0

    # Build a synthetic completed 1-run suite in tmp_path to exercise dual O0/O3 evaluate_stage7_noisy
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    runs_rel = str(tmp_path / "runs")
    cfg_dict = suite.build_method_config_dict(ghz4_spec, "OnePlusOneES", 107, results_subdir=runs_rel)
    cfg_path = suite_dir / suite.config_filename(ghz4_spec, "OnePlusOneES", 107)
    cfg_path.write_text(json.dumps(cfg_dict, indent=4), encoding="utf-8")

    loader = test_loader_mod.TestConfigLoader(suite_dir)
    configs, _ = loader.load_all(update_json=True)
    last_cfg_path = Path(list(configs[0].config_file_path)[-1])
    last_cfg_path.parent.mkdir(parents=True, exist_ok=True)

    target_circ_raw = json.loads((suite.PROJECT_ROOT / ghz4_spec.target_relpath).read_text(encoding="utf-8"))
    circ_dir = circuits_folder_path(last_cfg_path)
    circ_dir.mkdir(parents=True, exist_ok=True)
    best_fname = "rank_000_fit_0.9900_fid_1.0000_depth_4.json"
    (circ_dir / best_fname).write_text(json.dumps(target_circ_raw, indent=4), encoding="utf-8")

    res_path = Path(str(last_cfg_path).replace("_config.json", "_results.json"))
    res_path.write_text(
        json.dumps(
            {
                "generations": [{"generation": 0, "best_fitness": 0.99, "best_fidelity": 1.0, "best_depth": 4}],
                "summary": {
                    "phase_duration_seconds": 1.0,
                    "total_generations_executed": 1,
                    "total_fitness_evaluations": 20000,
                    "stopping_reason": "max_evaluations_reached",
                    "best_circuit_filename": best_fname,
                },
            },
            indent=4,
        ),
        encoding="utf-8",
    )

    noisy_out = tmp_path / "stage7_noisy.json"
    noisy_rows = suite.evaluate_stage7_noisy(
        suite_dir=suite_dir,
        output_path=noisy_out,
        workers=1,
        shots=1024,
    )
    saved = json.loads(noisy_out.read_text(encoding="utf-8"))
    assert saved["metadata"]["routing_optimization_levels"] == [0, 3]
    assert saved["metadata"]["canonical_optimization_level"] == 3
    assert len(noisy_rows) == 2  # line_4 and ring_4
    for r in noisy_rows:
        assert r["seed"] == 107
        assert r["physical_depth"] == r["physical_depth_opt3"]
        assert r["routed_cx_count"] == r["routed_cx_count_opt3"]
        assert r["swap_count"] == r["swap_count_opt3"]
        assert r["tvd"] == pytest.approx(r["tvd_opt3"])
        assert r["noisy_fidelity"] == pytest.approx(r["noisy_fidelity_opt3"])
        assert 0.0 <= float(r["noisy_fidelity_opt0"]) <= 1.0
        assert 0.0 <= float(r["noisy_fidelity_opt3"]) <= 1.0


def test_rq2_controls_deconfounded_configs_and_stages_1_to_6_schema(tmp_path: Path) -> None:
    assert suite.METHODS == (
        "MultiPhase_AdaptiveGA",
        "MultiPhase_StaticGA",
        "SinglePhase_CoupledGA",
        "OnePlusOneES",
        "RandomSearch",
    )
    assert len(suite.RQ2_CONTROL_METHODS) == 8

    ghz4_spec = next(s for s in suite.TARGET_SPECS if s.name == "GHZ-4")
    core_static = suite.build_method_config_dict(ghz4_spec, "MultiPhase_StaticGA", 100)
    assert core_static["elitism_size"] == 2
    assert "fixed_angle_sigma" not in core_static
    assert core_static["results_subdir"] == "results/paper_natcomp/runs"

    rq2_dir = tmp_path / "rq2_tests"
    rq2_spec_1seed = suite.TargetSpec(
        ghz4_spec.name,
        ghz4_spec.num_qubits,
        ghz4_spec.target_relpath,
        (100,),
        ghz4_spec.budget,
        ghz4_spec.min_depth,
        ghz4_spec.target_depth,
        ghz4_spec.max_depth,
        ghz4_spec.max_allowed_cx,
    )
    configs, _ = suite._generate_suite_for_methods(
        methods=suite.RQ2_CONTROL_METHODS,
        suite_dir=rq2_dir,
        results_subdir=suite.RQ2_RESULTS_SUBDIR,
        target_specs=(rq2_spec_1seed,),
    )
    assert len(configs) == 8
    by_method = {
        json.loads((rq2_dir / suite.config_filename(rq2_spec_1seed, m, 100)).read_text(encoding="utf-8"))["metadata"]["method"]:
        json.loads((rq2_dir / suite.config_filename(rq2_spec_1seed, m, 100)).read_text(encoding="utf-8"))
        for m in suite.RQ2_CONTROL_METHODS
    }
    assert by_method["StaticGA_Matched"]["elitism_size"] == 10
    assert by_method["StaticGA_Matched"]["fixed_angle_sigma"] == pytest.approx(0.5)
    assert by_method["StaticGA_Matched"]["results_subdir"] == "results/paper_natcomp/runs/rq2"
    assert by_method["SinglePhase_Static_Matched"]["phases"][0]["crossover_strategy"] == "blockwise"
    assert by_method["MutationOnlyGA_P100"]["phases"][0]["crossover_rate"] == pytest.approx(0.0)
    assert by_method["MuPlusLambdaES_P10"]["population_size"] == 10
    assert by_method["MuPlusLambdaES_P10"]["elitism_size"] == 2

    s16_out = tmp_path / "stages_1_to_6_audit.json"
    s16 = suite.consolidate_stages_1_to_6(output_path=s16_out)
    assert s16["metadata"]["total_configs"] == 228
    assert s16["metadata"]["min_evaluations"] == 133509
    assert s16["metadata"]["max_evaluations"] == 251000

    stage1_key = next(k for k in s16["stages"] if k.startswith("Etapa1"))
    stage1_runs = s16["stages"][stage1_key]["runs"]
    assert Counter(r["first_phase_survivor_selection"] for r in stage1_runs) == {
        "NSGA2": 24,
        "TOURNAMENT": 24,
        "ROULETTE": 24,
    }
    for ph in stage1_runs[0]["phase_summaries"]:
        assert {"parent_selection", "survivor_selection", "crossover_strategy"} <= set(ph.keys())


def test_package_artifacts_reproducible_tarball_and_sha256sums(tmp_path: Path) -> None:
    out_dir = tmp_path / "results" / "paper_natcomp"
    out_dir.mkdir(parents=True)
    (out_dir / "stage7_noisy_evaluation.json").write_text('{"records": []}\n', encoding="utf-8")
    (out_dir / "statistical_summary.csv").write_text("metric,median\ntvd,0.1\n", encoding="utf-8")
    (out_dir / "latex_tables.tex").write_text("% tables\n", encoding="utf-8")
    (out_dir / "stage7_execution.log").write_text("ignored log\n", encoding="utf-8")

    ghz4_spec = next(s for s in suite.TARGET_SPECS if s.name == "GHZ-4")
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    runs_subdir = str(out_dir / "runs")
    cfg_dict = suite.build_method_config_dict(ghz4_spec, "OnePlusOneES", 100, results_subdir=runs_subdir)
    (suite_dir / suite.config_filename(ghz4_spec, "OnePlusOneES", 100)).write_text(
        json.dumps(cfg_dict, indent=4), encoding="utf-8"
    )
    loader = test_loader_mod.TestConfigLoader(suite_dir)
    configs, _ = loader.load_all(update_json=True)
    last_cfg_path = Path(list(configs[0].config_file_path)[-1])
    circ_dir = circuits_folder_path(last_cfg_path)
    circ_dir.mkdir(parents=True, exist_ok=True)
    best_name = "rank_000_fit_0.9900_fid_1.0000_depth_4.json"
    (circ_dir / best_name).write_text('{"count_qubits": 4, "columns": []}\n', encoding="utf-8")
    Path(str(last_cfg_path).replace("_config.json", "_results.json")).write_text(
        json.dumps({"summary": {"best_circuit_filename": best_name}}, indent=4),
        encoding="utf-8",
    )

    manifest_1 = suite.package_artifacts(output_dir=out_dir, suite_dirs=(suite_dir,), project_root=tmp_path)
    tar_bytes_1 = (out_dir / "best_circuits.tar.gz").read_bytes()
    manifest_2 = suite.package_artifacts(output_dir=out_dir, suite_dirs=(suite_dir,), project_root=tmp_path)
    tar_bytes_2 = (out_dir / "best_circuits.tar.gz").read_bytes()

    assert manifest_1["winning_circuits_archived"] == 1
    assert tar_bytes_1 == tar_bytes_2
    assert manifest_2["checksum_entries"] == 5  # .zenodo.json, best_circuits.tar.gz, .json, .csv, .tex (no .log)

    with tarfile.open(out_dir / "best_circuits.tar.gz", "r:gz") as tf:
        names = tf.getnames()
        assert len(names) == 1
        assert names[0].endswith(best_name)

    zenodo_meta = json.loads((out_dir / ".zenodo.json").read_text(encoding="utf-8"))
    assert zenodo_meta["upload_type"] == "dataset"
    assert len(zenodo_meta["creators"]) == 2

    proc = subprocess.run(
        ["sha256sum", "-c", "results/paper_natcomp/SHA256SUMS.txt"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_p1_analytic_canonical_circuits_exact_fidelity_and_zero_swaps(tmp_path: Path) -> None:
    from qiskit.quantum_info import Statevector, state_fidelity

    target_svs = suite.load_target_statevectors()
    bundles = suite.build_backend_pairs()

    for target_name in suite.ANALYTIC_CANONICAL_TARGETS:
        qc_canon = suite.build_analytic_canonical_circuit(target_name)
        target_sv, nq = target_svs[target_name]
        ideal_fid = float(state_fidelity(Statevector.from_instruction(qc_canon), target_sv))
        assert ideal_fid >= 1.0 - 1e-12, f"{target_name} ideal_fidelity={ideal_fid}"

        for opt_level in (0, 3):
            for topo_kind in ("line", "ring"):
                bundle = bundles[(nq, topo_kind)]
                _, swap_count = suite.transpile_with_exact_swap_count(
                    qc_canon,
                    backend=bundle.backend,
                    optimization_level=opt_level,
                    seed_transpiler=100,
                )
                assert swap_count == 0, f"{target_name} {topo_kind}_{nq} opt={opt_level} swaps={swap_count}"

    with pytest.raises(ValueError):
        suite.build_analytic_canonical_circuit("Haar-4")

    ghz4_spec = next(s for s in suite.TARGET_SPECS if s.name == "GHZ-4")
    w4_spec = next(s for s in suite.TARGET_SPECS if s.name == "W-4")
    dicke_spec = next(s for s in suite.TARGET_SPECS if s.name == "Dicke-4-2")
    canon_out = tmp_path / "analytic_canonical_baselines.json"
    canon_rows = suite.run_analytic_canonical_baselines(
        backend_bundles=bundles,
        target_svs=target_svs,
        output_path=canon_out,
        shots=1024,
        seeds_override=(100,),
        target_specs=(ghz4_spec, w4_spec, dicke_spec),
        workers=1,
    )
    assert len(canon_rows) == 12  # 3 targets * 1 seed * 2 opt_levels * 2 topologies
    assert {r["optimization_level"] for r in canon_rows} == {0, 3}
    for row in canon_rows:
        assert row["method"] == "Analytic_Canonical"
        assert row["ideal_fidelity"] >= 1.0 - 1e-12
        assert row["swap_count"] == 0
        assert 0.0 <= row["noisy_fidelity"] <= 1.0
        assert 0.0 <= row["tvd"] <= 1.0


def test_p1_memetic_configs_and_5seed_haar_panel_generation(tmp_path: Path) -> None:
    import generate_benchmarks as gb
    from qiskit.quantum_info import Statevector, state_fidelity

    assert suite.P1_MEMETIC_METHODS == ("OnePlusOneES_COBYLA", "HEA_COBYLA")
    assert "StaticGA_COBYLA" not in suite.ALL_SUITE_METHODS

    ghz4_spec = next(s for s in suite.TARGET_SPECS if s.name == "GHZ-4")
    one_seed_spec = suite.TargetSpec(
        ghz4_spec.name,
        ghz4_spec.num_qubits,
        ghz4_spec.target_relpath,
        (100,),
        ghz4_spec.budget,
        ghz4_spec.min_depth,
        ghz4_spec.target_depth,
        ghz4_spec.max_depth,
        ghz4_spec.max_allowed_cx,
    )
    mem_dir = tmp_path / "memetic_tests"
    mem_cfgs, _ = suite.generate_p1_memetic_suite(
        suite_dir=mem_dir,
        target_specs=(one_seed_spec,),
    )
    assert len(mem_cfgs) == 2
    assert {c.optimizer_type for c in mem_cfgs} == {"one_plus_one_es_cobyla", "hea_cobyla"}
    assert all(c.results_subdir == "results/paper_natcomp/runs/p1_memetic" for c in mem_cfgs)

    # 5-seed Haar target generation across 4q, 5q, 6q
    targets_dir = tmp_path / "targets"
    created = gb.generate_haar_panel_targets(out_dir=targets_dir)
    assert len(created) == 15

    # Verify s0 matches legacy Haar seeds (46/47/48) and all 5 states per scale are distinct
    for nq, expected_seeds in ((4, (46, 146, 246, 346, 446)), (5, (47, 147, 247, 347, 447)), (6, (48, 148, 248, 348, 448))):
        svs: list[Statevector] = []
        for idx, state_seed in enumerate(expected_seeds):
            target_json = targets_dir / f"target_HAAR_{nq}_s{idx}.json"
            assert target_json.exists()
            sv_loaded, _ = test_loader_mod.TestConfigLoader._load_target_from_file(target_json)
            sv_ref = Statevector(gb.haar_statevector(nq, seed=state_seed))
            assert state_fidelity(sv_loaded, sv_ref) >= 1.0 - 1e-12
            svs.append(sv_loaded)
        for i in range(len(svs)):
            for j in range(i + 1, len(svs)):
                assert state_fidelity(svs[i], svs[j]) < 0.9

    # Verify Tier 1 (6 methods) and Tier 2 (4 methods) config generation pointing to runs/p1_haar
    haar_specs = suite.build_haar_panel_specs(targets_dir=targets_dir)
    assert len(haar_specs) == 15
    t1_dir = tmp_path / "haar_t1"
    t1_cfgs, _ = suite.generate_haar_panel_suite(
        tier=1,
        suite_dir=t1_dir,
        targets_dir=targets_dir,
        target_specs_override=haar_specs,
    )
    assert len(t1_cfgs) == 15 * 5 * 6  # 450 configs
    assert all(c.results_subdir == "results/paper_natcomp/runs/p1_haar" for c in t1_cfgs)

    t2_dir = tmp_path / "haar_t2"
    t2_cfgs, _ = suite.generate_haar_panel_suite(
        tier=2,
        suite_dir=t2_dir,
        targets_dir=targets_dir,
        target_specs_override=haar_specs,
    )
    assert len(t2_cfgs) == 15 * 5 * 4  # 300 configs
    assert all(c.results_subdir == "results/paper_natcomp/runs/p1_haar" for c in t2_cfgs)


def test_align_density_matrix_non_involution_3cycle_exact_oracle() -> None:
    """Verify exact little-endian wire permutation inversion on a non-involution 3-cycle [1, 2, 0]."""
    qc_logical = QuantumCircuit(3)
    qc_logical.ry(0.37, 0)
    qc_logical.rx(1.13, 1)
    qc_logical.ry(0.71, 2)
    qc_logical.rz(2.41, 2)
    qc_logical.cx(0, 1)
    sv_logical = Statevector.from_instruction(qc_logical)

    # Independent physical oracle: map logical qubit i -> physical wire final_layout[i]
    final_layout = [1, 2, 0]
    qc_phys = QuantumCircuit(3)
    qc_phys.ry(0.37, final_layout[0])
    qc_phys.rx(1.13, final_layout[1])
    qc_phys.ry(0.71, final_layout[2])
    qc_phys.rz(2.41, final_layout[2])
    qc_phys.cx(final_layout[0], final_layout[1])
    rho_phys = DensityMatrix.from_instruction(qc_phys)

    # Unaligned and wrongly-inverted 3-cycle ([2, 0, 1]) must both fail
    assert float(state_fidelity(sv_logical, rho_phys)) < 0.85
    wrong_aligned = suite.align_density_matrix_to_logical_wires(rho_phys, [2, 0, 1])
    assert float(state_fidelity(sv_logical, wrong_aligned)) < 0.85

    # Exact layout alignment must recover F=1.0 and TVD_exact=0.0 to machine precision
    rho_aligned = suite.align_density_matrix_to_logical_wires(rho_phys, final_layout)
    assert float(state_fidelity(sv_logical, rho_aligned)) == pytest.approx(1.0, abs=1e-12)
    assert suite.compute_exact_tvd_from_density_matrix(sv_logical, rho_aligned) == pytest.approx(0.0, abs=1e-12)
    assert suite.extract_final_logical_to_physical_layout(qc_logical) == [0, 1, 2]


def test_noiseless_transpiled_haar4_5_6_layout_alignment_exact_fidelity() -> None:
    """Transpiled Qiskit prepare_state for Haar-4/5/6 on line/ring must recover F=1.0 after layout alignment."""
    target_svs = suite.load_target_statevectors()
    bundles = suite.build_backend_pairs()
    non_trivial_seen = 0

    for target_name in ("Haar-4", "Haar-5", "Haar-6"):
        haar_sv, nq = target_svs[target_name]
        qc_prep = QuantumCircuit(nq)
        qc_prep.prepare_state(haar_sv.data)

        opt_levels = (0, 1, 2, 3) if target_name == "Haar-4" else (3,)
        for topo_kind in ("line", "ring"):
            bundle = bundles[(nq, topo_kind)]
            for opt_level in opt_levels:
                transpiled, _ = suite.transpile_with_exact_swap_count(
                    qc_prep,
                    backend=bundle.backend,
                    optimization_level=opt_level,
                    seed_transpiler=100,
                )
                final_layout = suite.extract_final_logical_to_physical_layout(transpiled)
                rho_phys = DensityMatrix.from_instruction(transpiled)
                rho_logical = suite.align_density_matrix_to_logical_wires(rho_phys, final_layout)

                fid_aligned = float(state_fidelity(haar_sv, rho_logical))
                tvd_exact = suite.compute_exact_tvd_from_density_matrix(haar_sv, rho_logical)
                assert fid_aligned == pytest.approx(1.0, abs=1e-11), (
                    f"{target_name} {topo_kind}_{nq} O{opt_level} layout={final_layout} F={fid_aligned}"
                )
                assert tvd_exact == pytest.approx(0.0, abs=1e-11)

                if opt_level == 3 and final_layout != list(range(nq)):
                    non_trivial_seen += 1
                    fid_unaligned = float(state_fidelity(haar_sv, rho_phys))
                    assert fid_unaligned < 0.30, (
                        f"Expected unaligned collapse on {target_name} {topo_kind}_{nq}, got {fid_unaligned}"
                    )

    assert non_trivial_seen == 6, f"Expected all 6 Haar-4/5/6 O3 cases to have non-trivial layouts, saw {non_trivial_seen}"


def test_noisy_hea_cobyla_ring_vf2postlayout_invariance_and_haar4_qiskit_recovery() -> None:
    """Verify zero-SWAP HEA_COBYLA ring_4 O0/O3 invariance under VF2PostLayout and Qiskit L3 Haar-4 recovery."""
    bundles = suite.build_backend_pairs()
    target_svs = suite.load_target_statevectors()
    adapter = QiskitAdapter()

    # 1. Zero-SWAP 4-qubit HEA circuit preparing a non-trivial asymmetric state
    rng = np.random.default_rng(2025)
    num_qubits = 4
    num_layers = 2 * num_qubits
    angles = rng.uniform(-np.pi, np.pi, size=2 * num_qubits * (num_layers + 1))
    hea_domain = FixedAnsatzVQEBaseline.build_hea_circuit(num_qubits, num_layers=num_layers, angles=angles)
    qc_hea = adapter.from_domain(hea_domain)
    hea_sv = Statevector.from_instruction(qc_hea)
    hea_probs = hea_sv.probabilities_dict()

    ring4 = bundles[(4, "ring")]
    for opt_level in (0, 3):
        t_hea, swaps = suite.transpile_with_exact_swap_count(
            qc_hea,
            backend=ring4.backend,
            optimization_level=opt_level,
            seed_transpiler=100,
        )
        assert swaps == 0
        fid, tvd, _ = suite.evaluate_transpiled_noisy_circuit(
            transpiled=t_hea,
            sim_backend=ring4.sim_backend,
            target_sv=hea_sv,
            ideal_probs=hea_probs,
            shots=8192,
            seed_simulator=100,
        )
        assert fid > 0.88, f"HEA_COBYLA ring_4 O{opt_level} collapsed: F={fid:.4f}"
        assert tvd < 0.08, f"HEA_COBYLA ring_4 O{opt_level} high TVD: {tvd:.4f}"

        details = suite.evaluate_transpiled_noisy_circuit_detailed(
            transpiled=t_hea,
            sim_backend=ring4.sim_backend,
            target_sv=hea_sv,
            ideal_probs=hea_probs,
            shots=8192,
            seed_simulator=100,
        )
        assert details["noisy_fidelity"] == pytest.approx(fid, abs=1e-12)
        assert details["tvd"] == pytest.approx(tvd, abs=1e-12)
        assert 0.0 <= float(details["tvd_exact"]) < 0.05
        if opt_level == 3:
            assert details["final_layout"] != [0, 1, 2, 3]

    # 2. Qiskit StatePreparation L3 on Haar-4 (line_4 and ring_4) recovers F_noisy > 0.80
    haar4_sv, _ = target_svs["Haar-4"]
    haar4_probs = haar4_sv.probabilities_dict()
    qc_haar4 = QuantumCircuit(4)
    qc_haar4.prepare_state(haar4_sv.data)

    for topo_kind in ("line", "ring"):
        bundle = bundles[(4, topo_kind)]
        t_haar4, _ = suite.transpile_with_exact_swap_count(
            qc_haar4,
            backend=bundle.backend,
            optimization_level=3,
            seed_transpiler=100,
        )
        fid_h4, tvd_h4, _ = suite.evaluate_transpiled_noisy_circuit(
            transpiled=t_haar4,
            sim_backend=bundle.sim_backend,
            target_sv=haar4_sv,
            ideal_probs=haar4_probs,
            shots=8192,
            seed_simulator=100,
        )
        assert fid_h4 > 0.80, f"Qiskit L3 Haar-4 {topo_kind}_4 collapsed: F={fid_h4:.4f}"
        assert tvd_h4 < 0.15, f"Qiskit L3 Haar-4 {topo_kind}_4 high TVD: {tvd_h4:.4f}"
