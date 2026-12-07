import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFT
from qiskit.providers.backend import BackendV2
from qiskit.quantum_info import Statevector, random_statevector
from qiskit_aer import AerSimulator

from containers import _build_simulation_backend
from shared.exceptions import TargetCircuitError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGETS_DIR = PROJECT_ROOT / "results" / "target_circuits"

# Mapeamento estrito do Qiskit para as classes de domínio do seu GA
GATE_MAP = {
    'h': 'HGate',
    'cx': 'CXGate',
    'rx': 'RXGate',
    'ry': 'RYGate',
    'rz': 'RZGate',
    'id': 'IGate',
}


def qiskit_to_domain_json(qc: QuantumCircuit, num_qubits: int = 4) -> dict:
    """
    Converte um QuantumCircuit para o formato JSON do GAES4QCO.
    Empacota as portas nas colunas mais curtas possíveis (ASAP Scheduling)
    para calcular a profundidade lógica real.
    """
    columns: List[Dict[str, Any]] = []
    qubit_to_col = {q: -1 for q in range(num_qubits)}

    for instruction in qc.data:
        qargs = [qc.find_bit(q).index for q in instruction.qubits]
        target_col = max(qubit_to_col[q] for q in qargs) + 1

        while len(columns) <= target_col:
            columns.append({"gates": []})

        for q in qargs:
            qubit_to_col[q] = target_col

        gate_name = instruction.operation.name
        if gate_name not in GATE_MAP:
            raise ValueError(f"Porta '{gate_name}' não mapeada na sua arquitetura!")

        params = [float(p) for p in instruction.operation.params]

        columns[target_col]["gates"].append({
            "gate_class_name": GATE_MAP[gate_name],
            "qubits": qargs,
            "parameters": params,
            "step_sizes": [],
        })

    return {
        "count_qubits": num_qubits,
        "depth": len(columns),
        "fitness": None,
        "base_fitness": None,
        "fidelity": 1.0,
        "nsga2_rank": -1,
        "nsga2_crowding_distance": 0.0,
        "columns": columns,
    }


def dicke_statevector(num_qubits: int = 4, hamming_weight: int = 2) -> np.ndarray:
    """Constrói o vetor de estado normalizado de Dicke |D_n^(k)>."""
    if num_qubits <= 0 or not (0 <= hamming_weight <= num_qubits):
        raise TargetCircuitError(
            f"Parâmetros inválidos para estado Dicke: num_qubits={num_qubits}, hamming_weight={hamming_weight}."
        )
    num_states = math.comb(num_qubits, hamming_weight)
    amp = 1.0 / math.sqrt(num_states)
    vec = np.zeros(2 ** num_qubits, dtype=float)
    for idx in range(2 ** num_qubits):
        if bin(idx).count("1") == hamming_weight:
            vec[idx] = amp
    return vec


def generate_dicke_target(out_dir: Optional[Path] = None) -> Path:
    """
    Gera e salva os arquivos target_DICKE_4_2.json e target_DICKE_4_2.txt
    a partir do estado |D_4^(2)> transpilado para a base do GAES4QCO.
    """
    target_dir = out_dir if out_dir is not None else DEFAULT_TARGETS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        vec = dicke_statevector(num_qubits=4, hamming_weight=2)
        qc_dicke = QuantumCircuit(4)
        qc_dicke.prepare_state(vec)

        basis_gates = ['id', 'h', 'rx', 'ry', 'rz', 'cx']
        qc_dicke_t = transpile(
            qc_dicke,
            basis_gates=basis_gates,
            optimization_level=3,
            seed_transpiler=42,
        )

        json_path = target_dir / "target_DICKE_4_2.json"
        txt_path = target_dir / "target_DICKE_4_2.txt"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(qiskit_to_domain_json(qc_dicke_t, num_qubits=4), f, indent=4)

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(str(qc_dicke_t.draw("text")))

        return json_path
    except Exception as exc:
        raise TargetCircuitError(f"Falha ao gerar circuito alvo Dicke |D_4^(2)>: {exc}") from exc


def ghz_statevector(num_qubits: int) -> np.ndarray:
    """Constrói o vetor de estado normalizado GHZ de N qubits: (|0...0> + |1...1>) / sqrt(2)."""
    if num_qubits <= 0:
        raise TargetCircuitError(f"num_qubits inválido para GHZ: {num_qubits}")
    vec = np.zeros(2 ** num_qubits, dtype=float)
    amp = 1.0 / math.sqrt(2.0)
    vec[0] = amp
    vec[-1] = amp
    return vec


def w_statevector(num_qubits: int) -> np.ndarray:
    """Constrói o vetor de estado normalizado W de N qubits (superposição uniforme de peso Hamming 1)."""
    if num_qubits <= 0:
        raise TargetCircuitError(f"num_qubits inválido para W: {num_qubits}")
    vec = np.zeros(2 ** num_qubits, dtype=float)
    amp = 1.0 / math.sqrt(num_qubits)
    for q in range(num_qubits):
        vec[1 << q] = amp
    return vec


def haar_statevector(num_qubits: int, seed: int) -> np.ndarray:
    """Constrói um vetor de estado aleatório segundo medida de Haar via Qiskit."""
    if num_qubits <= 0:
        raise TargetCircuitError(f"num_qubits inválido para Haar: {num_qubits}")
    sv = random_statevector(2 ** num_qubits, seed=seed)
    return np.asarray(sv.data, dtype=complex)


def save_target_statevector(statevector: np.ndarray, num_qubits: int, filepath_base: Path) -> Path:
    """
    Transpila a preparação do statevector alvo para a base do GAES4QCO
    e grava os arquivos `<filepath_base>.json` e `<filepath_base>.txt`.
    """
    filepath_base.parent.mkdir(parents=True, exist_ok=True)
    try:
        qc = QuantumCircuit(num_qubits)
        qc.prepare_state(statevector)
        basis_gates = ['id', 'h', 'rx', 'ry', 'rz', 'cx']
        qc_t = transpile(
            qc,
            basis_gates=basis_gates,
            optimization_level=3,
            seed_transpiler=42,
        )
        json_path = Path(f"{filepath_base}.json")
        txt_path = Path(f"{filepath_base}.txt")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(qiskit_to_domain_json(qc_t, num_qubits=num_qubits), f, indent=4)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(str(qc_t.draw("text")))
        return json_path
    except Exception as exc:
        raise TargetCircuitError(f"Falha ao gerar circuito alvo '{filepath_base.name}': {exc}") from exc


def generate_multiscale_targets(out_dir: Optional[Path] = None) -> List[Path]:
    """
    Gera os 7 novos circuitos-alvo reproduzíveis em 4, 5 e 6 qubits
    sem alterar os alvos legados congelados.
    """
    target_dir = out_dir if out_dir is not None else DEFAULT_TARGETS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("target_HAAR_4", 4, haar_statevector(4, seed=46)),
        ("target_GHZ_5", 5, ghz_statevector(5)),
        ("target_W_5", 5, w_statevector(5)),
        ("target_HAAR_5", 5, haar_statevector(5, seed=47)),
        ("target_GHZ_6", 6, ghz_statevector(6)),
        ("target_W_6", 6, w_statevector(6)),
        ("target_HAAR_6", 6, haar_statevector(6, seed=48)),
    ]
    created: List[Path] = []
    for name, nq, vec in specs:
        created.append(save_target_statevector(vec, num_qubits=nq, filepath_base=target_dir / name))
    return created


HAAR_PANEL_SEEDS: Dict[int, Tuple[int, ...]] = {
    4: (46, 146, 246, 346, 446),
    5: (47, 147, 247, 347, 447),
    6: (48, 148, 248, 348, 448),
}


def generate_haar_panel_targets(out_dir: Optional[Path] = None) -> List[Path]:
    """
    Gera o painel de 15 alvos Haar (K=5 sementes distintas para 4, 5 e 6 qubits):
    `target_HAAR_{n}_s{k}.json` mantendo seed=46/47/48 no índice s0 para rastreabilidade.
    """
    target_dir = out_dir if out_dir is not None else DEFAULT_TARGETS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    created: List[Path] = []
    for nq, seeds in sorted(HAAR_PANEL_SEEDS.items()):
        for state_idx, state_seed in enumerate(seeds):
            name = f"target_HAAR_{nq}_s{state_idx}"
            vec = haar_statevector(nq, seed=state_seed)
            created.append(save_target_statevector(vec, num_qubits=nq, filepath_base=target_dir / name))
    return created


def evaluate_qiskit_deterministic_baselines(
    target_sv: Statevector,
    backend: BackendV2,
    shots: int = 32768,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Avalia o baseline determinístico do Qiskit (prepare_state + transpile)
    nos níveis de otimização 0..3 sobre um backend com ruído.
    """
    num_qubits = int(round(math.log2(len(target_sv.data))))
    ideal_probs = target_sv.probabilities_dict()
    sim_backend = (
        backend
        if isinstance(backend, AerSimulator)
        else _build_simulation_backend(backend, preferred_device="AUTO")
    )

    results: List[Dict[str, Any]] = []
    for opt_level in (0, 1, 2, 3):
        qc = QuantumCircuit(num_qubits)
        qc.prepare_state(target_sv.data)
        transpiled = transpile(
            qc,
            backend=backend,
            optimization_level=opt_level,
            seed_transpiler=seed,
        )
        physical_depth = int(transpiled.depth())
        cx_count = int(transpiled.count_ops().get("cx", 0))

        qc_measured = transpiled.copy()
        qc_measured.measure_all()
        job = sim_backend.run(qc_measured, shots=shots, seed_simulator=seed)
        counts = job.result().get_counts(qc_measured)

        measured_probs = {k: v / shots for k, v in counts.items()}
        all_states = set(ideal_probs.keys()) | set(measured_probs.keys())
        p = np.array([ideal_probs.get(k, 0.0) for k in all_states], dtype=float)
        q = np.array([measured_probs.get(k, 0.0) for k in all_states], dtype=float)
        error_rate = float(0.5 * np.sum(np.abs(p - q)))

        results.append({
            "optimization_level": opt_level,
            "error_rate": error_rate,
            "physical_depth": physical_depth,
            "cx_count": cx_count,
            "shots": shots,
            "seed": seed,
        })

    return results


def main():
    parser = argparse.ArgumentParser(description="Gera circuitos alvo de benchmark para o GAES4QCO.")
    parser.add_argument(
        "--only-dicke",
        action="store_true",
        help="Gera apenas target_DICKE_4_2.json e target_DICKE_4_2.txt sem tocar nos alvos legados.",
    )
    parser.add_argument(
        "--multiscale",
        action="store_true",
        help="Gera exclusivamente os 7 novos alvos multi-escala (4-6 qubits) sem tocar nos alvos legados.",
    )
    parser.add_argument(
        "--haar-panel",
        action="store_true",
        help="Gera o painel de 15 alvos Haar (5 sementes por escala 4-6q) em target_HAAR_{n}_s{k}.json.",
    )
    args = parser.parse_args()

    out_dir = DEFAULT_TARGETS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.only_dicke:
        dicke_path = generate_dicke_target(out_dir=out_dir)
        print(f"✅ Alvo Dicke gerado em {dicke_path} e {dicke_path.with_suffix('.txt')}")
        return

    if args.multiscale:
        paths = generate_multiscale_targets(out_dir=out_dir)
        print(f"✅ {len(paths)} alvos multi-escala (4-6q) gerados em {out_dir}/")
        return

    if args.haar_panel:
        paths = generate_haar_panel_targets(out_dir=out_dir)
        print(f"✅ {len(paths)} alvos do painel Haar (5 sementes x 3 escalas) gerados em {out_dir}/")
        return

    print("🧠 Construindo estados teóricos perfeitos...")
    num_qubits = 4
    basis_gates = ['id', 'h', 'rx', 'ry', 'rz', 'cx']

    ghz_path = out_dir / "target_GHZ.json"
    if not ghz_path.exists():
        qc_ghz = QuantumCircuit(num_qubits)
        qc_ghz.h(0)
        qc_ghz.cx(0, 1)
        qc_ghz.cx(1, 2)
        qc_ghz.cx(2, 3)
        qc_ghz_t = transpile(qc_ghz, basis_gates=basis_gates, optimization_level=3, seed_transpiler=42)
        with open(ghz_path, "w", encoding="utf-8") as f:
            json.dump(qiskit_to_domain_json(qc_ghz_t), f, indent=4)

    qft_path = out_dir / "target_QFT.json"
    if not qft_path.exists():
        qc_qft = QFT(num_qubits).decompose()
        qc_qft_t = transpile(qc_qft, basis_gates=basis_gates, optimization_level=3, seed_transpiler=42)
        with open(qft_path, "w", encoding="utf-8") as f:
            json.dump(qiskit_to_domain_json(qc_qft_t), f, indent=4)

    w_path = out_dir / "target_W_STATE.json"
    if not w_path.exists():
        w_array = np.zeros(2 ** num_qubits)
        w_array[1] = w_array[2] = w_array[4] = w_array[8] = 0.5
        qc_w = QuantumCircuit(num_qubits)
        qc_w.prepare_state(w_array)
        qc_w_t = transpile(qc_w, basis_gates=basis_gates, optimization_level=3, seed_transpiler=42)
        with open(w_path, "w", encoding="utf-8") as f:
            json.dump(qiskit_to_domain_json(qc_w_t), f, indent=4)

    dicke_path = generate_dicke_target(out_dir=out_dir)
    print(f"✅ Arquivos alvo verificados/criados em {out_dir}/ (incluindo {dicke_path.name})")


if __name__ == "__main__":
    main()
