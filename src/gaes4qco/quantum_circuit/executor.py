# src/gaes4qco/quantum_circuit/executor.py

from typing import Dict, Optional, Union

from qiskit import transpile
from qiskit.providers.backend import BackendV2
from qiskit.quantum_info import Statevector

from shared.exceptions import QuantumExecutionError
from .circuit import Circuit
from .interfaces import IQuantumCircuitAdapter, IQuantumExecutor


class QiskitExecutor(IQuantumExecutor):
    """
    Executa um circuito de domínio em um backend Qiskit (real ou simulado),
    adicionando medições e retornando as contagens.
    """

    def __init__(
        self,
        adapter: IQuantumCircuitAdapter,
        backend: BackendV2,
        default_seed_simulator: int = 42,
        seed_transpiler: int = 42,
    ) -> None:
        self._adapter = adapter
        self._backend = backend
        self._default_seed_simulator = default_seed_simulator
        self._seed_transpiler = seed_transpiler

    def execute(
        self,
        circuit: Circuit,
        shots: int,
        measure: bool = True,
        verbose: bool = True,
        seed_simulator: Optional[int] = None,
    ) -> Union[Dict[str, int], Statevector]:
        effective_seed = self._default_seed_simulator if seed_simulator is None else seed_simulator
        try:
            qiskit_circuit = self._adapter.from_domain(circuit)
            transpiled_circuit = transpile(
                qiskit_circuit,
                backend=self._backend,
                optimization_level=0,
                seed_transpiler=self._seed_transpiler,
            )

            if verbose:
                print(f"Transpiled Circuit Depth: {transpiled_circuit.depth()}")

            if measure:
                transpiled_circuit.measure_all()
                job = self._backend.run(
                    transpiled_circuit,
                    shots=shots,
                    seed_simulator=effective_seed,
                )
                result = job.result()
                counts = result.get_counts(transpiled_circuit)
                return counts

            # Se não for medir, tenta gerar statevector determinístico
            sv = Statevector.from_instruction(transpiled_circuit)
            return sv
        except Exception as exc:
            raise QuantumExecutionError(
                f"Falha na transpilação ou execução no backend '{type(self._backend).__name__}': {exc}"
            ) from exc
