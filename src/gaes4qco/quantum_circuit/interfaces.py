from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union

from qiskit.circuit import QuantumCircuit as QiskitCircuit
from qiskit.quantum_info import Statevector
from .circuit import Circuit


class IQuantumCircuitAdapter(ABC):
    """
    ## Interface que define o contrato para a conversão e execução
    ## de nossos Circuitos de domínio em qualquer backend quântico.
    """
    @abstractmethod
    def from_domain(self, circuit: Circuit) -> QiskitCircuit:
        """Converte nossa entidade Circuit para um objeto do backend (Qiskit)."""
        pass


class IQuantumExecutor(ABC):
    """Interface para classes que executam um circuito quântico e retornam os resultados."""
    @abstractmethod
    def execute(
        self,
        circuit: Circuit,
        shots: int,
        measure: bool = True,
        verbose: bool = True,
        seed_simulator: Optional[int] = None,
    ) -> Union[Dict[str, int], Statevector]:
        """
        Executa um circuito por um número de 'shots' (medições) e retorna
        a contagem de resultados (ex: {'001': 512, '101': 488}) ou um Statevector.
        """
        pass


class ICircuitFactory(ABC):
    @abstractmethod
    def create_random_circuit(
        self,
        num_qubits: int,
        max_depth: int,
        min_depth: int,
        use_evolutionary_strategy: bool
    ) -> Circuit:
        pass

    @abstractmethod
    def create_from_dict(self, data: Dict[str, Any]) -> Circuit:
        pass

