import logging
from typing import Tuple, Dict

from qiskit.quantum_info import Statevector, state_fidelity
from .interfaces import IFitnessEvaluator
from quantum_circuit.circuit import Circuit
from quantum_circuit.interfaces import IQuantumCircuitAdapter
from shared.exceptions import InvalidConfigurationError


class FidelityFitnessEvaluator(IFitnessEvaluator):
    """
    Calcula o fitness com base na fidelidade do estado quântico,
    utilizando um Cache Global Estrutural para evitar reavaliações no Qiskit.
    """

    def __init__(self, target_statevector: Statevector, circuit_adapter: IQuantumCircuitAdapter):
        self._target_sv = target_statevector
        self._adapter = circuit_adapter

    def evaluate(self, circuit: Circuit) -> Tuple[float, float]:
        if circuit.fidelity is not None:
            fidelity = circuit.fidelity
        else:
            qiskit_circuit = self._adapter.from_domain(circuit)
            solution_sv = Statevector.from_instruction(qiskit_circuit)
            fidelity = state_fidelity(solution_sv, self._target_sv)

        return max(0.0, fidelity), fidelity


VALID_FITNESS_MODES: Tuple[str, ...] = ("monotone", "legacy_nonmonotone")


class WeightedFidelityFitnessEvaluator(IFitnessEvaluator):
    """
    Calcula o fitness com penalidade de profundidade,
    aproveitando o Cache Global Estrutural para a Fidelidade.
    """

    GAMMA: int = 100
    ETA_DEPTH: float = 0.03
    BETA_DEPTH_LEGACY: float = 0.1

    def __init__(
        self,
        target_statevector: Statevector,
        circuit_adapter: IQuantumCircuitAdapter,
        target_depth: int,
        mode: str = "monotone",
    ) -> None:
        if mode not in VALID_FITNESS_MODES:
            raise InvalidConfigurationError(
                f"Modo de fitness inválido: '{mode}'. Valores suportados: {VALID_FITNESS_MODES}."
            )
        self._target_sv = target_statevector
        self._adapter = circuit_adapter
        self._target_depth = target_depth
        self._mode = mode

    @property
    def mode(self) -> str:
        return self._mode

    def evaluate(self, circuit: Circuit) -> Tuple[float, float]:
        if circuit.fidelity is not None:
            fidelity = float(circuit.fidelity)
        else:
            qiskit_circuit = self._adapter.from_domain(circuit)
            solution_sv = Statevector.from_instruction(qiskit_circuit)
            fidelity = float(state_fidelity(solution_sv, self._target_sv))

        f_clamped = min(1.0, max(0.0, fidelity))
        depth_ratio = (
            circuit.depth / self._target_depth
            if self._target_depth > 0
            else float(circuit.depth)
        )
        r = max(0.0, float(depth_ratio))

        if self._mode == "legacy_nonmonotone":
            penalty_factor = f_clamped ** self.GAMMA
            depth_penalty = max(0.0, 1.0 - (self.BETA_DEPTH_LEGACY * r * penalty_factor))
            final_fitness = max(0.0, f_clamped * depth_penalty)
            return final_fitness, fidelity

        phi_r = 1.0 / (1.0 + r)
        final_fitness = (
            f_clamped + self.ETA_DEPTH * phi_r * (f_clamped ** (self.GAMMA + 1))
        ) / (1.0 + self.ETA_DEPTH)
        final_fitness = min(1.0, max(0.0, final_fitness))
        return final_fitness, fidelity


class CNOTPenaltyFitnessEvaluator(IFitnessEvaluator):
    """
    Calcula o fitness com penalidade focada no hardware físico (NISQ).
    Em vez de punir a profundidade total, pune a quantidade de portas de 2-qubits (CXGates),
    pois são elas que dominam o erro físico e forçam o roteamento de SWAPs.
    """

    GAMMA: int = 100
    ETA_CX: float = 0.05
    BETA_CX_LEGACY: float = 0.15

    def __init__(
        self,
        target_statevector: Statevector,
        circuit_adapter: IQuantumCircuitAdapter,
        max_allowed_cx: int,
        mode: str = "monotone",
    ) -> None:
        if mode not in VALID_FITNESS_MODES:
            raise InvalidConfigurationError(
                f"Modo de fitness inválido: '{mode}'. Valores suportados: {VALID_FITNESS_MODES}."
            )
        self._target_sv = target_statevector
        self._adapter = circuit_adapter
        self._max_cx = max_allowed_cx  # Referência de CNOTs máximos aceitáveis
        self._mode = mode

    @property
    def mode(self) -> str:
        return self._mode

    def evaluate(self, circuit: Circuit) -> Tuple[float, float]:
        # 1. Base Fidelity (Rápido e determinístico)
        if circuit.fidelity is not None:
            fidelity = float(circuit.fidelity)
        else:
            qiskit_circuit = self._adapter.from_domain(circuit)
            solution_sv = Statevector.from_instruction(qiskit_circuit)
            fidelity = float(state_fidelity(solution_sv, self._target_sv))

        f_clamped = min(1.0, max(0.0, fidelity))

        # 2. Conta os CNOTs em vez da profundidade (razão estrutural não truncada r >= 0)
        cx_count = circuit.get_cx_count()
        cx_ratio = cx_count / self._max_cx if self._max_cx > 0 else float(cx_count)
        r = max(0.0, float(cx_ratio))

        if self._mode == "legacy_nonmonotone":
            penalty_factor = f_clamped ** self.GAMMA
            cx_penalty = max(0.0, 1.0 - (self.BETA_CX_LEGACY * r * penalty_factor))
            final_fitness = max(0.0, f_clamped * cx_penalty)
            return final_fitness, fidelity

        phi_r = 1.0 / (1.0 + r)
        final_fitness = (
            f_clamped + self.ETA_CX * phi_r * (f_clamped ** (self.GAMMA + 1))
        ) / (1.0 + self.ETA_CX)
        final_fitness = min(1.0, max(0.0, final_fitness))
        return final_fitness, fidelity


class CountingFitnessEvaluator(IFitnessEvaluator):
    """Decorator que contabiliza todas as chamadas a evaluate()."""

    def __init__(self, decorated: IFitnessEvaluator) -> None:
        self._decorated = decorated
        self._call_count = 0

    @property
    def call_count(self) -> int:
        return self._call_count

    def reset_counts(self) -> None:
        self._call_count = 0

    def evaluate(self, circuit: Circuit) -> Tuple[float, float]:
        if circuit.fidelity is None:
            self._call_count += 1
        return self._decorated.evaluate(circuit)
