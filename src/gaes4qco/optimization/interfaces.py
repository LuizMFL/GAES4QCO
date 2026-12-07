from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from evolutionary_algorithm.population import Population
from quantum_circuit.circuit import Circuit
from shared.value_objects import EvolutionRates


class IFitnessEvaluator(ABC):
    """Interface para qualquer classe que calcula o fitness de um circuito."""

    @abstractmethod
    def evaluate(self, circuit: Circuit) -> tuple[float, float]:
        """Calcula e retorna o valor de fitness de um único circuito."""


class IFitnessShaper(ABC):
    """Interface para classes que ajustam/modelam o fitness de uma população inteira."""

    @abstractmethod
    def shape(self, population: Population):
        """Aplica uma transformação nos valores de fitness dos indivíduos da população."""


class IProgressObserver(ABC):
    """Interface para classes que observam e registram o progresso do algoritmo."""

    @abstractmethod
    def update(
        self,
        generation: int,
        population: Population,
        mutation_rate: float,
        crossover_rate: float,
        total_evaluations: int | None = None,
        structural_diversity: float | None = None,
        telemetry: dict[str, Any] | None = None,
    ):
        """Método chamado a cada geração para registrar o estado da população."""

    @abstractmethod
    def save(self):
        """Salva os dados coletados ao final da execução."""

    @abstractmethod
    def set_summary(
        self,
        duration_seconds: float,
        final_generation: int,
        total_evaluations: int,
        stopping_reason: str,
        best_circuit: Circuit,
    ):
        """Define o resumo final da fase, incluindo duração e outras métricas."""


class IRateAdapter(ABC):
    """Interface para estratégias que adaptam as taxas de evolução."""

    @abstractmethod
    def adapt(self, diversity: float) -> EvolutionRates:
        """Recebe a diversidade atual e retorna novas taxas de crossover e mutação."""


class IOptimizer(ABC):
    """Interface comum para otimizadores evolutivos e baselines."""

    @abstractmethod
    def run(
        self,
        initial_population: Population,
        max_generations: int,
        fidelity_threshold: float | None,
        pbar=None,
    ) -> Population:
        """Executa a otimização e retorna a população final (ou melhor indivíduo)."""
