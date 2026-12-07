from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from evolutionary_algorithm.interfaces import IMutationPopulation
from evolutionary_algorithm.population import Population
from numpy.typing import NDArray
from qiskit.circuit.library import CXGate, IGate, RYGate, RZGate
from quantum_circuit.circuit import Circuit
from quantum_circuit.column import Column
from quantum_circuit.gate import Gate
from quantum_circuit.interfaces import ICircuitFactory
from scipy.optimize import minimize

from .interfaces import IFitnessEvaluator, IOptimizer, IProgressObserver


class _BudgetExhaustedStop(Exception):
    """Sentinela interna para interromper o otimizador contínuo ao atingir o orçamento exato."""


class _ThresholdReachedStop(Exception):
    """Sentinela interna para interromper o otimizador contínuo ao atingir o limiar de fidelidade."""


def _reset_circuit_eval_flags(circuit: Circuit) -> None:
    circuit.fitness = None
    circuit.base_fitness = None
    circuit.fidelity = None


def _wrap_circuit_angles_once(circuit: Circuit) -> None:
    """Normaliza ângulos para [0, 2*pi) apenas ao persistir o circuito final."""
    two_pi = 2.0 * math.pi
    for col in circuit.columns:
        for gate in col.get_gates():
            if gate.parameters:
                gate.parameters = [float(p) % two_pi for p in gate.parameters]


def _extract_angle_refs(circuit: Circuit) -> list[tuple[int, int, int]]:
    return [
        (i_col, i_gate, i_param)
        for i_col, col in enumerate(circuit.columns)
        for i_gate, gate in enumerate(col.get_gates())
        for i_param in range(len(gate.parameters))
    ]


def _apply_angles_to_circuit(
    template: Circuit,
    angle_refs: list[tuple[int, int, int]],
    theta: Sequence[float] | NDArray[np.float64],
) -> Circuit:
    candidate = template.copy()
    for idx, (i_col, i_gate, i_param) in enumerate(angle_refs):
        candidate.columns[i_col].gates[i_gate].parameters[i_param] = float(theta[idx])
    _reset_circuit_eval_flags(candidate)
    return candidate


def _is_better_circuit(candidate: Circuit, incumbent: Circuit | None) -> bool:
    if candidate.fitness is None:
        return False
    if incumbent is None or incumbent.fitness is None:
        return True
    return bool(candidate.fitness >= incumbent.fitness)


class RandomSearchOptimizer(IOptimizer):
    """
    Baseline de busca aleatória pura operando sob o mesmo orçamento de avaliações
    (`max_evaluations`) que o GA.
    """

    def __init__(
        self,
        fitness_evaluator: IFitnessEvaluator,
        circuit_factory: ICircuitFactory,
        observer: IProgressObserver,
        min_depth: int,
        max_depth: int,
        num_qubits: int = 4,
        use_stepsize: bool = False,
        max_evaluations: int | None = None,
        eval_log_interval: int = 100,
    ) -> None:
        self._fitness_evaluator = fitness_evaluator
        self._circuit_factory = circuit_factory
        self._observer = observer
        self._min_depth = min_depth
        self._max_depth = max_depth
        self._num_qubits = num_qubits
        self._use_stepsize = use_stepsize
        self._max_evaluations = max_evaluations
        self._eval_log_interval = max(1, eval_log_interval)

    def _current_evals(self, start_evals: int | None, local_evals: int) -> int:
        if start_evals is not None and hasattr(self._fitness_evaluator, "call_count"):
            return int(self._fitness_evaluator.call_count) - start_evals
        return local_evals

    def run(
        self,
        initial_population: Population,
        max_generations: int,
        fidelity_threshold: float | None,
        pbar: Any = None,
    ) -> Population:
        phase_start_time = time.time()
        start_evals: int | None = (
            int(self._fitness_evaluator.call_count)
            if hasattr(self._fitness_evaluator, "call_count")
            else None
        )
        local_evals = 0

        init_inds = initial_population.get_individuals()
        effective_num_qubits = init_inds[0].count_qubits if init_inds else self._num_qubits
        effective_max_evals = (
            self._max_evaluations
            if self._max_evaluations is not None
            else max_generations * max(1, len(init_inds))
        )

        for ind in init_inds:
            _reset_circuit_eval_flags(ind)

        if effective_max_evals > 0 and len(init_inds) > effective_max_evals:
            init_inds = init_inds[:effective_max_evals]
        elif effective_max_evals <= 0:
            init_inds = []

        best_circuit: Circuit | None = None
        stopping_reason = (
            "max_evaluations_reached" if self._max_evaluations is not None else "max_generations_reached"
        )
        threshold_hit = False

        for ind in init_inds:
            if self._current_evals(start_evals, local_evals) >= effective_max_evals:
                break
            ind.fitness, ind.fidelity = self._fitness_evaluator.evaluate(ind)
            ind.base_fitness = ind.fitness
            local_evals += 1
            if best_circuit is None or ind.fitness > best_circuit.fitness:
                best_circuit = ind
            if (
                fidelity_threshold is not None
                and best_circuit.fidelity is not None
                and best_circuit.fidelity >= fidelity_threshold
            ):
                stopping_reason = "fidelity_threshold_reached"
                threshold_hit = True
                break

        step_index = 0
        last_logged_eval = -1
        current_evals = self._current_evals(start_evals, local_evals)

        if self._observer and best_circuit is not None:
            self._observer.update(
                step_index,
                Population([best_circuit]),
                0.0,
                0.0,
                total_evaluations=current_evals,
            )
            last_logged_eval = current_evals

        while not threshold_hit and self._current_evals(start_evals, local_evals) < effective_max_evals:
            candidate = self._circuit_factory.create_random_circuit(
                num_qubits=effective_num_qubits,
                max_depth=self._max_depth,
                min_depth=self._min_depth,
                use_evolutionary_strategy=self._use_stepsize,
            )
            candidate.fitness, candidate.fidelity = self._fitness_evaluator.evaluate(candidate)
            candidate.base_fitness = candidate.fitness
            local_evals += 1

            if best_circuit is None or candidate.fitness > best_circuit.fitness:
                best_circuit = candidate

            current_evals = self._current_evals(start_evals, local_evals)
            if current_evals - last_logged_eval >= self._eval_log_interval:
                step_index += 1
                if self._observer and best_circuit is not None:
                    self._observer.update(
                        step_index,
                        Population([best_circuit]),
                        0.0,
                        0.0,
                        total_evaluations=current_evals,
                    )
                last_logged_eval = current_evals

            if (
                fidelity_threshold is not None
                and best_circuit is not None
                and best_circuit.fidelity is not None
                and best_circuit.fidelity >= fidelity_threshold
            ):
                stopping_reason = "fidelity_threshold_reached"
                threshold_hit = True
                break

        if pbar and max_generations > 0:
            pbar.update(max_generations)

        current_evals = self._current_evals(start_evals, local_evals)
        phase_duration = time.time() - phase_start_time
        result_pop = Population([best_circuit]) if best_circuit is not None else Population()

        if self._observer and best_circuit is not None:
            if current_evals != last_logged_eval:
                step_index += 1
                self._observer.update(
                    step_index,
                    result_pop,
                    0.0,
                    0.0,
                    total_evaluations=current_evals,
                )
            self._observer.set_summary(
                duration_seconds=phase_duration,
                final_generation=step_index,
                total_evaluations=current_evals,
                stopping_reason=stopping_reason,
                best_circuit=best_circuit,
            )
            self._observer.save()  # type: ignore[no-untyped-call]

        return result_pop


class OnePlusOneESOptimizer(IOptimizer):
    """
    Baseline (1+1)-ES operando com mutação aleatória (e adaptação 1/5 quando
    StepSize está habilitado em GateParameterMutation) sob orçamento pareado.
    """

    def __init__(
        self,
        fitness_evaluator: IFitnessEvaluator,
        mutation: IMutationPopulation,
        observer: IProgressObserver,
        max_evaluations: int | None = None,
        eval_log_interval: int = 100,
    ) -> None:
        self._fitness_evaluator = fitness_evaluator
        self._mutation = mutation
        self._observer = observer
        self._max_evaluations = max_evaluations
        self._eval_log_interval = max(1, eval_log_interval)

    def _current_evals(self, start_evals: int | None, local_evals: int) -> int:
        if start_evals is not None and hasattr(self._fitness_evaluator, "call_count"):
            return int(self._fitness_evaluator.call_count) - start_evals
        return local_evals

    def run(
        self,
        initial_population: Population,
        max_generations: int,
        fidelity_threshold: float | None,
        pbar: Any = None,
    ) -> Population:
        phase_start_time = time.time()
        start_evals: int | None = (
            int(self._fitness_evaluator.call_count)
            if hasattr(self._fitness_evaluator, "call_count")
            else None
        )
        local_evals = 0

        init_inds = initial_population.get_individuals()
        effective_max_evals = (
            self._max_evaluations
            if self._max_evaluations is not None
            else max_generations * max(1, len(init_inds))
        )

        for ind in init_inds:
            _reset_circuit_eval_flags(ind)

        if effective_max_evals > 0 and len(init_inds) > effective_max_evals:
            init_inds = init_inds[:effective_max_evals]
        elif effective_max_evals <= 0:
            init_inds = []

        best_circuit: Circuit | None = None
        stopping_reason = (
            "max_evaluations_reached" if self._max_evaluations is not None else "max_generations_reached"
        )
        threshold_hit = False

        for ind in init_inds:
            if self._current_evals(start_evals, local_evals) >= effective_max_evals:
                break
            ind.fitness, ind.fidelity = self._fitness_evaluator.evaluate(ind)
            ind.base_fitness = ind.fitness
            local_evals += 1
            if best_circuit is None or ind.fitness > best_circuit.fitness:
                best_circuit = ind
            if (
                fidelity_threshold is not None
                and best_circuit.fidelity is not None
                and best_circuit.fidelity >= fidelity_threshold
            ):
                stopping_reason = "fidelity_threshold_reached"
                threshold_hit = True
                break

        step_index = 0
        last_logged_eval = -1
        current_evals = self._current_evals(start_evals, local_evals)
        original_mutation_rate = getattr(self._mutation, "mutation_rate", 1.0)

        if self._observer and best_circuit is not None:
            self._observer.update(
                step_index,
                Population([best_circuit]),
                1.0,
                0.0,
                total_evaluations=current_evals,
            )
            last_logged_eval = current_evals

        if best_circuit is not None:
            try:
                self._mutation.mutation_rate = 1.0
                while (
                    not threshold_hit
                    and self._current_evals(start_evals, local_evals) < effective_max_evals
                ):
                    mutated_pop = self._mutation.mutate(Population([best_circuit]))
                    mutated_inds = mutated_pop.get_individuals()
                    if not mutated_inds:
                        continue
                    mutant = mutated_inds[0]

                    if mutant.fitness is None:
                        if self._current_evals(start_evals, local_evals) >= effective_max_evals:
                            break
                        mutant.fitness, mutant.fidelity = self._fitness_evaluator.evaluate(mutant)
                        mutant.base_fitness = mutant.fitness
                        local_evals += 1

                    if _is_better_circuit(mutant, best_circuit):
                        best_circuit = mutant

                    current_evals = self._current_evals(start_evals, local_evals)
                    if current_evals - last_logged_eval >= self._eval_log_interval:
                        step_index += 1
                        if self._observer:
                            self._observer.update(
                                step_index,
                                Population([best_circuit]),
                                1.0,
                                0.0,
                                total_evaluations=current_evals,
                            )
                        last_logged_eval = current_evals

                    if (
                        fidelity_threshold is not None
                        and best_circuit.fidelity is not None
                        and best_circuit.fidelity >= fidelity_threshold
                    ):
                        stopping_reason = "fidelity_threshold_reached"
                        threshold_hit = True
                        break
            finally:
                self._mutation.mutation_rate = original_mutation_rate

        if pbar and max_generations > 0:
            pbar.update(max_generations)

        current_evals = self._current_evals(start_evals, local_evals)
        phase_duration = time.time() - phase_start_time
        result_pop = Population([best_circuit]) if best_circuit is not None else Population()

        if self._observer and best_circuit is not None:
            if current_evals != last_logged_eval:
                step_index += 1
                self._observer.update(
                    step_index,
                    result_pop,
                    1.0,
                    0.0,
                    total_evaluations=current_evals,
                )
            self._observer.set_summary(
                duration_seconds=phase_duration,
                final_generation=step_index,
                total_evaluations=current_evals,
                stopping_reason=stopping_reason,
                best_circuit=best_circuit,
            )
            self._observer.save()  # type: ignore[no-untyped-call]

        return result_pop


class MemeticOnePlusOneESOptimizer(IOptimizer):
    """
    Baseline memético (1+1)-ES + COBYLA (Phase A estrutural 80% + Phase B polimento contínuo 20%),
    operando sob orçamento compartilhado via CountingFitnessEvaluator e propriedade única do observer.
    """

    def __init__(
        self,
        fitness_evaluator: IFitnessEvaluator,
        mutation: IMutationPopulation,
        observer: IProgressObserver,
        max_evaluations: int | None = None,
        phase_a_fraction: float | None = 0.80,
        cobyla_rhobeg: float | None = 0.25,
        cobyla_tol: float = 1e-4,
        eval_log_interval: int = 100,
    ) -> None:
        eff_frac = 0.80 if phase_a_fraction is None else float(phase_a_fraction)
        eff_rhobeg = 0.25 if cobyla_rhobeg is None else float(cobyla_rhobeg)
        if not (0.0 <= eff_frac <= 1.0):
            raise ValueError("phase_a_fraction deve estar em [0.0, 1.0].")
        if eff_rhobeg <= 0.0:
            raise ValueError("cobyla_rhobeg deve ser positivo.")
        self._fitness_evaluator = fitness_evaluator
        self._mutation = mutation
        self._observer = observer
        self._max_evaluations = max_evaluations
        self._phase_a_fraction = eff_frac
        self._cobyla_rhobeg = eff_rhobeg
        self._cobyla_tol = float(cobyla_tol)
        self._eval_log_interval = max(1, eval_log_interval)

    def _current_evals(self, start_evals: int | None, local_evals: int) -> int:
        if start_evals is not None and hasattr(self._fitness_evaluator, "call_count"):
            return int(self._fitness_evaluator.call_count) - start_evals
        return local_evals

    def run(
        self,
        initial_population: Population,
        max_generations: int,
        fidelity_threshold: float | None,
        pbar: Any = None,
    ) -> Population:
        phase_start_time = time.time()
        start_evals: int | None = (
            int(self._fitness_evaluator.call_count)
            if hasattr(self._fitness_evaluator, "call_count")
            else None
        )
        local_evals = 0

        init_inds = initial_population.get_individuals()
        effective_max_evals = (
            self._max_evaluations
            if self._max_evaluations is not None
            else max_generations * max(1, len(init_inds))
        )

        for ind in init_inds:
            _reset_circuit_eval_flags(ind)

        if effective_max_evals > 0 and len(init_inds) > effective_max_evals:
            init_inds = init_inds[:effective_max_evals]
        elif effective_max_evals <= 0:
            init_inds = []

        best_circuit: Circuit | None = None
        stopping_reason = (
            "max_evaluations_reached" if self._max_evaluations is not None else "max_generations_reached"
        )
        threshold_hit = False

        for ind in init_inds:
            if self._current_evals(start_evals, local_evals) >= effective_max_evals:
                break
            ind.fitness, ind.fidelity = self._fitness_evaluator.evaluate(ind)
            ind.base_fitness = ind.fitness
            local_evals += 1
            if _is_better_circuit(ind, best_circuit):
                best_circuit = ind
            if (
                fidelity_threshold is not None
                and best_circuit is not None
                and best_circuit.fidelity is not None
                and best_circuit.fidelity >= fidelity_threshold
            ):
                stopping_reason = "fidelity_threshold_reached"
                threshold_hit = True
                break

        step_index = 0
        last_logged_eval = -1
        current_evals = self._current_evals(start_evals, local_evals)

        if self._observer and best_circuit is not None:
            self._observer.update(
                step_index,
                Population([best_circuit]),
                1.0,
                0.0,
                total_evaluations=current_evals,
            )
            last_logged_eval = current_evals

        def _maybe_log() -> None:
            nonlocal step_index, last_logged_eval
            cur = self._current_evals(start_evals, local_evals)
            if cur - last_logged_eval >= self._eval_log_interval:
                step_index += 1
                if self._observer and best_circuit is not None:
                    self._observer.update(
                        step_index,
                        Population([best_circuit]),
                        1.0,
                        0.0,
                        total_evaluations=cur,
                    )
                last_logged_eval = cur

        def _run_es_until(eval_limit: int) -> None:
            nonlocal best_circuit, local_evals, threshold_hit, stopping_reason
            if best_circuit is None or threshold_hit:
                return
            original_mutation_rate = getattr(self._mutation, "mutation_rate", 1.0)
            try:
                self._mutation.mutation_rate = 1.0
                while (
                    not threshold_hit
                    and self._current_evals(start_evals, local_evals) < eval_limit
                ):
                    mutated_pop = self._mutation.mutate(Population([best_circuit]))
                    mutated_inds = mutated_pop.get_individuals()
                    if not mutated_inds:
                        continue
                    mutant = mutated_inds[0]

                    if mutant.fitness is None:
                        if self._current_evals(start_evals, local_evals) >= eval_limit:
                            break
                        mutant.fitness, mutant.fidelity = self._fitness_evaluator.evaluate(mutant)
                        mutant.base_fitness = mutant.fitness
                        local_evals += 1

                    if _is_better_circuit(mutant, best_circuit):
                        best_circuit = mutant

                    _maybe_log()

                    if (
                        fidelity_threshold is not None
                        and best_circuit is not None
                        and best_circuit.fidelity is not None
                        and best_circuit.fidelity >= fidelity_threshold
                    ):
                        stopping_reason = "fidelity_threshold_reached"
                        threshold_hit = True
                        break
            finally:
                self._mutation.mutation_rate = original_mutation_rate

        if best_circuit is not None and effective_max_evals > 0:
            phase_a_budget = min(
                effective_max_evals,
                max(0, round(self._phase_a_fraction * effective_max_evals)),
            )

            # Phase A: (1+1)-ES structural + step-size search
            _run_es_until(phase_a_budget)

            # Phase B: COBYLA continuous polish on incumbent rotation angles (or (1+1)-ES fallback)
            remaining_budget = effective_max_evals - self._current_evals(start_evals, local_evals)
            if not threshold_hit and remaining_budget > 0 and best_circuit is not None:
                template_circuit = best_circuit.copy()
                angle_refs = _extract_angle_refs(template_circuit)
                num_params = len(angle_refs)

                if num_params > 0 and remaining_budget > num_params + 1:
                    theta0 = np.array(
                        [
                            float(template_circuit.columns[c_i].gates[g_i].parameters[p_i])
                            for c_i, g_i, p_i in angle_refs
                        ],
                        dtype=float,
                    )

                    def _cobyla_objective(theta_vec: NDArray[np.float64]) -> float:
                        nonlocal best_circuit, local_evals, threshold_hit, stopping_reason
                        if self._current_evals(start_evals, local_evals) >= effective_max_evals:
                            raise _BudgetExhaustedStop()

                        candidate = _apply_angles_to_circuit(template_circuit, angle_refs, theta_vec)
                        candidate.fitness, candidate.fidelity = self._fitness_evaluator.evaluate(candidate)
                        candidate.base_fitness = candidate.fitness
                        local_evals += 1

                        if _is_better_circuit(candidate, best_circuit):
                            best_circuit = candidate

                        _maybe_log()

                        if (
                            fidelity_threshold is not None
                            and candidate.fidelity is not None
                            and candidate.fidelity >= fidelity_threshold
                        ):
                            stopping_reason = "fidelity_threshold_reached"
                            threshold_hit = True
                            raise _ThresholdReachedStop()

                        return -float(candidate.fitness)

                    try:
                        minimize(
                            _cobyla_objective,
                            theta0,
                            method="COBYLA",
                            options={
                                "maxiter": remaining_budget,
                                "rhobeg": self._cobyla_rhobeg,
                                "tol": self._cobyla_tol,
                            },
                        )
                    except (_BudgetExhaustedStop, _ThresholdReachedStop):
                        pass

                # Guard 1 + budget parity: if m==0, remaining_budget <= m+1, or COBYLA finished early,
                # continue (1+1)-ES mutations for the remaining evaluation budget.
                if not threshold_hit and self._current_evals(start_evals, local_evals) < effective_max_evals:
                    _run_es_until(effective_max_evals)

            if best_circuit is not None:
                _wrap_circuit_angles_once(best_circuit)

        if pbar and max_generations > 0:
            pbar.update(max_generations)

        current_evals = self._current_evals(start_evals, local_evals)
        phase_duration = time.time() - phase_start_time
        result_pop = Population([best_circuit]) if best_circuit is not None else Population()

        if self._observer and best_circuit is not None:
            if current_evals != last_logged_eval:
                step_index += 1
                self._observer.update(
                    step_index,
                    result_pop,
                    1.0,
                    0.0,
                    total_evaluations=current_evals,
                )
            self._observer.set_summary(
                duration_seconds=phase_duration,
                final_generation=step_index,
                total_evaluations=current_evals,
                stopping_reason=stopping_reason,
                best_circuit=best_circuit,
            )
            self._observer.save()  # type: ignore[no-untyped-call]

        return result_pop


class FixedAnsatzVQEBaseline(IOptimizer):
    """
    Baseline de ansatz hardware-eficiente fixo (HEA_COBYLA) com L=2n camadas alternadas
    RY / RZ / CX escalonados em topologia linear (6n+2 colunas disjuntas por qubit,
    m=2n(2n+1) parâmetros) e política multi-start COBYLA sob orçamento pareado.
    """

    def __init__(
        self,
        fitness_evaluator: IFitnessEvaluator,
        observer: IProgressObserver,
        num_qubits: int = 4,
        num_layers: int | None = None,
        max_evaluations: int | None = None,
        cobyla_rhobeg: float | None = 0.5,
        cobyla_tol: float = 1e-4,
        eval_log_interval: int = 100,
    ) -> None:
        if num_qubits < 2:
            raise ValueError("FixedAnsatzVQEBaseline requer num_qubits >= 2.")
        eff_layers = 2 * num_qubits if num_layers is None else int(num_layers)
        if eff_layers <= 0:
            raise ValueError("num_layers deve ser positivo.")
        eff_rhobeg = 0.5 if cobyla_rhobeg is None else float(cobyla_rhobeg)
        if eff_rhobeg <= 0.0:
            raise ValueError("cobyla_rhobeg deve ser positivo.")
        self._fitness_evaluator = fitness_evaluator
        self._observer = observer
        self._num_qubits = num_qubits
        self._num_layers = eff_layers
        self._max_evaluations = max_evaluations
        self._cobyla_rhobeg = eff_rhobeg
        self._cobyla_tol = float(cobyla_tol)
        self._eval_log_interval = max(1, eval_log_interval)

    @staticmethod
    def build_hea_circuit(
        num_qubits: int,
        num_layers: int | None = None,
        angles: Sequence[float] | NDArray[np.float64] | None = None,
    ) -> Circuit:
        """
        Constrói o ansatz HEA hardware-nativo em colunas estritamente disjuntas por qubit:
        L blocos de (coluna RY + coluna RZ + coluna CX linear escalonada) + bloco final (RY + RZ).
        Para L=2n, produz exatamente 6n+2 colunas (<= 10n) e 2n(2n+1) parâmetros contínuos.
        """
        if num_qubits < 2:
            raise ValueError("build_hea_circuit requer num_qubits >= 2.")
        layers = 2 * num_qubits if num_layers is None else int(num_layers)
        if layers <= 0:
            raise ValueError("num_layers deve ser positivo.")
        expected_params = 2 * num_qubits * (layers + 1)
        if angles is None:
            theta_vals = [0.0] * expected_params
        else:
            if len(angles) != expected_params:
                raise ValueError(
                    f"Esperado {expected_params} ângulos para n={num_qubits}, L={layers}; recebido {len(angles)}."
                )
            theta_vals = [float(a) for a in angles]

        idx = 0
        columns: list[Column] = []

        def _append_ry_rz_pair() -> None:
            nonlocal idx
            ry_gates = []
            for q in range(num_qubits):
                ry_gates.append(Gate(RYGate, [q], [theta_vals[idx]]))
                idx += 1
            columns.append(Column(ry_gates))

            rz_gates = []
            for q in range(num_qubits):
                rz_gates.append(Gate(RZGate, [q], [theta_vals[idx]]))
                idx += 1
            columns.append(Column(rz_gates))

        for layer_idx in range(layers):
            _append_ry_rz_pair()
            start_q = 0 if layer_idx % 2 == 0 else 1
            cx_gates = [
                Gate(CXGate, [q, q + 1], [])
                for q in range(start_q, num_qubits - 1, 2)
            ]
            if not cx_gates:
                cx_gates = [Gate(IGate, [q], []) for q in range(num_qubits)]
            columns.append(Column(cx_gates))

        _append_ry_rz_pair()
        return Circuit(count_qubits=num_qubits, columns=columns)

    def _current_evals(self, start_evals: int | None, local_evals: int) -> int:
        if start_evals is not None and hasattr(self._fitness_evaluator, "call_count"):
            return int(self._fitness_evaluator.call_count) - start_evals
        return local_evals

    def run(
        self,
        initial_population: Population,
        max_generations: int,
        fidelity_threshold: float | None,
        pbar: Any = None,
    ) -> Population:
        phase_start_time = time.time()
        start_evals: int | None = (
            int(self._fitness_evaluator.call_count)
            if hasattr(self._fitness_evaluator, "call_count")
            else None
        )
        local_evals = 0

        init_inds = initial_population.get_individuals()
        effective_num_qubits = init_inds[0].count_qubits if init_inds else self._num_qubits
        effective_layers = (
            self._num_layers
            if init_inds and effective_num_qubits == self._num_qubits
            else (
                2 * effective_num_qubits
                if self._num_layers == 2 * self._num_qubits
                else self._num_layers
            )
        )
        effective_max_evals = (
            self._max_evaluations
            if self._max_evaluations is not None
            else max_generations * max(1, len(init_inds))
        )

        template = self.build_hea_circuit(effective_num_qubits, num_layers=effective_layers)
        angle_refs = _extract_angle_refs(template)
        num_params = len(angle_refs)

        best_circuit: Circuit | None = None
        stopping_reason = (
            "max_evaluations_reached" if self._max_evaluations is not None else "max_generations_reached"
        )
        threshold_hit = False
        step_index = 0
        last_logged_eval = -1

        def _evaluate_theta(theta_vec: NDArray[np.float64]) -> float:
            nonlocal best_circuit, local_evals, threshold_hit, stopping_reason, step_index, last_logged_eval
            if self._current_evals(start_evals, local_evals) >= effective_max_evals:
                raise _BudgetExhaustedStop()

            candidate = _apply_angles_to_circuit(template, angle_refs, theta_vec)
            candidate.fitness, candidate.fidelity = self._fitness_evaluator.evaluate(candidate)
            candidate.base_fitness = candidate.fitness
            local_evals += 1

            if _is_better_circuit(candidate, best_circuit):
                best_circuit = candidate

            cur = self._current_evals(start_evals, local_evals)
            if last_logged_eval < 0 or cur - last_logged_eval >= self._eval_log_interval:
                if last_logged_eval >= 0:
                    step_index += 1
                if self._observer and best_circuit is not None:
                    self._observer.update(
                        step_index,
                        Population([best_circuit]),
                        0.0,
                        0.0,
                        total_evaluations=cur,
                    )
                last_logged_eval = cur

            if (
                fidelity_threshold is not None
                and candidate.fidelity is not None
                and candidate.fidelity >= fidelity_threshold
            ):
                stopping_reason = "fidelity_threshold_reached"
                threshold_hit = True
                raise _ThresholdReachedStop()

            return -float(candidate.fitness)

        while not threshold_hit and self._current_evals(start_evals, local_evals) < effective_max_evals:
            remaining = effective_max_evals - self._current_evals(start_evals, local_evals)
            theta0 = np.random.uniform(0.0, 2.0 * math.pi, size=num_params)
            if remaining <= num_params + 1:
                try:
                    _evaluate_theta(theta0)
                except (_BudgetExhaustedStop, _ThresholdReachedStop):
                    break
            else:
                try:
                    minimize(
                        _evaluate_theta,
                        theta0,
                        method="COBYLA",
                        options={
                            "maxiter": remaining,
                            "rhobeg": self._cobyla_rhobeg,
                            "tol": self._cobyla_tol,
                        },
                    )
                except (_BudgetExhaustedStop, _ThresholdReachedStop):
                    break

        if best_circuit is not None:
            _wrap_circuit_angles_once(best_circuit)

        if pbar and max_generations > 0:
            pbar.update(max_generations)

        current_evals = self._current_evals(start_evals, local_evals)
        phase_duration = time.time() - phase_start_time
        result_pop = Population([best_circuit]) if best_circuit is not None else Population()

        if self._observer and best_circuit is not None:
            if current_evals != last_logged_eval:
                step_index += 1
                self._observer.update(
                    step_index,
                    result_pop,
                    0.0,
                    0.0,
                    total_evaluations=current_evals,
                )
            self._observer.set_summary(
                duration_seconds=phase_duration,
                final_generation=step_index,
                total_evaluations=current_evals,
                stopping_reason=stopping_reason,
                best_circuit=best_circuit,
            )
            self._observer.save()  # type: ignore[no-untyped-call]

        return result_pop
