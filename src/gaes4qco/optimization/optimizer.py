from typing import Any, Optional
import logging
import time

import numpy as np

from analysis.distance_metrics import LevenshteinCircuitDistance
from evolutionary_algorithm.interfaces import (
    IMutationPopulation,
    IPopulationCrossover,
    ISelectionStrategy,
)
from evolutionary_algorithm.population import Population
from evolutionary_algorithm.rate_adapter import IRateAdapter
from .interfaces import (
    IFitnessEvaluator,
    IFitnessShaper,
    IOptimizer,
    IProgressObserver,
)


class Optimizer(IOptimizer):
    """
    O motor do Algoritmo Genético, implementando um modelo (μ + λ) com elitismo
    e mutação forçada para garantir a diversidade.
    """

    def __init__(
        self,
        fitness_evaluator: IFitnessEvaluator,
        parent_selection: ISelectionStrategy,
        survivor_selection: ISelectionStrategy,
        crossover: IPopulationCrossover,
        mutation: IMutationPopulation,
        rate_adapter: IRateAdapter,
        fitness_shaper: IFitnessShaper,
        observer: IProgressObserver,
        max_evaluations: Optional[int] = None,
    ) -> None:
        self._fitness_evaluator = fitness_evaluator
        self._parent_selection = parent_selection
        self._survivor_selection = survivor_selection
        self._crossover = crossover
        self._mutation = mutation
        self._rate_adapter = rate_adapter
        self._fitness_shaper = fitness_shaper
        self._observer = observer
        self._max_evaluations = max_evaluations
        self._total_evaluations = 0

    def _current_evals(self, start_evals: Optional[int]) -> int:
        if start_evals is not None and hasattr(self._fitness_evaluator, "call_count"):
            return int(self._fitness_evaluator.call_count) - start_evals
        return self._total_evaluations

    def _budget_exhausted(self, start_evals: Optional[int]) -> bool:
        return self._max_evaluations is not None and self._current_evals(start_evals) >= self._max_evaluations

    @staticmethod
    def _summarize_xover_stats(
        xover_fid_sum: float,
        xover_fid_count: int,
        mut_only_fid_sum: float,
        mut_only_fid_count: int,
        xover_parent_delta_sum: float,
        xover_parent_delta_count: int,
        mut_parent_delta_sum: float,
        mut_parent_delta_count: int,
    ) -> dict[str, Any]:
        mean_xover_fid = (xover_fid_sum / xover_fid_count) if xover_fid_count > 0 else None
        mean_mut_only_fid = (mut_only_fid_sum / mut_only_fid_count) if mut_only_fid_count > 0 else None
        xover_vs_mut = (
            (mean_xover_fid - mean_mut_only_fid)
            if (mean_xover_fid is not None and mean_mut_only_fid is not None)
            else None
        )
        return {
            "mean_crossover_offspring_fidelity": mean_xover_fid,
            "mean_mutation_only_offspring_fidelity": mean_mut_only_fid,
            "crossover_delta_fid": (
                (xover_parent_delta_sum / xover_parent_delta_count)
                if xover_parent_delta_count > 0
                else None
            ),
            "mutation_only_delta_fid": (
                (mut_parent_delta_sum / mut_parent_delta_count)
                if mut_parent_delta_count > 0
                else None
            ),
            "crossover_vs_mutation_delta_fid": xover_vs_mut,
            "crossover_offspring_count": xover_fid_count,
            "mutation_only_offspring_count": mut_only_fid_count,
        }

    def _collect_telemetry(
        self,
        population: Population,
        structural_diversity: Optional[float],
        crossover_delta_stats: dict[str, Any],
    ) -> dict[str, Any]:
        d_skel = (
            population.calculate_skeleton_diversity()
            if hasattr(population, "calculate_skeleton_diversity")
            else LevenshteinCircuitDistance.calculate_skeleton_diversity(population)
        )
        sigmas = [
            float(ss.sigma)
            for ind in population.get_individuals()
            for col in ind.columns
            for gate in col.get_gates()
            if gate.steps_sizes
            for ss in gate.steps_sizes
        ]
        sigma_quantiles: Optional[dict[str, float | int]] = None
        if sigmas:
            q_vals = np.quantile(sigmas, [0.0, 0.25, 0.5, 0.75, 1.0])
            sigma_quantiles = {
                "min": float(q_vals[0]),
                "q25": float(q_vals[1]),
                "median": float(q_vals[2]),
                "q75": float(q_vals[3]),
                "max": float(q_vals[4]),
                "count": len(sigmas),
            }

        telemetry: dict[str, Any] = {
            "d_5dec": structural_diversity,
            "skeleton_diversity": d_skel,
            "d_skel": d_skel,
            "sigma_quantiles": sigma_quantiles,
            "crossover_vs_mutation_delta_fid": crossover_delta_stats["crossover_vs_mutation_delta_fid"],
            "crossover_stats": crossover_delta_stats,
        }

        if hasattr(self._mutation, "get_telemetry"):
            mut_tel = self._mutation.get_telemetry()
            if isinstance(mut_tel, dict):
                telemetry["ucb1_arm_shares"] = mut_tel.get("arm_shares", {})
                telemetry["ucb1_mean_rewards"] = mut_tel.get("arm_mean_rewards", {})
                telemetry["operator_cx_deltas"] = mut_tel.get("arm_cx_deltas", {})
                telemetry["mutation_arm_counts"] = mut_tel.get("arm_counts", {})
                telemetry["mutation_total_applications"] = mut_tel.get("total_applications", 0)

        if hasattr(self._fitness_shaper, "get_telemetry"):
            shaper_tel = self._fitness_shaper.get_telemetry()
            if isinstance(shaper_tel, dict) and shaper_tel:
                telemetry["fraction_shared"] = shaper_tel.get("fraction_shared", 0.0)
                telemetry["mean_niche_count"] = shaper_tel.get("mean_niche_count", 0.0)
                telemetry["max_niche_count"] = shaper_tel.get("max_niche_count", 0.0)

        return telemetry

    def run(
        self,
        initial_population: Population,
        max_generations: int,
        fidelity_threshold: Optional[float],
        pbar=None,
    ) -> Population:
        phase_start_time = time.time()
        self._total_evaluations = 0
        start_evals: Optional[int] = (
            int(self._fitness_evaluator.call_count)
            if hasattr(self._fitness_evaluator, "call_count")
            else None
        )

        for ind in initial_population.get_individuals():
            ind.fitness = None
            ind.base_fitness = None
            ind.fidelity = None

        current_population = initial_population
        stopping_reason = "max_generations_reached"
        gen = -1
        mutation_rate = 0.0
        crossover_rate = 0.0
        xover_fid_sum = 0.0
        xover_fid_count = 0
        mut_only_fid_sum = 0.0
        mut_only_fid_count = 0
        xover_parent_delta_sum = 0.0
        xover_parent_delta_count = 0
        mut_parent_delta_sum = 0.0
        mut_parent_delta_count = 0

        logging.info("Evaluating initial population...")
        self._evaluate_population(current_population, start_evals=start_evals)

        if self._budget_exhausted(start_evals):
            stopping_reason = "max_evaluations_reached"
            if pbar and max_generations > 0:
                pbar.update(max_generations)
        else:
            for gen in range(max_generations):
                if pbar:
                    pbar.update(1)

                mutation_rate = getattr(self._mutation, "mutation_rate", 0.0)
                crossover_rate = getattr(self._crossover, "crossover_rate", 0.0)
                is_log_gen = (gen == 0 or gen % 25 == 0)
                rate_adapter_impl = getattr(self._rate_adapter, "_decorated", self._rate_adapter)
                need_div = bool(getattr(rate_adapter_impl, "requires_diversity", True)) or is_log_gen
                current_diversity = (
                    current_population.calculate_structural_diversity() if need_div else None
                )
                telemetry = (
                    self._collect_telemetry(
                        current_population,
                        structural_diversity=current_diversity,
                        crossover_delta_stats=self._summarize_xover_stats(
                            xover_fid_sum, xover_fid_count,
                            mut_only_fid_sum, mut_only_fid_count,
                            xover_parent_delta_sum, xover_parent_delta_count,
                            mut_parent_delta_sum, mut_parent_delta_count,
                        ),
                    )
                    if is_log_gen
                    else None
                )
                if self._observer:
                    self._observer.update(
                        gen,
                        current_population,
                        mutation_rate,
                        crossover_rate,
                        total_evaluations=self._current_evals(start_evals),
                        structural_diversity=current_diversity,
                        telemetry=telemetry,
                    )

                # 1. Adaptação de Taxas
                current_rates = self._rate_adapter.adapt(
                    current_diversity if current_diversity is not None else 0.0
                )
                self._crossover.crossover_rate = current_rates.crossover_rate
                self._mutation.mutation_rate = current_rates.mutation_rate

                # 2. Seleção de Pais
                parent_population = self._parent_selection.select(current_population)
                parent_fids = [
                    float(ind.fidelity)
                    for ind in parent_population.get_individuals()
                    if ind.fidelity is not None
                ]
                mean_parent_fid = (sum(parent_fids) / len(parent_fids)) if parent_fids else None

                # 3. Crossover (separa filhos de pais não modificados)
                offspring_from_crossover, unmodified_parents = self._crossover.run(parent_population)
                unmod_fids = [
                    float(ind.fidelity)
                    for ind in unmodified_parents.get_individuals()
                    if ind.fidelity is not None
                ]
                mean_unmod_fid = (sum(unmod_fids) / len(unmod_fids)) if unmod_fids else None

                # 4. Mutação Forçada (100% de taxa) nos pais não cruzados
                forced_mutation_rate_backup = self._mutation.mutation_rate
                self._mutation.mutation_rate = 1.0
                mutated_clones = self._mutation.mutate(unmodified_parents)
                self._mutation.mutation_rate = forced_mutation_rate_backup

                # 5. Mutação Normal (taxa da geração) nos filhos do crossover
                mutated_offspring = self._mutation.mutate(offspring_from_crossover)

                # 6. Avalia apenas os novos indivíduos (respeitando max_evaluations)
                newly_created = Population(
                    mutated_clones.get_individuals() + mutated_offspring.get_individuals()
                )
                self._evaluate_population(newly_created, start_evals=start_evals)

                clones_fids = [
                    float(ind.fidelity)
                    for ind in mutated_clones.get_individuals()
                    if ind.fidelity is not None
                ]
                xover_fids = [
                    float(ind.fidelity)
                    for ind in mutated_offspring.get_individuals()
                    if ind.fidelity is not None
                ]
                mut_only_fid_sum += sum(clones_fids)
                mut_only_fid_count += len(clones_fids)
                xover_fid_sum += sum(xover_fids)
                xover_fid_count += len(xover_fids)
                if mean_parent_fid is not None and xover_fids:
                    xover_parent_delta_sum += sum(f - mean_parent_fid for f in xover_fids)
                    xover_parent_delta_count += len(xover_fids)
                if mean_unmod_fid is not None and clones_fids:
                    mut_parent_delta_sum += sum(f - mean_unmod_fid for f in clones_fids)
                    mut_parent_delta_count += len(clones_fids)

                evaluated_new = [
                    ind for ind in newly_created.get_individuals() if ind.fitness is not None
                ]
                combined_population = Population(
                    current_population.get_individuals() + evaluated_new
                )

                # 7. Aplica o shaper nos filhos antes da seleção
                self._fitness_shaper.shape(combined_population)

                # 8. Seleção de Sobreviventes: (μ + λ)
                current_population = self._survivor_selection.select(combined_population)

                if fidelity_threshold:
                    best_ind = current_population.get_fittest()
                    if best_ind and best_ind.fidelity is not None and best_ind.fidelity >= fidelity_threshold:
                        logging.info(
                            f"-> Fidelity threshold {fidelity_threshold} reached at generation {gen}."
                        )
                        stopping_reason = "fidelity_threshold_reached"

                        if pbar:
                            pbar.update(max_generations - gen - 1)
                        break

                if self._budget_exhausted(start_evals):
                    logging.info(
                        f"-> Max evaluations {self._max_evaluations} reached at generation {gen}."
                    )
                    stopping_reason = "max_evaluations_reached"
                    if pbar:
                        pbar.update(max_generations - gen - 1)
                    break

        final_gen_index = max_generations if stopping_reason == "max_generations_reached" else gen + 1
        phase_duration = time.time() - phase_start_time
        total_evals = self._current_evals(start_evals)

        if self._observer:
            final_diversity = current_population.calculate_structural_diversity()
            final_telemetry = self._collect_telemetry(
                current_population,
                structural_diversity=final_diversity,
                crossover_delta_stats=self._summarize_xover_stats(
                    xover_fid_sum, xover_fid_count,
                    mut_only_fid_sum, mut_only_fid_count,
                    xover_parent_delta_sum, xover_parent_delta_count,
                    mut_parent_delta_sum, mut_parent_delta_count,
                ),
            )
            self._observer.update(
                final_gen_index,
                current_population,
                mutation_rate,
                crossover_rate,
                total_evaluations=total_evals,
                structural_diversity=final_diversity,
                telemetry=final_telemetry,
            )
            best_circuit = current_population.get_fittest()
            if best_circuit:
                self._observer.set_summary(
                    duration_seconds=phase_duration,
                    final_generation=final_gen_index,
                    total_evaluations=total_evals,
                    stopping_reason=stopping_reason,
                    best_circuit=best_circuit,
                )
                self._observer.save()

        return current_population

    def _evaluate_population(self, population: Population, start_evals: Optional[int] = None) -> None:
        evaluated_count = 0
        for individual in population.get_individuals():
            if individual.fitness is not None:
                continue
            if self._budget_exhausted(start_evals):
                break

            evaluated_count += 1
            individual.fitness, individual.fidelity = self._fitness_evaluator.evaluate(individual)
            individual.base_fitness = individual.fitness
            self._total_evaluations += 1

        if evaluated_count > 0:
            logging.debug(f"Evaluated {evaluated_count} new individuals.")
