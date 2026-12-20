from collections import deque
import math
import random
from typing import Any, Dict, List, Optional

from optimization.interfaces import IFitnessEvaluator
from quantum_circuit.circuit import Circuit, Column
from quantum_circuit.gate_factory import GateFactory
from shared.value_objects import StepSize

from .interfaces import IMutationPopulation, IMutationStrategy
from .population import Population


def _reset_evaluation_flags(circuit: Circuit):
    """Reseta os flags de um circuito para forçar a reavaliação e recalcular caches."""
    circuit.fitness = None
    circuit.base_fitness = None
    circuit.fidelity = None


class RandomMutationSelector(IMutationPopulation):
    def __init__(
            self,
            mutation_strategies: List[IMutationStrategy],
            mutation_rate: float
    ):
        self._strategies = mutation_strategies
        self.mutation_rate = mutation_rate
        self._counts: Dict[str, int] = {s.__class__.__name__: 0 for s in self._strategies}
        self._cx_deltas: Dict[str, float] = {s.__class__.__name__: 0.0 for s in self._strategies}
        self._total_applications: int = 0

    def mutate(self, population: Population) -> Population:
        mutated_individuals = []
        for circuit in population.get_individuals():
            if random.random() < self.mutation_rate:
                individual_copy = circuit.copy()
                applicable_strategies = [s for s in self._strategies if s.can_apply(individual_copy)]
                if applicable_strategies:
                    strategy: IMutationStrategy = random.choice(applicable_strategies)
                    pre_cx = individual_copy.get_cx_count()
                    mutated_circuit = strategy.mutate_individual(individual_copy)
                    post_cx = mutated_circuit.get_cx_count()
                    strategy_name = strategy.__class__.__name__
                    self._counts[strategy_name] = self._counts.get(strategy_name, 0) + 1
                    self._cx_deltas[strategy_name] = self._cx_deltas.get(strategy_name, 0.0) + float(post_cx - pre_cx)
                    self._total_applications += 1
                    mutated_individuals.append(mutated_circuit)
                else:
                    mutated_individuals.append(circuit)
            else:
                mutated_individuals.append(circuit)
        return Population(mutated_individuals)

    def get_telemetry(self) -> Dict[str, Any]:
        """Retorna telemetria acumulada de aplicações por operador e deriva de CX."""
        total = self._total_applications
        return {
            "arm_counts": dict(self._counts),
            "arm_shares": {
                name: (count / total if total > 0 else 0.0)
                for name, count in self._counts.items()
            },
            "arm_mean_rewards": {name: 0.0 for name in self._counts},
            "arm_cx_deltas": {
                name: (self._cx_deltas[name] / self._counts[name] if self._counts[name] > 0 else 0.0)
                for name in self._counts
            },
            "total_applications": total,
        }


class BanditMutationSelector(IMutationPopulation):
    def __init__(
        self,
        mutation_strategies: List[IMutationStrategy],
        mutation_rate: float,
        fitness_evaluator: IFitnessEvaluator
    ):
        self._strategies = mutation_strategies
        self.mutation_rate = mutation_rate
        self._fitness_evaluator = fitness_evaluator
        self._rewards = {s.__class__.__name__: 0.0 for s in self._strategies}
        self._counts = {s.__class__.__name__: 0 for s in self._strategies}
        self._cx_deltas: Dict[str, float] = {s.__class__.__name__: 0.0 for s in self._strategies}
        self._total_applications = 0

    def _select_strategy(self, individual: Circuit) -> IMutationStrategy:
        applicable_strategies = [s for s in self._strategies if s.can_apply(individual)]
        if not applicable_strategies:
            raise RuntimeError("Nenhuma estratégia de mutação aplicável encontrada.")

        untried_strategies = [s for s in applicable_strategies if self._counts[s.__class__.__name__] == 0]
        if untried_strategies:
            return random.choice(untried_strategies)

        n = self._total_applications
        ucb_scores = {}
        for s in applicable_strategies:
            name = s.__class__.__name__
            avg_reward = self._rewards[name] / self._counts[name]
            exploration_term = math.sqrt((2 * math.log(n)) / self._counts[name])
            ucb_scores[name] = avg_reward + exploration_term

        best_strategy_name = max(ucb_scores, key=ucb_scores.get)
        return next(s for s in applicable_strategies if s.__class__.__name__ == best_strategy_name)

    def mutate(self, population: Population) -> Population:
        mutated_individuals = []
        for circuit in population.get_individuals():
            if random.random() < self.mutation_rate:
                individual_copy = circuit.copy()
                strategy = self._select_strategy(individual_copy)

                if individual_copy.fidelity is None or individual_copy.base_fitness is None:
                    individual_copy.fitness, individual_copy.fidelity = self._fitness_evaluator.evaluate(
                        individual_copy
                    )
                    individual_copy.base_fitness = individual_copy.fitness

                original_fitness = individual_copy.base_fitness
                pre_cx = individual_copy.get_cx_count()

                mutated_circuit = strategy.mutate_individual(individual_copy)
                post_cx = mutated_circuit.get_cx_count()
                if mutated_circuit.fidelity is None or mutated_circuit.fitness is None:
                    mutated_circuit.fitness, mutated_circuit.fidelity = self._fitness_evaluator.evaluate(
                        mutated_circuit
                    )
                    mutated_circuit.base_fitness = mutated_circuit.fitness

                post_fitness = (
                    mutated_circuit.base_fitness
                    if mutated_circuit.base_fitness is not None
                    else mutated_circuit.fitness
                )
                reward = post_fitness - original_fitness
                strategy_name = strategy.__class__.__name__
                self._counts[strategy_name] += 1
                self._rewards[strategy_name] += reward
                self._cx_deltas[strategy_name] = self._cx_deltas.get(strategy_name, 0.0) + float(post_cx - pre_cx)
                self._total_applications += 1

                mutated_individuals.append(mutated_circuit)
            else:
                mutated_individuals.append(circuit)
        return Population(mutated_individuals)

    def get_telemetry(self) -> Dict[str, Any]:
        """Retorna telemetria UCB1 acumulada: contagens, frações, recompensas médias e deriva de CX."""
        total = self._total_applications
        return {
            "arm_counts": dict(self._counts),
            "arm_shares": {
                name: (count / total if total > 0 else 0.0)
                for name, count in self._counts.items()
            },
            "arm_mean_rewards": {
                name: (self._rewards[name] / self._counts[name] if self._counts[name] > 0 else 0.0)
                for name in self._counts
            },
            "arm_cx_deltas": {
                name: (self._cx_deltas[name] / self._counts[name] if self._counts[name] > 0 else 0.0)
                for name in self._counts
            },
            "total_applications": total,
        }


class SwapColumnsMutation(IMutationStrategy):
    def can_apply(self, circuit: Circuit) -> bool:
        return circuit.depth > 1

    def mutate_individual(self, circuit: Circuit) -> Circuit:
        col1_idx, col2_idx = random.sample(range(circuit.depth), 2)
        circuit.columns[col1_idx], circuit.columns[col2_idx] = \
            circuit.columns[col2_idx], circuit.columns[col1_idx]
        _reset_evaluation_flags(circuit)
        return circuit


class SingleGateFlipMutation(IMutationStrategy):
    def __init__(self, gate_factory: GateFactory, use_evolutionary_strategy: bool):
        self._gate_factory = gate_factory
        self.use_evolutionary_strategy = use_evolutionary_strategy

    def can_apply(self, circuit: Circuit) -> bool:
        return any(col.gates for col in circuit.columns)

    def mutate_individual(self, circuit: Circuit) -> Circuit:
        non_empty_cols = [(i, col) for i, col in enumerate(circuit.columns) if col.gates]
        col_idx, target_col = random.choice(non_empty_cols)
        gate_idx_to_remove = random.randrange(len(target_col.gates))
        removed_gate = target_col.gates.pop(gate_idx_to_remove)
        new_gate = self._gate_factory.build_gate(removed_gate.qubits, self.use_evolutionary_strategy)
        target_col.add_gate(new_gate)
        circuit.columns[col_idx] = target_col
        _reset_evaluation_flags(circuit)
        return circuit


class ChangeDepthMutation(IMutationStrategy):
    def __init__(self, min_depth: int, max_depth: int, gate_factory: GateFactory, use_evolutionary_strategy: bool):
        # Define valores padrão seguros caso a configuração seja None
        self.min_depth = min_depth if min_depth is not None else 4
        self.max_depth = max_depth if max_depth is not None else 40
        self._gate_factory = gate_factory
        self.use_evolutionary_strategy = use_evolutionary_strategy

    def can_apply(self, individual: Circuit) -> bool:
        return True

    def mutate_individual(self, circuit: Circuit) -> Circuit:
        random_gauss = random.gauss(0, 1)
        change = math.ceil(random_gauss) if random.random() < 0.5 else math.floor(random_gauss)
        if change == 0:
            change = random.choice([-1, 1])

        new_depth = circuit.depth + change
        new_depth = max(self.min_depth, min(new_depth, self.max_depth))

        actual_change = new_depth - circuit.depth

        if actual_change < 0:
            for _ in range(abs(actual_change)):
                if circuit.columns:
                    circuit.columns.pop(random.randrange(len(circuit.columns)))
        elif actual_change > 0:
            for _ in range(actual_change):
                new_column = Column()
                qubits_free = list(range(circuit.count_qubits))
                while qubits_free:
                    try:
                        new_gate = self._gate_factory.build_gate(qubits_free, self.use_evolutionary_strategy)
                        new_column.add_gate(new_gate)
                        for q in new_gate.qubits:
                            qubits_free.remove(q)
                    except ValueError:
                        break
                circuit.columns.append(new_column)
        if actual_change != 0:
            _reset_evaluation_flags(circuit)
        return circuit


class GateParameterMutation(IMutationStrategy):
    def __init__(
        self,
        fitness_evaluator: IFitnessEvaluator,
        c_factor: Optional[float],
        use_evolutionary_strategy: bool,
        fixed_angle_sigma: Optional[float] = None,
    ):
        if fixed_angle_sigma is not None and (
            isinstance(fixed_angle_sigma, bool)
            or not math.isfinite(float(fixed_angle_sigma))
            or fixed_angle_sigma <= 0
        ):
            raise ValueError("fixed_angle_sigma deve ser positivo quando fornecido.")
        self._fitness_evaluator = fitness_evaluator
        self._c_factor = c_factor
        self.use_evolutionary_strategy = use_evolutionary_strategy
        self._fixed_angle_sigma = fixed_angle_sigma

    def can_apply(self, circuit: Circuit) -> bool:
        return any(gate.parameters for col in circuit.columns for gate in col.get_gates())

    def mutate_individual(self, circuit: Circuit) -> Circuit:
        mutable_params = [
            (i_col, i_gate, i_param)
            for i_col, col in enumerate(circuit.columns)
            for i_gate, gate in enumerate(col.get_gates())
            for i_param in range(len(gate.parameters))
        ]
        if not mutable_params:
            return circuit

        i_col, i_gate, i_param = random.choice(mutable_params)
        target_gate = circuit.columns[i_col].gates[i_gate]

        if self.use_evolutionary_strategy:
            if not target_gate.steps_sizes or len(target_gate.steps_sizes) != len(target_gate.parameters):
                target_gate.steps_sizes = [StepSize() for _ in target_gate.parameters]

        if target_gate.steps_sizes and i_param < len(target_gate.steps_sizes):
            if circuit.fidelity is None or circuit.base_fitness is None:
                circuit.fitness, circuit.fidelity = self._fitness_evaluator.evaluate(circuit)
                circuit.base_fitness = circuit.fitness
            original_fitness = circuit.base_fitness

            step_size = target_gate.steps_sizes[i_param]
            change = random.gauss(0, step_size.sigma)
            target_gate.parameters[i_param] = (target_gate.parameters[i_param] + change) % (2 * math.pi)

            _reset_evaluation_flags(circuit)

            circuit.fitness, circuit.fidelity = self._fitness_evaluator.evaluate(circuit)
            circuit.base_fitness = circuit.fitness
            mutated_fitness = circuit.base_fitness

            success = mutated_fitness > original_fitness
            step_size.history.append(int(success))
            if len(step_size.history) > step_size.history_len:
                step_size.history.pop(0)

            success_rate = sum(step_size.history) / len(step_size.history)
            if success_rate > 1/5:
                step_size.sigma /= self._c_factor
            elif success_rate < 1/5:
                step_size.sigma *= self._c_factor
        else:
            sigma = self._fixed_angle_sigma if self._fixed_angle_sigma is not None else (math.pi / 4)
            change = random.gauss(0, sigma)
            target_gate.parameters[i_param] = (target_gate.parameters[i_param] + change) % (2 * math.pi)
            _reset_evaluation_flags(circuit)

        return circuit


class SwapControlTargetMutation(IMutationStrategy):
    CONTROL_GATE_NAMES = {
        "CXGate",
        "CZGate",
        "CYGate",
        "DCXGate",
        "ECRGate",
        "CHGate",
        "RCCXGate",
        "CPhaseGate",
        "CUGate",
        "CU1Gate",
        "CU3Gate",
    }

    @staticmethod
    def _get_num_controls(gate_class):
        name = gate_class.__name__
        if name in {
            "CXGate",
            "CZGate",
            "CYGate",
            "DCXGate",
            "ECRGate",
            "CHGate",
            "CPhaseGate",
            "CUGate",
            "CU1Gate",
            "CU3Gate",
        }:
            return 1
        if name == "RCCXGate":
            return 2
        return 0

    def can_apply(self, circuit: Circuit) -> bool:
        return any(self._get_num_controls(g.gate_class) > 0 for c in circuit.columns for g in c.get_gates())

    def mutate_individual(self, circuit: Circuit) -> Circuit:
        mutable_gates = [
            (i_col, i_gate, self._get_num_controls(gate.gate_class))
            for i_col, col in enumerate(circuit.columns)
            for i_gate, gate in enumerate(col.get_gates())
            if self._get_num_controls(gate.gate_class) > 0
        ]
        if not mutable_gates:
            return circuit

        i_col, i_gate, num_controls = random.choice(mutable_gates)
        target_gate = circuit.columns[i_col].gates[i_gate]
        
        control_qubits = target_gate.qubits[:num_controls]
        target_qubits = target_gate.qubits[num_controls:]
        
        if not control_qubits or not target_qubits:
            return circuit

        control_to_swap = random.choice(control_qubits)
        target_to_swap = random.choice(target_qubits)

        new_qubits = list(target_gate.qubits)
        idx_control = new_qubits.index(control_to_swap)
        idx_target = new_qubits.index(target_to_swap)
        new_qubits[idx_control], new_qubits[idx_target] = new_qubits[idx_target], new_qubits[idx_control]
        
        target_gate.qubits = new_qubits
        _reset_evaluation_flags(circuit)
        return circuit


class ArityTransitionGateMutation(IMutationStrategy):
    """Mutação estrutural conservadora de partição que converte 1q+1q <-> CXGate em uma coluna."""

    def __init__(self, gate_factory: GateFactory, use_evolutionary_strategy: bool) -> None:
        self._gate_factory = gate_factory
        self.use_evolutionary_strategy = use_evolutionary_strategy

    def _supports_two_qubit_merge(self) -> bool:
        return (
            "CXGate" in self._gate_factory._gate_name_map
            or 2 in self._gate_factory._gate_class_map
        )

    def _supports_one_qubit_split(self) -> bool:
        return 1 in self._gate_factory._gate_class_map

    def _column_modes(self, col: Column) -> List[str]:
        one_q_count = sum(1 for g in col.gates if len(g.qubits) == 1)
        two_q_count = sum(1 for g in col.gates if len(g.qubits) == 2)
        modes: List[str] = []
        if one_q_count >= 2 and self._supports_two_qubit_merge():
            modes.append("merge")
        if two_q_count >= 1 and self._supports_one_qubit_split():
            modes.append("split")
        return modes

    def can_apply(self, circuit: Circuit) -> bool:
        if circuit.count_qubits < 2:
            return False
        return any(self._column_modes(col) for col in circuit.columns)

    def _build_two_qubit_gate(self, q1: int, q2: int):
        ordered_pair = [q1, q2] if random.random() < 0.5 else [q2, q1]
        if "CXGate" in self._gate_factory._gate_name_map:
            return self._gate_factory.create_from_dict({
                "gate_class_name": "CXGate",
                "qubits": ordered_pair,
                "parameters": [],
                "step_sizes": None,
            })
        return self._gate_factory.build_gate(ordered_pair, self.use_evolutionary_strategy)

    def mutate_individual(self, circuit: Circuit) -> Circuit:
        eligible = [
            (col_idx, modes)
            for col_idx, col in enumerate(circuit.columns)
            for modes in (self._column_modes(col),)
            if modes
        ]
        if not eligible:
            return circuit

        col_idx, modes = random.choice(eligible)
        target_col = circuit.columns[col_idx]
        mode = random.choice(modes)

        if mode == "merge":
            one_q_indices = [idx for idx, g in enumerate(target_col.gates) if len(g.qubits) == 1]
            idx_a, idx_b = random.sample(one_q_indices, 2)
            for idx in sorted((idx_a, idx_b), reverse=True):
                gate = target_col.gates.pop(idx)
                if idx == idx_a:
                    q_a = gate.qubits[0]
                else:
                    q_b = gate.qubits[0]
            new_cx = self._build_two_qubit_gate(q_a, q_b)
            target_col.add_gate(new_cx)
        else:
            two_q_indices = [idx for idx, g in enumerate(target_col.gates) if len(g.qubits) == 2]
            idx_two = random.choice(two_q_indices)
            removed_two_q = target_col.gates.pop(idx_two)
            for q in removed_two_q.qubits:
                new_one_q = self._gate_factory.build_gate([q], self.use_evolutionary_strategy)
                target_col.add_gate(new_one_q)

        _reset_evaluation_flags(circuit)
        return circuit


class SlidingRankBanditMutationSelector(IMutationPopulation):
    """
    Seletor de operadores por Multi-Armed Bandit com janela deslizante e atribuição de
    crédito por rank decrescente (Fialho et al., 2010 / DaCosta et al., 2008).
    """

    def __init__(
        self,
        mutation_strategies: List[IMutationStrategy],
        mutation_rate: float,
        fitness_evaluator: IFitnessEvaluator,
        window_size: int = 50,
        exploration_scale: float = 0.5,
        decay_factor: float = 0.5,
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size deve ser positivo.")
        if exploration_scale < 0.0:
            raise ValueError("exploration_scale não pode ser negativo.")
        if not (0.0 < decay_factor <= 1.0):
            raise ValueError("decay_factor deve estar em (0.0, 1.0].")

        self._strategies = mutation_strategies
        self.mutation_rate = mutation_rate
        self._fitness_evaluator = fitness_evaluator
        self.window_size = int(window_size)
        self.exploration_scale = float(exploration_scale)
        self.decay_factor = float(decay_factor)

        self._window: deque[tuple[str, float]] = deque(maxlen=self.window_size)
        self._rewards: Dict[str, float] = {s.__class__.__name__: 0.0 for s in self._strategies}
        self._counts: Dict[str, int] = {s.__class__.__name__: 0 for s in self._strategies}
        self._cx_deltas: Dict[str, float] = {s.__class__.__name__: 0.0 for s in self._strategies}
        self._total_applications: int = 0

    def _window_stats(self) -> tuple[Dict[str, int], Dict[str, float]]:
        win_counts: Dict[str, int] = {s.__class__.__name__: 0 for s in self._strategies}
        win_gains: Dict[str, float] = {s.__class__.__name__: 0.0 for s in self._strategies}
        for name, gain in self._window:
            if name in win_counts:
                win_counts[name] += 1
                win_gains[name] += gain

        ranked = sorted(
            ((name, gain) for name, gain in win_gains.items() if gain > 0.0),
            key=lambda item: item[1],
            reverse=True,
        )
        decayed_weights: Dict[str, float] = {name: 0.0 for name in win_counts}
        for rank_idx, (name, gain) in enumerate(ranked):
            decayed_weights[name] = (self.decay_factor ** rank_idx) * gain

        total_weight = sum(decayed_weights.values())
        credits: Dict[str, float] = {
            name: (w / total_weight if total_weight > 0.0 else 0.0)
            for name, w in decayed_weights.items()
        }
        return win_counts, credits

    def _select_strategy(self, individual: Circuit) -> IMutationStrategy:
        applicable_strategies = [s for s in self._strategies if s.can_apply(individual)]
        if not applicable_strategies:
            raise RuntimeError("Nenhuma estratégia de mutação aplicável encontrada.")

        win_counts, credits = self._window_stats()
        untried = [s for s in applicable_strategies if win_counts[s.__class__.__name__] == 0]
        if untried:
            return random.choice(untried)

        n_window = max(1, len(self._window))
        ucb_scores: Dict[str, float] = {}
        for s in applicable_strategies:
            name = s.__class__.__name__
            exploration_term = self.exploration_scale * math.sqrt((2.0 * math.log(n_window)) / win_counts[name])
            ucb_scores[name] = credits[name] + exploration_term

        best_strategy_name = max(ucb_scores, key=lambda k: ucb_scores[k])
        return next(s for s in applicable_strategies if s.__class__.__name__ == best_strategy_name)

    def mutate(self, population: Population) -> Population:
        mutated_individuals = []
        for circuit in population.get_individuals():
            if random.random() < self.mutation_rate:
                individual_copy = circuit.copy()
                strategy = self._select_strategy(individual_copy)

                if individual_copy.fidelity is None or individual_copy.base_fitness is None:
                    individual_copy.fitness, individual_copy.fidelity = self._fitness_evaluator.evaluate(
                        individual_copy
                    )
                    individual_copy.base_fitness = individual_copy.fitness

                original_fitness = individual_copy.base_fitness
                pre_cx = individual_copy.get_cx_count()

                mutated_circuit = strategy.mutate_individual(individual_copy)
                post_cx = mutated_circuit.get_cx_count()
                if mutated_circuit.fidelity is None or mutated_circuit.fitness is None:
                    mutated_circuit.fitness, mutated_circuit.fidelity = self._fitness_evaluator.evaluate(
                        mutated_circuit
                    )
                    mutated_circuit.base_fitness = mutated_circuit.fitness

                post_fitness = (
                    mutated_circuit.base_fitness
                    if mutated_circuit.base_fitness is not None
                    else mutated_circuit.fitness
                )
                delta_fitness = float(post_fitness - original_fitness)
                clipped_gain = max(0.0, delta_fitness)

                strategy_name = strategy.__class__.__name__
                self._window.append((strategy_name, clipped_gain))
                self._counts[strategy_name] += 1
                self._rewards[strategy_name] += delta_fitness
                self._cx_deltas[strategy_name] = self._cx_deltas.get(strategy_name, 0.0) + float(post_cx - pre_cx)
                self._total_applications += 1

                mutated_individuals.append(mutated_circuit)
            else:
                mutated_individuals.append(circuit)
        return Population(mutated_individuals)

    def get_telemetry(self) -> Dict[str, Any]:
        """Retorna telemetria Sliding-Rank UCB1 acumulada no mesmo schema do BanditMutationSelector."""
        total = self._total_applications
        _, window_credits = self._window_stats()
        return {
            "arm_counts": dict(self._counts),
            "arm_shares": {
                name: (count / total if total > 0 else 0.0)
                for name, count in self._counts.items()
            },
            "arm_mean_rewards": {
                name: (self._rewards[name] / self._counts[name] if self._counts[name] > 0 else 0.0)
                for name in self._counts
            },
            "arm_rank_credits": window_credits,
            "arm_cx_deltas": {
                name: (self._cx_deltas[name] / self._counts[name] if self._counts[name] > 0 else 0.0)
                for name in self._counts
            },
            "total_applications": total,
        }
