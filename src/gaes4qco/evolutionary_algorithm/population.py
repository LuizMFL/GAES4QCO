import random
from itertools import combinations
from typing import List, Iterator, Optional

from dependency_injector.wiring import Provide, inject

from analysis.interfaces import IDistanceMetric
from quantum_circuit.circuit import Circuit


class Population:
    """
    Encapsula uma coleção de indivíduos (Circuitos).
    """

    @inject
    def __init__(
        self, individuals: Optional[List[Circuit]] = None,
        distance_metric: IDistanceMetric = Provide["analysis.distance_metric"]
    ):
        self._individuals = individuals if individuals is not None else []
        self._distance_metric = distance_metric

    def add_individual(self, individual: Circuit):
        self._individuals.append(individual)

    def get_fittest(self) -> Optional[Circuit]:
        evaluated_individuals = [ind for ind in self._individuals if ind.fitness is not None]
        if not evaluated_individuals:
            return None
        return max(evaluated_individuals, key=lambda ind: ind.fitness)

    def get_individuals(self) -> List[Circuit]:
        return list(self._individuals)

    def _calculate_diversity_with_key_fn(self, key_fn, max_samples: int = 50) -> float:
        num_individuals = len(self._individuals)
        if num_individuals < 2:
            return 0.0

        # 1. Pega uma amostra representativa da população (sem repetição)
        sample_size = min(max_samples, num_individuals)
        sampled_individuals = random.sample(self._individuals, sample_size)

        if sample_size < 2:
            return 0.0

        # Pré-computa a chave estrutural uma única vez por indivíduo único da amostra
        keys_by_id = {}
        sampled_keys = []
        for ind in sampled_individuals:
            ind_id = id(ind)
            if ind_id not in keys_by_id:
                keys_by_id[ind_id] = key_fn(ind)
            sampled_keys.append(keys_by_id[ind_id])

        # 2. Gera todos os pares únicos possíveis DENTRO da amostra
        pairs = list(combinations(sampled_keys, 2))
        num_pairs = len(pairs)

        if num_pairs == 0:
            return 0.0

        # 3. Calcula a distância para cada par usando chaves pré-computadas
        total_distance = 0.0
        for key1, key2 in pairs:
            total_distance += self._distance_metric.calculate_from_keys(key1, key2)

        # 4. Retorna a média correta
        return total_distance / num_pairs

    def calculate_structural_diversity(self, max_samples: int = 50) -> float:
        """
        Estima a diversidade estrutural média usando a métrica de distância injetada.
        """
        return self._calculate_diversity_with_key_fn(
            self._distance_metric.get_key,
            max_samples=max_samples,
        )

    def calculate_skeleton_diversity(self, max_samples: int = 50) -> float:
        """
        Estima a diversidade estrutural média ignorando parâmetros contínuos (D_skel).
        """
        key_fn = getattr(
            self._distance_metric,
            "get_skeleton_key",
            lambda ind: ind.get_structural_key(round_decimals=None),
        )
        return self._calculate_diversity_with_key_fn(key_fn, max_samples=max_samples)

    def __len__(self) -> int:
        return len(self._individuals)

    def __iter__(self) -> Iterator[Circuit]:
        return iter(self.get_individuals())
