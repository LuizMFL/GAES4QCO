import random

from .interfaces import IFitnessShaper
from evolutionary_algorithm.population import Population
from analysis.interfaces import IDistanceMetric


class NullFitnessShaper(IFitnessShaper):
    """Um modelador que não faz nada."""
    def shape(self, population: Population):
        pass

    def get_telemetry(self) -> dict[str, float]:
        return {}


class FitnessSharingShaper(IFitnessShaper):
    """
    Aplica Fitness Sharing usando amostragem e uma métrica de distância injetada.
    """
    def __init__(self, sharing_radius: float, alpha: float, distance_metric: IDistanceMetric, sample_size):
        self._sigma_share = sharing_radius
        self._alpha = alpha
        self._sample_size = sample_size
        self._distance_metric = distance_metric
        self._last_telemetry: dict[str, float] = {
            "mean_niche_count": 0.0,
            "max_niche_count": 0.0,
            "fraction_shared": 0.0,
        }

    def shape(self, population: Population):
        individuals = population.get_individuals()
        n = len(individuals)
        if n < 2:
            self._last_telemetry = {
                "mean_niche_count": 0.0,
                "max_niche_count": 0.0,
                "fraction_shared": 0.0,
            }
            return

        # Pré-computa chaves estruturais uma única vez por indivíduo único da população
        keys_by_id = {}
        keys = []
        for ind in individuals:
            ind_id = id(ind)
            if ind_id not in keys_by_id:
                keys_by_id[ind_id] = self._distance_metric.get_key(ind)
            keys.append(keys_by_id[ind_id])

        niche_counts = []
        for i, ind_i in enumerate(individuals):
            if getattr(ind_i, 'base_fitness', None) is None:
                ind_i.base_fitness = ind_i.fitness

            sample_indices = random.sample(range(n), min(self._sample_size, n))
            key_i = keys[i]

            niche_count = 0.0
            for j in sample_indices:
                if i == j:
                    d = 0.0
                else:
                    d = self._distance_metric.calculate_from_keys(key_i, keys[j])

                if d < self._sigma_share:
                    sh = 1 - (d / self._sigma_share) ** self._alpha
                    niche_count += sh

            niche_counts.append(float(niche_count))
            if niche_count > 1:
                ind_i.fitness = ind_i.base_fitness / niche_count
            else:
                ind_i.fitness = ind_i.base_fitness

        if niche_counts:
            self._last_telemetry = {
                "mean_niche_count": float(sum(niche_counts) / len(niche_counts)),
                "max_niche_count": float(max(niche_counts)),
                "fraction_shared": float(sum(1 for m in niche_counts if m > 1.0) / len(niche_counts)),
            }

    def get_telemetry(self) -> dict[str, float]:
        """Retorna telemetria dos nichos m_i na última chamada a shape()."""
        return dict(self._last_telemetry)
