import random
from itertools import combinations

from quantum_circuit.circuit import Circuit

from .interfaces import IDistanceMetric


def levenshtein_distance(seq1, seq2):
    """
    Calcula a distância de Levenshtein entre duas sequências.
    O custo de inserção, exclusão e substituição é 1.
    """
    if seq1 == seq2:
        return 0

    len1 = len(seq1)
    len2 = len(seq2)
    if len1 == 0:
        return len2
    if len2 == 0:
        return len1

    # Poda exata de prefixo e sufixo idênticos
    start = 0
    min_len = min(len1, len2)
    while start < min_len and seq1[start] == seq2[start]:
        start += 1

    end1 = len1
    end2 = len2
    while end1 > start and end2 > start and seq1[end1 - 1] == seq2[end2 - 1]:
        end1 -= 1
        end2 -= 1

    a = seq1[start:end1]
    b = seq2[start:end2]

    if not a:
        return len(b)
    if not b:
        return len(a)

    # Garante len(b) <= len(a) para DP rolling 1D
    if len(a) < len(b):
        a, b = b, a

    len_b = len(b)
    prev_row = list(range(len_b + 1))
    curr_row = [0] * (len_b + 1)

    for i, item_a in enumerate(a, start=1):
        curr_row[0] = i
        for j, item_b in enumerate(b, start=1):
            if item_a == item_b:
                curr_row[j] = prev_row[j - 1]
            else:
                curr_row[j] = 1 + min(
                    prev_row[j],      # Deleção
                    prev_row[j - 1],  # Substituição
                    curr_row[j - 1],  # Inserção
                )
        prev_row, curr_row = curr_row, prev_row

    return prev_row[len_b]


class LevenshteinCircuitDistance(IDistanceMetric):
    """
    Calcula a distância topológica entre dois circuitos usando a distância de Levenshtein
    em suas sequências de colunas (chaves estruturais), respeitando a ordem.
    """
    @staticmethod
    def get_key(circuit: Circuit) -> tuple:
        return circuit.get_structural_key()

    @staticmethod
    def get_skeleton_key(circuit: Circuit) -> tuple:
        return circuit.get_structural_key(round_decimals=None)

    @staticmethod
    def calculate_skeleton_diversity(population_or_circuits, max_samples: int = 50) -> float:
        """Calcula a diversidade estrutural baseada apenas no esqueleto (sem ângulos contínuos)."""
        individuals = (
            population_or_circuits.get_individuals()
            if hasattr(population_or_circuits, "get_individuals")
            else list(population_or_circuits)
        )
        num_individuals = len(individuals)
        if num_individuals < 2:
            return 0.0

        sample_size = min(max_samples, num_individuals)
        sampled_individuals = random.sample(individuals, sample_size)
        if sample_size < 2:
            return 0.0

        keys_by_id = {}
        sampled_keys = []
        for ind in sampled_individuals:
            ind_id = id(ind)
            if ind_id not in keys_by_id:
                keys_by_id[ind_id] = LevenshteinCircuitDistance.get_skeleton_key(ind)
            sampled_keys.append(keys_by_id[ind_id])

        pairs = list(combinations(sampled_keys, 2))
        if not pairs:
            return 0.0

        total_distance = sum(
            LevenshteinCircuitDistance.calculate_from_keys(key1, key2)
            for key1, key2 in pairs
        )
        return total_distance / len(pairs)

    @staticmethod
    def calculate_from_keys(key1: tuple, key2: tuple) -> float:
        if key1 == key2:
            return 0.0
        max_len = max(len(key1), len(key2))
        if max_len == 0:
            return 0.0
        distance = levenshtein_distance(key1, key2)
        return distance / max_len

    @staticmethod
    def calculate(circuit1: Circuit, circuit2: Circuit) -> float:
        key1 = LevenshteinCircuitDistance.get_key(circuit1)
        key2 = LevenshteinCircuitDistance.get_key(circuit2)
        return LevenshteinCircuitDistance.calculate_from_keys(key1, key2)
