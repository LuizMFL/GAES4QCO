import enum
import math
from dataclasses import dataclass, asdict, is_dataclass
from enum import Enum
from typing import List, Any, Optional, Generator
from pathlib import Path
import json
import hashlib

from evolutionary_algorithm.selection import SelectionType
from shared.exceptions import InvalidConfigurationError
from shared.value_objects import CrossoverType

VALID_OPTIMIZER_TYPES = {
    "ga",
    "random_search",
    "one_plus_one_es",
    "one_plus_one_es_cobyla",
    "hea_cobyla",
}
VALID_COUPLING_MAP_TYPES = {None, "line", "ring"}

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class FitnessEvaluatorType(Enum):
    DEFAULT = "default"
    WEIGHTED = "weighted"
    CNOT_PENALTY = "cnot_penalty"


@dataclass
class PhaseConfig:
    """Configuração para uma única fase da otimização."""
    use_stepsize: bool
    fitness_evaluator: FitnessEvaluatorType
    use_adaptive_rates: bool
    use_bandit_mutation: bool
    parent_selection: SelectionType
    survivor_selection: SelectionType
    use_fitness_sharing: bool
    crossover_strategy: CrossoverType
    generations: int
    fidelity_threshold_stop: Optional[float]

    crossover_rate: Optional[float] = None
    mutation_rate: Optional[float] = None
    min_mutation_rate: Optional[float] = None
    max_mutation_rate: Optional[float] = None
    min_crossover_rate: Optional[float] = None
    max_crossover_rate: Optional[float] = None

    result_filepath: Optional[str] = None
    max_evaluations: Optional[int] = None


@dataclass
class ExperimentConfig:
    """Encapsula todos os parâmetros para uma única execução do GA."""
    seed: int
    target_statevector_data: List[Any]
    filename_target_circuit: str
    phases: List[PhaseConfig]
    resume_from_checkpoint: bool

    max_depth: int = 40
    min_depth: int = 4
    allowed_gates: Optional[List[str]] = None
    target_depth: int = 20
    num_qubits: int = 4
    elitism_size: int = 10
    population_size: int = 200
    tournament_size: Optional[int] = None
    sharing_radius: Optional[float] = None
    alpha: Optional[float] = None
    c_factor: Optional[float] = None
    optimizer_type: str = "ga"
    max_evaluations: Optional[int] = None
    coupling_map_type: Optional[str] = None
    backend_seed: int = 42
    results_subdir: Optional[str] = None
    max_allowed_cx: int = 14
    fixed_angle_sigma: Optional[float] = None
    memetic_phase_a_fraction: Optional[float] = None
    cobyla_rhobeg: Optional[float] = None
    hea_layers: Optional[int] = None

    def __post_init__(self):
        if self.max_allowed_cx <= 0:
            raise InvalidConfigurationError("max_allowed_cx deve ser positivo.")
        if self.fixed_angle_sigma is not None and (
            isinstance(self.fixed_angle_sigma, bool)
            or not math.isfinite(float(self.fixed_angle_sigma))
            or self.fixed_angle_sigma <= 0
        ):
            raise InvalidConfigurationError("fixed_angle_sigma deve ser positivo quando fornecido.")
        if self.memetic_phase_a_fraction is not None and (
            isinstance(self.memetic_phase_a_fraction, bool)
            or not math.isfinite(float(self.memetic_phase_a_fraction))
            or not (0.0 <= float(self.memetic_phase_a_fraction) <= 1.0)
        ):
            raise InvalidConfigurationError("memetic_phase_a_fraction deve estar em [0.0, 1.0].")
        if self.cobyla_rhobeg is not None and (
            isinstance(self.cobyla_rhobeg, bool)
            or not math.isfinite(float(self.cobyla_rhobeg))
            or float(self.cobyla_rhobeg) <= 0.0
        ):
            raise InvalidConfigurationError("cobyla_rhobeg deve ser positivo quando fornecido.")
        if self.hea_layers is not None and (
            isinstance(self.hea_layers, bool)
            or not isinstance(self.hea_layers, int)
            or self.hea_layers <= 0
        ):
            raise InvalidConfigurationError("hea_layers deve ser inteiro positivo quando fornecido.")
        if self.optimizer_type not in VALID_OPTIMIZER_TYPES:
            raise InvalidConfigurationError(
                f"optimizer_type inválido: '{self.optimizer_type}'. Valores suportados: {sorted(VALID_OPTIMIZER_TYPES)}."
            )
        if self.coupling_map_type not in VALID_COUPLING_MAP_TYPES:
            raise InvalidConfigurationError(
                f"coupling_map_type inválido: '{self.coupling_map_type}'. Valores suportados: None, 'line', 'ring'."
            )
        if self.max_evaluations is not None and self.max_evaluations < 0:
            raise InvalidConfigurationError("max_evaluations não pode ser negativo.")
        uses_tournament = any(
            p.parent_selection == SelectionType.TOURNAMENT or
            p.survivor_selection == SelectionType.TOURNAMENT
            for p in self.phases
        )
        uses_fitness_sharing = any(p.use_fitness_sharing for p in self.phases)
        uses_stepsize = any(p.use_stepsize for p in self.phases)

        for i, p in enumerate(self.phases):
            if p.max_evaluations is not None and p.max_evaluations < 0:
                raise InvalidConfigurationError(f"max_evaluations na fase {i} não pode ser negativo.")
            if not p.use_adaptive_rates and (p.crossover_rate is None or p.mutation_rate is None):
                raise ValueError(f"crossover_rate e mutation_rate são exigidos na fase {i} (taxas fixas).")
            if p.use_adaptive_rates and None in (p.min_mutation_rate, p.max_mutation_rate, p.min_crossover_rate,
                                                 p.max_crossover_rate):
                raise ValueError(f"min/max rates são exigidos na fase {i} (taxas adaptativas).")

        if uses_tournament and self.tournament_size is None:
            raise ValueError("tournament_size é exigido para seleção de torneio.")
        if uses_fitness_sharing and (self.sharing_radius is None or self.alpha is None):
            raise ValueError("sharing_radius e alpha são exigidos para fitness sharing.")
        if uses_stepsize and self.c_factor is None:
            raise ValueError("c_factor é exigido para stepsize.")

    def get_config_foldername(self) -> Generator[str, Any, None]:
        for i, phase in enumerate(self.phases):
            if phase.fitness_evaluator == FitnessEvaluatorType.WEIGHTED:
                fit_flag = "WG"
            elif phase.fitness_evaluator == FitnessEvaluatorType.CNOT_PENALTY:
                fit_flag = "CP"
            else:
                fit_flag = "FD"  # Default (Fidelity)
            rate_flag = "AD" if phase.use_adaptive_rates else "FX"
            mut_flag = "BD" if phase.use_bandit_mutation else "RD"
            step_flag = "ST" if phase.use_stepsize else "NR"
            select_parent_flag = phase.parent_selection.value[:2]
            select_survivor_flag = phase.survivor_selection.value[0:2]
            fit_shaper_flag = "FT" if phase.use_fitness_sharing else "NL"
            crossover_flag = phase.crossover_strategy[0:2]
            yield f"pha={i}_{fit_flag}_{crossover_flag}_{select_parent_flag}_{select_survivor_flag}_{rate_flag}_{mut_flag}_{step_flag}_{fit_shaper_flag}"

    def get_config_hash(self) -> Generator[str, Any, None]:
        data = asdict(self)
        data.pop("target_statevector_data", None)
        data.pop("resume_from_checkpoint", None)
        if data.get("optimizer_type") == "ga":
            data.pop("optimizer_type", None)
        if data.get("max_evaluations") is None:
            data.pop("max_evaluations", None)
        if data.get("coupling_map_type") is None:
            data.pop("coupling_map_type", None)
        if data.get("backend_seed") == 42:
            data.pop("backend_seed", None)
        if data.get("results_subdir") is None:
            data.pop("results_subdir", None)
        if data.get("max_allowed_cx") == 14:
            data.pop("max_allowed_cx", None)
        if data.get("fixed_angle_sigma") is None:
            data.pop("fixed_angle_sigma", None)
        if data.get("memetic_phase_a_fraction") is None:
            data.pop("memetic_phase_a_fraction", None)
        if data.get("cobyla_rhobeg") is None:
            data.pop("cobyla_rhobeg", None)
        if data.get("hea_layers") is None:
            data.pop("hea_layers", None)
        if "phases" in data:
            for phase in data["phases"]:
                phase.pop("result_filepath", None)
                if phase.get("max_evaluations") is None:
                    phase.pop("max_evaluations", None)

        def custom_serializer(o):
            if is_dataclass(o): return asdict(o)
            if isinstance(o, enum.Enum): return o.value
            raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

        for i in range(1, len(self.phases) + 1):
            data_final = data.copy()
            data_final["phases"] = data_final["phases"][:i]
            canonical_string = json.dumps(data_final, sort_keys=True, separators=(",", ":"), default=custom_serializer)
            hasher = hashlib.sha256(canonical_string.encode("utf-8"))
            yield hasher.hexdigest()[:8]

    @property
    def config_file_path(self) -> Generator[str, Any, None]:
        folder_path = PROJECT_ROOT / self.results_subdir if self.results_subdir else PROJECT_ROOT / "results"
        for i, (config_foldername, config_hash) in enumerate(zip(self.get_config_foldername(), self.get_config_hash())):
            folder_path = folder_path / config_foldername
            yield str(folder_path / f"{config_hash}_config.json")

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("target_statevector_data", None)
        data.pop("resume_from_checkpoint", None)
        data.pop("phases", None)
        data.pop("config_file_path", None)
        
        keys_to_remove = [k for k, v in data.items() if v is None]
        for k in keys_to_remove:
            data.pop(k, None)
            
        return data
