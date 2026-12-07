import json
import random
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
from qiskit.quantum_info import Statevector

from containers import QuantumCircuitContainer
from experiment.config import ExperimentConfig, PhaseConfig, FitnessEvaluatorType
from evolutionary_algorithm.selection import SelectionType
from quantum_circuit.circuit import Circuit
from quantum_circuit.interfaces import IQuantumCircuitAdapter
from shared.exceptions import TargetCircuitError

PROJECT_PATH = Path(__file__).resolve().parents[3]
TARGET_DIR = PROJECT_PATH / "results" / "target_circuits"


class TestConfigLoader:
    """
    Loads experiment configurations defined in JSON files inside `tests/`.
    Converts them into `ExperimentConfig` and `PhaseConfig` objects.
    """

    def __init__(self, tests_dir: Path):
        self.tests_dir = tests_dir
        if not self.tests_dir.exists():
            raise FileNotFoundError(f"Tests directory not found: {self.tests_dir}")

    @staticmethod
    def _save_circuit_details(circuit: Circuit, adapter: IQuantumCircuitAdapter, filepath_base: str):
        """Saves both JSON representation and ASCII diagram of a circuit."""
        Path(filepath_base).parent.mkdir(parents=True, exist_ok=True)
        with open(f"{filepath_base}.json", "w", encoding="utf-8") as f:
            json.dump(circuit.to_dict(), f, indent=4)
        qiskit_circuit = adapter.from_domain(circuit)
        with open(f"{filepath_base}.txt", "w", encoding="utf-8") as f:
            f.write(str(qiskit_circuit.draw("text")))

    @staticmethod
    def _load_target_from_file(filepath_json: Path) -> Tuple[Statevector, str]:
        """
        NOVO: Carrega um circuito alvo explícito a partir de um arquivo JSON existente.
        """
        if not filepath_json.exists():
            raise FileNotFoundError(f"Arquivo alvo explícito não encontrado em: {filepath_json}")

        print(f"📂 Loading explicitly defined target circuit from {filepath_json.name}")
        try:
            with open(filepath_json, "r", encoding="utf-8") as f:
                data = json.load(f)

            container = QuantumCircuitContainer()
            adapter = container.qiskit_adapter()
            factory = container.circuit_factory()

            circuit = factory.create_from_dict(data)
            qiskit_circuit = adapter.from_domain(circuit)
            target_sv = Statevector.from_instruction(qiskit_circuit)
        except Exception as exc:
            raise TargetCircuitError(
                f"Falha ao carregar circuito alvo '{filepath_json}': {exc}"
            ) from exc

        return target_sv, str(filepath_json.with_suffix(''))

    def _load_or_create_target(
            self, num_qubits: int, depth: int, seed_target: int, allowed_gates: Optional[List[str]]
    ) -> Tuple[Statevector, str]:
        """
        Loads an existing target circuit if available, or generates and saves a new one.
        Returns (statevector, filepath_base).
        """
        filepath_base = TARGET_DIR / f"target_seed_{seed_target}"
        filepath_json = Path(f"{filepath_base}.json")

        if filepath_json.exists():
            return self._load_target_from_file(filepath_json)

        # Otherwise: generate deterministically
        print(f"⚙️ Generating new target circuit (seed={seed_target})...")
        random.seed(seed_target)
        np.random.seed(seed_target)

        container = QuantumCircuitContainer()
        container.config.from_dict({"quantum": {"allowed_gates": allowed_gates}})

        factory = container.circuit_factory()
        adapter = container.qiskit_adapter()

        domain_circuit = factory.create_random_circuit(
            num_qubits=num_qubits,
            max_depth=depth,
            min_depth=depth,
            use_evolutionary_strategy=False
        )

        # Save it
        self._save_circuit_details(domain_circuit, adapter, str(filepath_base))

        qiskit_circuit = adapter.from_domain(domain_circuit)
        target_sv = Statevector.from_instruction(qiskit_circuit)
        return target_sv, str(filepath_base)

    @staticmethod
    def _load_json(file_path: Path) -> dict:
        """Safely loads a JSON configuration file."""
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _build_phase(phase_dict: dict, parent_cfg: Optional[dict] = None) -> PhaseConfig:
        """Constructs a PhaseConfig from its dict representation."""
        parent = parent_cfg or {}
        return PhaseConfig(
            use_stepsize=phase_dict["use_stepsize"],
            fitness_evaluator=FitnessEvaluatorType[phase_dict["fitness_evaluator"].upper()],
            use_adaptive_rates=phase_dict["use_adaptive_rates"],
            use_bandit_mutation=phase_dict["use_bandit_mutation"],
            parent_selection=SelectionType[phase_dict["parent_selection"].upper()],
            survivor_selection=SelectionType[phase_dict["survivor_selection"].upper()],
            use_fitness_sharing=phase_dict["use_fitness_sharing"],
            crossover_strategy=phase_dict["crossover_strategy"].lower(),
            generations=int(phase_dict["generations"]),
            fidelity_threshold_stop=phase_dict.get("fidelity_threshold_stop"),
            crossover_rate=phase_dict.get("crossover_rate", parent.get("crossover_rate")),
            mutation_rate=phase_dict.get("mutation_rate", parent.get("mutation_rate")),
            min_mutation_rate=phase_dict.get("min_mutation_rate", parent.get("min_mutation_rate")),
            max_mutation_rate=phase_dict.get("max_mutation_rate", parent.get("max_mutation_rate")),
            min_crossover_rate=phase_dict.get("min_crossover_rate", parent.get("min_crossover_rate")),
            max_crossover_rate=phase_dict.get("max_crossover_rate", parent.get("max_crossover_rate")),
            result_filepath=phase_dict.get("result_filepath"),
            max_evaluations=phase_dict.get("max_evaluations"),
        )

    def _build_experiment(self, cfg: dict) -> ExperimentConfig:
        """Constructs an ExperimentConfig, filling only required fields."""
        phases = [self._build_phase(p, parent_cfg=cfg) for p in cfg["phases"]]

        if "seed_target" not in cfg and "filename_target_circuit" in cfg:
            target_path = PROJECT_PATH / cfg["filename_target_circuit"]
            target_sv, target_filepath = self._load_target_from_file(target_path)
        elif "seed_target" in cfg:
            target_sv, target_filepath = self._load_or_create_target(
                num_qubits=cfg.get("num_qubits", ExperimentConfig.num_qubits),
                depth=cfg.get("target_depth", 20),  # Usa fallback caso omisso
                seed_target=cfg["seed_target"],
                allowed_gates=cfg.get("allowed_gates"),
            )
        else:
            raise ValueError("O arquivo JSON deve conter 'seed_target' ou um 'filename_target_circuit' válido.")

        required_kwargs = dict(
            seed=cfg.get("seed", 42),  # Fallback seguro
            max_depth=cfg["max_depth"],
            min_depth=cfg["min_depth"],
            target_depth=cfg.get("target_depth", 20),
            target_statevector_data=target_sv,
            filename_target_circuit=target_filepath,
            phases=phases,
            resume_from_checkpoint=cfg["resume_from_checkpoint"],
        )

        optional_keys = [
            "allowed_gates", "num_qubits", "elitism_size", "population_size",
            "tournament_size", "diversity_threshold", "injection_rate",
            "sharing_radius", "alpha", "c_factor",
            "optimizer_type", "max_evaluations", "coupling_map_type",
            "backend_seed", "results_subdir", "max_allowed_cx", "fixed_angle_sigma",
            "memetic_phase_a_fraction", "cobyla_rhobeg", "hea_layers",
        ]
        for key in optional_keys:
            if key in cfg:
                required_kwargs[key] = cfg[key]

        return ExperimentConfig(**required_kwargs)

    @staticmethod
    def _update_source_json(file_path: Path, raw_data: dict, exp_config: ExperimentConfig):
        """
        Atualiza o dicionário lido com os caminhos relativos do alvo e dos resultados,
        e sobrescreve o arquivo JSON original.
        """

        def to_relative(path_str: str) -> str:
            try:
                return str(Path(path_str).relative_to(PROJECT_PATH))
            except ValueError:
                return path_str

        target_path = f"{exp_config.filename_target_circuit}.json"
        raw_data["filename_target_circuit"] = to_relative(target_path)

        config_paths = list(exp_config.config_file_path)

        for i, config_path in enumerate(config_paths):
            result_path = config_path.replace("_config.json", "_results.json")
            rel_result_path = to_relative(result_path)

            raw_data["phases"][i]["result_filepath"] = rel_result_path
            exp_config.phases[i].result_filepath = rel_result_path

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(raw_data, f, indent=4)

    def load_all(self, update_json: bool = True) -> Tuple[List[ExperimentConfig], List[str]]:
        """Loads all JSON configs from the tests directory and optionally updates their paths."""
        configs = []
        filenames = []
        for file_path in sorted(self.tests_dir.glob("*.json")):
            try:
                cfg_dict = self._load_json(file_path)
                exp_config = self._build_experiment(cfg_dict)

                if update_json:
                    self._update_source_json(file_path, cfg_dict, exp_config)

                configs.append(exp_config)
                filenames.append(file_path.name)
                print(f"✅ Loaded (and updated paths for): {file_path.name}")
            except Exception as e:
                print(f"⚠️ Failed to load {file_path.name}: {e}")

        return configs, filenames
