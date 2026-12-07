from typing import Optional

from analysis import distance_metrics, error_analyzer, wrappers
from dependency_injector import containers, providers
from evolutionary_algorithm import (
    crossover,
    mutation,
    population_factory,
    rate_adapter,
    selection,
)
from experiment import checkpoint, runner
from optimization import baselines, fitness, fitness_shaper, observer, optimizer
from qiskit.providers.backend import BackendV2
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from quantum_circuit import (
    circuit_factory,
    gate_factory,
    qiskit_adapter,
)
from quantum_circuit import (
    executor as quantum_executor,
)
from shared.exceptions import InvalidConfigurationError


def _build_coupling_map(coupling_map_type: Optional[str], num_qubits: int) -> Optional[CouplingMap]:
    if coupling_map_type is None:
        return None
    if coupling_map_type == "line":
        return CouplingMap.from_line(num_qubits)
    if coupling_map_type == "ring":
        return CouplingMap.from_ring(num_qubits)
    raise InvalidConfigurationError(
        f"Tipo de coupling_map inválido: '{coupling_map_type}'. Valores suportados: None, 'line', 'ring'."
    )


def _build_generic_backend(
    num_qubits: int,
    coupling_map_type: Optional[str] = None,
    seed: Optional[int] = 42,
) -> GenericBackendV2:
    effective_seed = 42 if seed is None else seed
    coupling_map = _build_coupling_map(coupling_map_type, num_qubits)
    if coupling_map is not None:
        return GenericBackendV2(
            num_qubits=num_qubits,
            coupling_map=coupling_map,
            seed=effective_seed,
        )
    return GenericBackendV2(num_qubits=num_qubits, seed=effective_seed)


def _build_simulation_backend(backend: BackendV2, preferred_device: str = "AUTO") -> AerSimulator:
    if preferred_device in ("AUTO", "GPU"):
        try:
            available = AerSimulator().available_devices()
            if "GPU" in available:
                return AerSimulator.from_backend(
                    backend,
                    method="density_matrix",
                    device="GPU",
                )
        except Exception:
            pass
    return AerSimulator.from_backend(
        backend,
        method="density_matrix",
        device="CPU",
    )


class AnalysisContainer(containers.DeclarativeContainer):
    """Container para componentes de análise como métricas de distância."""
    _distance_metric = providers.Factory(distance_metrics.LevenshteinCircuitDistance)
    distance_metric = providers.Factory(wrappers.DistanceMetricProfilerWrapper, decorated=_distance_metric)


class QuantumCircuitContainer(containers.DeclarativeContainer):
    config = providers.Configuration()
    qiskit_adapter = providers.Factory(qiskit_adapter.QiskitAdapter)
    gate_factory = providers.Factory(gate_factory.GateFactory, allowed_gates=config.quantum.allowed_gates)
    circuit_factory = providers.Factory(circuit_factory.CircuitFactory, gate_factory=gate_factory)


class OptimizationContainer(containers.DeclarativeContainer):
    config = providers.Configuration()
    gateways = providers.DependenciesContainer()
    analysis = providers.DependenciesContainer()

    target_statevector = providers.Singleton(Statevector, data=config.quantum.target_statevector_data)

    _evaluator = providers.Selector(
        config.selection_strategy.fitness,
        weighted=providers.Factory(
            fitness.WeightedFidelityFitnessEvaluator,
            target_statevector=target_statevector,
            circuit_adapter=gateways.qiskit_adapter,
            target_depth=config.quantum.target_depth,
        ),
        cnot_penalty=providers.Factory(
            fitness.CNOTPenaltyFitnessEvaluator,
            target_statevector=target_statevector,
            circuit_adapter=gateways.qiskit_adapter,
            max_allowed_cx=config.quantum.max_allowed_cx,
        ),
        default=providers.Factory(
            fitness.FidelityFitnessEvaluator,
            target_statevector=target_statevector,
            circuit_adapter=gateways.qiskit_adapter,
        ),
    )
    _profiled_evaluator = providers.Factory(
        wrappers.FitnessEvaluatorProfilerWrapper,
        decorated=_evaluator,
    )
    evaluator = providers.Singleton(
        fitness.CountingFitnessEvaluator,
        decorated=_profiled_evaluator,
    )

    _shaper = providers.Selector(
        config.selection_strategy.fitness_shaper,
        sharing=providers.Factory(
            fitness_shaper.FitnessSharingShaper,
            sharing_radius=config.niching.sharing_radius,
            alpha=config.niching.alpha,
            distance_metric=analysis.distance_metric,
            sample_size=50,
        ),
        default=providers.Factory(fitness_shaper.NullFitnessShaper),
    )
    shaper = providers.Factory(wrappers.FitnessShaperProfilerWrapper, decorated=_shaper)

    observer = providers.Factory(
        observer.JsonProgressObserver,
        filename=config.observer.filename,
        test_filename=config.observer.test_filename,
    )


class EvolutionaryAlgorithmContainer(containers.DeclarativeContainer):
    config = providers.Configuration()
    factories = providers.DependenciesContainer()
    optimization = providers.DependenciesContainer()
    analysis = providers.DependenciesContainer()
    nsga2_service = providers.Factory(selection.NSGA2Service)

    _parent_selector = providers.Selector(
        config.selection_strategy.parent_selection,
        tournament=providers.Factory(selection.TournamentParentSelection, tournament_size=config.evolution.tournament_size),
        random=providers.Factory(selection.RandomParentSelection),
        roulette=providers.Factory(selection.RouletteParentSelection),
    )
    parent_selector = providers.Factory(wrappers.SelectionProfilerWrapper, decorated=_parent_selector)

    _survivor_selector = providers.Selector(
        config.selection_strategy.survivor_selection,
        tournament=providers.Factory(
            selection.TournamentSurvivorSelection,
            population_size=config.evolution.population_size,
            tournament_size=config.evolution.tournament_size,
            elitism_count=config.evolution.elitism_size,
        ),
        random=providers.Factory(
            selection.RandomSurvivorSelection,
            population_size=config.evolution.population_size,
            elitism_count=config.evolution.elitism_size,
        ),
        roulette=providers.Factory(
            selection.RouletteSurvivorSelection,
            population_size=config.evolution.population_size,
            elitism_count=config.evolution.elitism_size,
        ),
        nsga2=providers.Factory(
            selection.NSGA2SurvivorSelection,
            population_size=config.evolution.population_size,
            nsga2_service=nsga2_service,
            elitism_count=config.evolution.elitism_size,
        ),
    )
    survivor_selector = providers.Factory(wrappers.SelectionProfilerWrapper, decorated=_survivor_selector)

    _crossover_strategy_selector = providers.Selector(
        config.selection_strategy.crossover,
        singlepoint=providers.Factory(crossover.SinglePointCrossover),
        multipoint=providers.Factory(crossover.MultiPointCrossover),
        blockwise=providers.Factory(crossover.BlockwiseCrossover, gate_factory=factories.gate_factory),
    )

    _mutation_pool = providers.List(
        providers.Factory(mutation.SwapColumnsMutation),
        providers.Factory(
            mutation.SingleGateFlipMutation,
            gate_factory=factories.gate_factory,
            use_evolutionary_strategy=config.evolution.stepsize,
        ),
        providers.Factory(
            mutation.ChangeDepthMutation,
            min_depth=config.evolution.min_depth,
            max_depth=config.evolution.max_depth,
            gate_factory=factories.gate_factory,
            use_evolutionary_strategy=config.evolution.stepsize,
        ),
        providers.Factory(
            mutation.GateParameterMutation,
            fitness_evaluator=optimization.evaluator,
            c_factor=config.evolution.c_factor,
            use_evolutionary_strategy=config.evolution.stepsize,
            fixed_angle_sigma=config.evolution.fixed_angle_sigma,
        ),
        providers.Factory(mutation.SwapControlTargetMutation),
    )

    random_mutation_selector = providers.Factory(
        mutation.RandomMutationSelector,
        mutation_strategies=_mutation_pool,
        mutation_rate=config.evolution.mutation_rate,
    )

    mutation_selector = providers.Selector(
        config.selection_strategy.mutation,
        bandit=providers.Factory(
            mutation.BanditMutationSelector,
            mutation_strategies=_mutation_pool,
            mutation_rate=config.evolution.mutation_rate,
            fitness_evaluator=optimization.evaluator,
        ),
        default=random_mutation_selector,
    )
    mutation_wrapper = providers.Factory(wrappers.MutationProfilerWrapper, decorated=mutation_selector)

    _crossover_population = providers.Factory(
        crossover.PopulationCrossover,
        crossover_strategy=_crossover_strategy_selector,
        crossover_rate=config.evolution.crossover_rate,
    )
    crossover_population = providers.Factory(wrappers.CrossoverProfilerWrapper, decorated=_crossover_population)

    _rate_adapter = providers.Selector(
        config.selection_strategy.rate_adapter,
        adaptive=providers.Factory(
            rate_adapter.DiversityAdaptiveRateAdapter,
            min_mutation_rate=config.adaptive_rates.min_mutation_rate,
            max_mutation_rate=config.adaptive_rates.max_mutation_rate,
            min_crossover_rate=config.adaptive_rates.min_crossover_rate,
            max_crossover_rate=config.adaptive_rates.max_crossover_rate,
        ),
        default=providers.Factory(
            rate_adapter.FixedRateAdapter,
            crossover_rate=config.evolution.crossover_rate,
            mutation_rate=config.evolution.mutation_rate,
        ),
    )
    rate_adapter = providers.Factory(wrappers.RateAdapterProfilerWrapper, decorated=_rate_adapter)


class AppContainer(containers.DeclarativeContainer):
    wiring_config = containers.WiringConfiguration(modules=["evolutionary_algorithm.population"])

    config = providers.Configuration(
        default={
            "selection_strategy": {"optimizer": "ga"},
            "quantum": {"coupling_map_type": None, "backend_seed": 42, "max_allowed_cx": 14},
            "evolution": {
                "max_evaluations": None,
                "fixed_angle_sigma": None,
                "memetic_phase_a_fraction": None,
                "cobyla_rhobeg": None,
                "hea_layers": None,
            },
        }
    )

    analysis = providers.Container(AnalysisContainer)
    circuit = providers.Container(QuantumCircuitContainer, config=config)
    optimization = providers.Container(OptimizationContainer, config=config, gateways=circuit, analysis=analysis)

    evolutionary_algorithm = providers.Container(
        EvolutionaryAlgorithmContainer,
        config=config,
        factories=circuit,
        optimization=optimization,
        analysis=analysis,
    )

    population_fac = providers.Factory(
        population_factory.PopulationFactory,
        circuit_factory=circuit.circuit_factory,
    )

    checkpoint_manager = providers.Factory(
        checkpoint.CheckpointManager,
        config=config,
        population_factory=population_fac,
    )

    _ga_optimizer = providers.Factory(
        optimizer.Optimizer,
        fitness_evaluator=optimization.evaluator,
        parent_selection=evolutionary_algorithm.parent_selector,
        survivor_selection=evolutionary_algorithm.survivor_selector,
        crossover=evolutionary_algorithm.crossover_population,
        mutation=evolutionary_algorithm.mutation_wrapper,
        rate_adapter=evolutionary_algorithm.rate_adapter,
        fitness_shaper=optimization.shaper,
        observer=optimization.observer,
        max_evaluations=config.evolution.max_evaluations,
    )

    optimizer = providers.Selector(
        config.selection_strategy.optimizer,
        ga=_ga_optimizer,
        random_search=providers.Factory(
            baselines.RandomSearchOptimizer,
            fitness_evaluator=optimization.evaluator,
            circuit_factory=circuit.circuit_factory,
            observer=optimization.observer,
            min_depth=config.evolution.min_depth,
            max_depth=config.evolution.max_depth,
            num_qubits=config.quantum.num_qubits,
            use_stepsize=config.evolution.stepsize,
            max_evaluations=config.evolution.max_evaluations,
        ),
        one_plus_one_es=providers.Factory(
            baselines.OnePlusOneESOptimizer,
            fitness_evaluator=optimization.evaluator,
            mutation=evolutionary_algorithm.random_mutation_selector,
            observer=optimization.observer,
            max_evaluations=config.evolution.max_evaluations,
        ),
        one_plus_one_es_cobyla=providers.Factory(
            baselines.MemeticOnePlusOneESOptimizer,
            fitness_evaluator=optimization.evaluator,
            mutation=evolutionary_algorithm.random_mutation_selector,
            observer=optimization.observer,
            max_evaluations=config.evolution.max_evaluations,
            phase_a_fraction=config.evolution.memetic_phase_a_fraction,
            cobyla_rhobeg=config.evolution.cobyla_rhobeg,
        ),
        hea_cobyla=providers.Factory(
            baselines.FixedAnsatzVQEBaseline,
            fitness_evaluator=optimization.evaluator,
            observer=optimization.observer,
            num_qubits=config.quantum.num_qubits,
            num_layers=config.evolution.hea_layers,
            max_evaluations=config.evolution.max_evaluations,
            cobyla_rhobeg=config.evolution.cobyla_rhobeg,
        ),
        default=_ga_optimizer,
    )

    # 1. Cria um modelo de hardware genérico com topologia e seed explícitas
    generic_backend = providers.Factory(
        _build_generic_backend,
        num_qubits=config.quantum.num_qubits,
        coupling_map_type=config.quantum.coupling_map_type,
        seed=config.quantum.backend_seed,
    )

    # 2. Envelopa o backend genérico em um AerSimulator com fallback GPU->CPU
    simulation_backend = providers.Factory(
        _build_simulation_backend,
        backend=generic_backend,
    )

    quantum_executor = providers.Factory(
        quantum_executor.QiskitExecutor,
        adapter=circuit.qiskit_adapter,
        backend=simulation_backend,
        default_seed_simulator=42,
        seed_transpiler=42,
    )

    error_analyzer = providers.Factory(error_analyzer.ErrorAnalyzer, executor=quantum_executor)


class ExperimentContainer(containers.DeclarativeContainer):
    config = providers.Configuration()
    runner = providers.Factory(
        runner.ExperimentRunner,
        config=config,
        test_filename=config.test_filename,
        container=AppContainer,
    )
