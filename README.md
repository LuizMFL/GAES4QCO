# GAES4QCO

**Genetic Algorithms and Evolution Strategies for Quantum Circuit Optimization** (`gaes4qco`) is a modular evolutionary testbed for synthesizing and optimizing gate-based quantum circuits targeting entangled quantum states under NISQ constraints.

## Features

- **Hybrid Evolutionary Pipeline:** Multi-phase $(\mu + \lambda)$ optimization supporting fixed or diversity-adaptive rates, UCB multi-armed bandit operator selection, $(1+1)$-ES continuous step-size adaptation, fitness sharing niching, and NSGA-II / CNOT-penalty multi-objective selection.
- **Paired Baselines:** Unified `IOptimizer` interface with `Optimizer` (GA/GA+ES), `RandomSearchOptimizer`, and `OnePlusOneESOptimizer` under an exact shared evaluation budget (`CountingFitnessEvaluator`).
- **Deterministic Hardware-Aware Evaluation:** Qiskit `AerSimulator` density-matrix simulation with explicit `seed_simulator`, `seed_transpiler`, `coupling_map` topologies (`line`, `ring`), and automatic GPU-to-CPU fallback.
- **Reproducible Experimentation:** SHA-256 hashed experiment configs, JSON progress/evaluation logs, and checkpointing.

## Installation (Python 3.11)

Requires `qiskit >= 1.4.2, < 2.0.0` and `qiskit-aer >= 0.15.1, < 0.17.0` (patched against `CVE-2025-2000` and `CVE-2025-1403`).

```bash
uv venv --python /usr/bin/python3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Optional GPU backend support (requires CUDA 11 runtime):

```bash
uv pip install --python .venv/bin/python -e ".[dev,gpu]"
```

## Running Unit Tests

```bash
.venv/bin/pytest -v unit_tests/
```

## Generating Benchmark Targets

```bash
.venv/bin/python src/gaes4qco/generate_benchmarks.py --only-dicke
```

## License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
