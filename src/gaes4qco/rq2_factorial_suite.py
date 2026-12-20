"""PHASE_03A: de-confounded 2x2 factorial RQ2 ablation (population P x crossover On/Off at p_m^eff = 1.0).

Cells (all single-phase CNOT_PENALTY GA, step-size c=0.85, no adaptive rates / bandit / sharing, tournament k=3):

* ``Fact_P100_XoverOn``  (P=100, E=10, p_c=0.70, p_m=1.0, blockwise, 1000 gens)  -> new runs
* ``Fact_P100_XoverOff`` (P=100, E=10, p_c=0.00, p_m=1.0, singlepoint, 1000 gens) -> archived ``MutationOnlyGA_P100``
* ``Fact_P10_XoverOn``   (P=10,  E=2,  p_c=0.70, p_m=1.0, blockwise, 5000 gens)  -> new runs
* ``Fact_P10_XoverOff``  (P=10,  E=2,  p_c=0.00, p_m=1.0, singlepoint, 5000 gens) -> archived ``MuPlusLambdaES_P10``

Because uncrossed clones are always mutated (p_m = 1), p_m^eff = 1 - p_c (1 - p_m) = 1.0 in every cell.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import statistics
import tempfile
import time
from collections import defaultdict
from multiprocessing import cpu_count
from pathlib import Path
from typing import Any

from build_stage7_qsp_suite import (
    DEFAULT_SEED,
    DEFAULT_SHOTS,
    OUTPUT_DIR,
    PROJECT_ROOT,
    RQ2_EVAL_JSON,
    RQ2_TESTS_DIR,
    TARGET_SPECS,
    TargetSpec,
    build_method_config_dict,
    config_filename,
    evaluate_stage7_noisy,
)
from experiment.config import ExperimentConfig
from experiment.parallel_manager import ParallelExperimentManager
from experiment.test_loader import TestConfigLoader

LOGGER = logging.getLogger(__name__)

FACTORIAL_TESTS_DIR = PROJECT_ROOT / "tests" / "Etapa7_RQ2_Factorial"
FACTORIAL_RESULTS_SUBDIR = "results/paper_natcomp/runs/rq2_factorial"
FACTORIAL_RUNS_DIR = PROJECT_ROOT / FACTORIAL_RESULTS_SUBDIR
FACTORIAL_EVAL_JSON = OUTPUT_DIR / "rq2_factorial_evaluation.json"
NEW_CELLS_NOISY_JSON = FACTORIAL_RUNS_DIR / "new_cells_noisy_evaluation.json"

CROSSOVER_ON_RATE = 0.70
FORCED_MUTATION_RATE = 1.0

# New cell id -> archived control (XoverOff twin) from which the config is derived.
NEW_CELLS: dict[str, str] = {
    "Fact_P100_XoverOn": "MutationOnlyGA_P100",
    "Fact_P10_XoverOn": "MuPlusLambdaES_P10",
}
# Archived control alias -> factorial cell id.
ARCHIVED_ALIASES: dict[str, str] = {
    "MutationOnlyGA_P100": "Fact_P100_XoverOff",
    "MuPlusLambdaES_P10": "Fact_P10_XoverOff",
}
ALL_CELLS: tuple[str, ...] = (
    "Fact_P100_XoverOn",
    "Fact_P100_XoverOff",
    "Fact_P10_XoverOn",
    "Fact_P10_XoverOff",
)
# Expected (P, E, generations) of the archived controls.
ARCHIVED_EXPECTED: dict[str, tuple[int, int, int]] = {
    "MutationOnlyGA_P100": (100, 10, 1000),
    "MuPlusLambdaES_P10": (10, 2, 5000),
}


def effective_mutation_rate(crossover_rate: float, mutation_rate: float) -> float:
    """p_m^eff = (1 - p_c) * 1 + p_c * p_m = 1 - p_c (1 - p_m)."""
    return 1.0 - crossover_rate * (1.0 - mutation_rate)


def expected_new_run_count(target_specs: tuple[TargetSpec, ...] = TARGET_SPECS) -> int:
    return sum(len(spec.seeds) for spec in target_specs) * len(NEW_CELLS)


def build_factorial_config_dict(
    spec: TargetSpec,
    cell: str,
    seed: int,
    results_subdir: str | None = None,
) -> dict[str, Any]:
    """Config of a new XoverOn cell: its archived XoverOff twin with only crossover (rate + strategy) switched on."""
    if cell not in NEW_CELLS:
        raise ValueError(f"Celula fatorial nao executavel (somente {sorted(NEW_CELLS)}): {cell}")
    effective_subdir = FACTORIAL_RESULTS_SUBDIR if results_subdir is None else results_subdir
    cfg = build_method_config_dict(spec, NEW_CELLS[cell], seed, results_subdir=effective_subdir)
    cfg["metadata"]["method"] = cell
    phases = cfg["phases"]
    if len(phases) != 1:
        raise RuntimeError("Celulas fatoriais devem ter exatamente 1 fase.")
    phases[0]["crossover_rate"] = CROSSOVER_ON_RATE
    phases[0]["mutation_rate"] = FORCED_MUTATION_RATE
    phases[0]["crossover_strategy"] = "blockwise"
    cfg["resume_from_checkpoint"] = True
    if abs(effective_mutation_rate(CROSSOVER_ON_RATE, FORCED_MUTATION_RATE) - 1.0) > 1e-12:
        raise RuntimeError("p_m^eff != 1.0")
    return cfg


def generate_factorial_suite(
    suite_dir: Path = FACTORIAL_TESTS_DIR,
    results_subdir: str = FACTORIAL_RESULTS_SUBDIR,
    target_specs: tuple[TargetSpec, ...] = TARGET_SPECS,
) -> tuple[list[ExperimentConfig], list[str]]:
    """Gera os JSONs das 2 celulas XoverOn (264 no suite completo) e valida unicidade dos caminhos de resultado."""
    suite_dir.mkdir(parents=True, exist_ok=True)
    expected_filenames: set[str] = set()
    expected_count = expected_new_run_count(target_specs)

    for spec in target_specs:
        if not (PROJECT_ROOT / spec.target_relpath).exists():
            raise FileNotFoundError(f"Circuito alvo ausente: {PROJECT_ROOT / spec.target_relpath}")
        for cell in NEW_CELLS:
            for seed in spec.seeds:
                fname = config_filename(spec, cell, seed)
                expected_filenames.add(fname)
                cfg_dict = build_factorial_config_dict(spec, cell, seed, results_subdir=results_subdir)
                (suite_dir / fname).write_text(json.dumps(cfg_dict, indent=4), encoding="utf-8")

    for stale_path in suite_dir.glob("*.json"):
        if stale_path.name not in expected_filenames:
            stale_path.unlink()

    loader = TestConfigLoader(suite_dir)
    configs, filepaths = loader.load_all(update_json=True)
    if len(configs) != expected_count:
        raise RuntimeError(f"Esperado {expected_count} configuracoes, carregado {len(configs)}.")

    budgets = {spec.name: spec.budget for spec in target_specs}
    final_paths: list[str] = []
    for cfg, fname in zip(configs, filepaths):
        paths = list(cfg.config_file_path)
        if not paths:
            raise RuntimeError("Configuracao sem fases.")
        if cfg.phases[-1].fidelity_threshold_stop is not None:
            raise RuntimeError("fidelity_threshold_stop deve ser None na fase final.")
        meta = json.loads((suite_dir / fname).read_text(encoding="utf-8")).get("metadata", {})
        if cfg.max_evaluations != budgets[str(meta.get("target", ""))]:
            raise RuntimeError(f"Orcamento inconsistente em {fname}: {cfg.max_evaluations}")
        final_paths.append(paths[-1])
    if len(set(final_paths)) != expected_count:
        raise RuntimeError(f"Colisao nos caminhos de resultado: {len(set(final_paths))} unicos de {expected_count}.")
    return configs, filepaths


def verify_archived_control_parity(controls_dir: Path = RQ2_TESTS_DIR) -> dict[str, int]:
    """Verifica em cada JSON arquivado que os controles batem com a linha fatorial XoverOff correspondente."""
    counts: dict[str, int] = {alias: 0 for alias in ARCHIVED_ALIASES}
    for json_path in sorted(controls_dir.glob("*.json")):
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        alias = str(raw.get("metadata", {}).get("method", ""))
        if alias not in ARCHIVED_ALIASES:
            continue
        pop, elite, gens = ARCHIVED_EXPECTED[alias]
        phases = raw.get("phases", [])
        problems: list[str] = []
        if len(phases) != 1:
            problems.append(f"phases={len(phases)}")
        else:
            ph = phases[0]
            checks: dict[str, tuple[Any, Any]] = {
                "population_size": (raw.get("population_size"), pop),
                "elitism_size": (raw.get("elitism_size"), elite),
                "tournament_size": (raw.get("tournament_size"), 3),
                "c_factor": (raw.get("c_factor"), 0.85),
                "optimizer_type": (raw.get("optimizer_type"), "ga"),
                "fitness_evaluator": (ph.get("fitness_evaluator"), "CNOT_PENALTY"),
                "use_stepsize": (ph.get("use_stepsize"), True),
                "use_adaptive_rates": (ph.get("use_adaptive_rates"), False),
                "use_bandit_mutation": (ph.get("use_bandit_mutation"), False),
                "use_fitness_sharing": (ph.get("use_fitness_sharing"), False),
                "crossover_rate": (float(ph.get("crossover_rate", -1.0)), 0.0),
                "mutation_rate": (float(ph.get("mutation_rate", -1.0)), 1.0),
                "crossover_strategy": (ph.get("crossover_strategy"), "singlepoint"),
                "generations": (ph.get("generations"), gens),
            }
            problems.extend(f"{k}={got!r}!={want!r}" for k, (got, want) in checks.items() if got != want)
        if problems:
            raise ValueError(f"Controle arquivado {json_path.name} ({alias}) fora da especificacao: {problems}")
        counts[alias] += 1
    return counts


def merge_factorial_records(
    new_records: list[dict[str, Any]],
    archived_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remapeia os registros arquivados XoverOff para o id fatorial e os une aos registros novos XoverOn."""
    merged: list[dict[str, Any]] = []
    seen_aliases: set[str] = set()
    for rec in archived_records:
        alias = rec.get("method")
        if alias not in ARCHIVED_ALIASES:
            continue
        seen_aliases.add(str(alias))
        copied = copy.deepcopy(rec)
        copied["method"] = ARCHIVED_ALIASES[str(alias)]
        copied["archived_alias"] = str(alias)
        merged.append(copied)
    missing = set(ARCHIVED_ALIASES) - seen_aliases
    if missing:
        raise ValueError(f"Registros arquivados ausentes para: {sorted(missing)}")
    for rec in new_records:
        if rec.get("method") not in NEW_CELLS:
            raise ValueError(f"Registro novo com metodo inesperado: {rec.get('method')}")
        merged.append(copy.deepcopy(rec))
    order = {cell: i for i, cell in enumerate(ALL_CELLS)}
    merged.sort(
        key=lambda r: (order[r["method"]], int(r["num_qubits"]), str(r["target"]), int(r["seed"]), str(r["topology"]))
    )
    return merged


def validate_factorial_records(records: list[dict[str, Any]], expected_per_cell: int = 264) -> None:
    if len(records) != expected_per_cell * len(ALL_CELLS):
        raise ValueError(f"Esperado {expected_per_cell * len(ALL_CELLS)} registros, obtido {len(records)}.")
    if {r["method"] for r in records} != set(ALL_CELLS):
        raise ValueError("Conjunto de celulas fatoriais inesperado.")
    for cell in ALL_CELLS:
        cell_recs = [r for r in records if r["method"] == cell]
        if len(cell_recs) != expected_per_cell:
            raise ValueError(f"{cell}: esperado {expected_per_cell}, obtido {len(cell_recs)}.")
        for r in cell_recs:
            if r["final_stopping_reason"] != "max_evaluations_reached":
                raise ValueError(f"{cell}: parada inesperada {r['final_stopping_reason']}")
            if "tvd_exact" not in r or not 0.0 <= float(r["noisy_fidelity"]) <= 1.0:
                raise ValueError(f"{cell}: registro ruidoso invalido.")


def summarize_factorial(records: list[dict[str, Any]], fidelity_key: str = "noisy_fidelity") -> dict[str, Any]:
    """Medianas por celula e efeitos fatoriais descritivos (medianas das medias pareadas por bloco alvo-seed)."""
    by_cell: dict[str, dict[tuple[str, int], list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_cell[r["method"]][(str(r["target"]), int(r["seed"]))].append(float(r[fidelity_key]))
    block_vals = {
        cell: {k: statistics.fmean(v) for k, v in blocks.items()} for cell, blocks in by_cell.items()
    }
    medians = {cell: statistics.median(blocks.values()) for cell, blocks in block_vals.items()}
    blocks_common = set.intersection(*(set(b) for b in block_vals.values())) if block_vals else set()

    def eff(pos: tuple[str, ...], neg: tuple[str, ...]) -> float:
        diffs = [
            statistics.fmean(block_vals[c][k] for c in pos) - statistics.fmean(block_vals[c][k] for c in neg)
            for k in sorted(blocks_common)
        ]
        return statistics.median(diffs) if diffs else float("nan")

    return {
        "fidelity_key": fidelity_key,
        "n_blocks": len(blocks_common),
        "cell_medians": medians,
        "median_paired_effects": {
            "crossover_main (On-Off)": eff(
                ("Fact_P100_XoverOn", "Fact_P10_XoverOn"), ("Fact_P100_XoverOff", "Fact_P10_XoverOff")
            ),
            "population_main (P100-P10)": eff(
                ("Fact_P100_XoverOn", "Fact_P100_XoverOff"), ("Fact_P10_XoverOn", "Fact_P10_XoverOff")
            ),
            "interaction (crossover_effect@P100 - crossover_effect@P10)": statistics.median(
                [
                    (block_vals["Fact_P100_XoverOn"][k] - block_vals["Fact_P100_XoverOff"][k])
                    - (block_vals["Fact_P10_XoverOn"][k] - block_vals["Fact_P10_XoverOff"][k])
                    for k in sorted(blocks_common)
                ]
            )
            if blocks_common
            else float("nan"),
        },
    }


def _load_archived_records(archived_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(archived_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = payload["records"]
    return records


def assemble_factorial_payload(
    new_records: list[dict[str, Any]],
    archived_records: list[dict[str, Any]],
    shots: int,
    archived_source: str,
) -> dict[str, Any]:
    merged = merge_factorial_records(new_records, archived_records)
    return {
        "metadata": {
            "total_records": len(merged),
            "shots": shots,
            "seed_mode": "paired_run_seed",
            "backend_calibration_seed": DEFAULT_SEED,
            "routing_optimization_levels": [0, 3],
            "canonical_optimization_level": 3,
            "cells": list(ALL_CELLS),
            "p_m_eff": 1.0,
            "crossover_on_rate": CROSSOVER_ON_RATE,
            "archived_aliases": dict(ARCHIVED_ALIASES),
            "archived_source": archived_source,
            "summary": summarize_factorial(merged),
        },
        "records": merged,
    }


def evaluate_and_assemble(
    suite_dir: Path,
    new_noisy_path: Path,
    output_path: Path,
    archived_path: Path,
    workers: int,
    shots: int,
    expected_per_cell: int | None,
) -> dict[str, Any]:
    new_records = evaluate_stage7_noisy(suite_dir=suite_dir, output_path=new_noisy_path, workers=workers, shots=shots)
    archived = _load_archived_records(archived_path)
    payload = assemble_factorial_payload(new_records, archived, shots=shots, archived_source=archived_path.name)
    if expected_per_cell is not None:
        validate_factorial_records(payload["records"], expected_per_cell=expected_per_cell)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


def run_factorial_all(workers: int, assemble_only: bool = False) -> dict[str, Any]:
    FACTORIAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - [%(processName)s] - %(message)s",
        handlers=[logging.FileHandler(FACTORIAL_RUNS_DIR / "rq2_factorial_execution.log", mode="a", encoding="utf-8")],
    )
    t_start = time.perf_counter()
    print("🔎 0/4 Verificando paridade dos controles arquivados (MutationOnlyGA_P100 / MuPlusLambdaES_P10)...")
    parity = verify_archived_control_parity(RQ2_TESTS_DIR)
    if parity != {"MutationOnlyGA_P100": 132, "MuPlusLambdaES_P10": 132}:
        raise RuntimeError(f"Controles arquivados incompletos: {parity}")

    print("📦 1/4 Gerando e validando os 264 JSONs em Etapa7_RQ2_Factorial...")
    configs, filepaths = generate_factorial_suite()
    if not assemble_only:
        print(f"🚀 2/4 Executando {len(configs)} runs XoverOn com {workers} workers (resume_from_checkpoint=True)...")
        ParallelExperimentManager(configs=configs, filepaths=filepaths, max_processes=workers).run_all()
    print("🔊 3/4 Avaliando ruido NISQ (line/ring, O0/O3) das 2 celulas novas e mesclando com arquivadas...")
    payload = evaluate_and_assemble(
        suite_dir=FACTORIAL_TESTS_DIR,
        new_noisy_path=NEW_CELLS_NOISY_JSON,
        output_path=FACTORIAL_EVAL_JSON,
        archived_path=RQ2_EVAL_JSON,
        workers=workers,
        shots=DEFAULT_SHOTS,
        expected_per_cell=264,
    )
    print(f"💾 4/4 {len(payload['records'])} registros fatoriais salvos em {FACTORIAL_EVAL_JSON}")
    print(json.dumps(payload["metadata"]["summary"], indent=2))
    print(f"🏁 Pipeline fatorial completo em {time.perf_counter() - t_start:.1f}s.")
    return payload


def run_factorial_smoke(
    workers: int,
    base_dir: Path | None = None,
    budget: int = 150,
) -> dict[str, Any]:
    """Smoke (budget=150 avaliacoes) em diretorio temporario: roda as 4 celulas em Haar-4 / seed 100 e monta o JSON."""
    own_tmp: tempfile.TemporaryDirectory[str] | None = None
    if base_dir is None:
        own_tmp = tempfile.TemporaryDirectory(prefix="gaes4qco_factorial_smoke_")
        base_dir = Path(own_tmp.name)
    try:
        base_spec = next(s for s in TARGET_SPECS if s.name == "Haar-4")
        spec = TargetSpec(
            base_spec.name,
            base_spec.num_qubits,
            base_spec.target_relpath,
            (100,),
            budget,
            base_spec.min_depth,
            base_spec.target_depth,
            base_spec.max_depth,
            base_spec.max_allowed_cx,
        )
        runs_rel = str(base_dir / "runs")
        on_dir = base_dir / "factorial_tests"
        off_dir = base_dir / "archived_tests"
        off_dir.mkdir(parents=True, exist_ok=True)

        on_configs, on_files = generate_factorial_suite(
            suite_dir=on_dir, results_subdir=runs_rel, target_specs=(spec,)
        )
        # Stand-in "archived" XoverOff controls run at the same smoke budget.
        for alias in ARCHIVED_ALIASES:
            cfg = build_method_config_dict(spec, alias, 100, results_subdir=runs_rel + "_off")
            (off_dir / config_filename(spec, alias, 100)).write_text(json.dumps(cfg, indent=4), encoding="utf-8")
        off_configs, off_files = TestConfigLoader(off_dir).load_all(update_json=True)

        ParallelExperimentManager(
            configs=on_configs + off_configs,
            filepaths=on_files + off_files,
            max_processes=max(1, min(workers, len(on_configs) + len(off_configs))),
        ).run_all()

        shots = 1024
        eff_workers = max(1, min(workers, 4))
        off_records = evaluate_stage7_noisy(
            suite_dir=off_dir, output_path=base_dir / "smoke_archived_noisy.json", workers=eff_workers, shots=shots
        )
        archived_path = base_dir / "smoke_archived_rq2.json"
        archived_path.write_text(json.dumps({"records": off_records}), encoding="utf-8")
        payload = evaluate_and_assemble(
            suite_dir=on_dir,
            new_noisy_path=base_dir / "smoke_new_noisy.json",
            output_path=base_dir / "rq2_factorial_smoke.json",
            archived_path=archived_path,
            workers=eff_workers,
            shots=shots,
            expected_per_cell=2,
        )
        return payload
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PHASE_03A: 2x2 factorial RQ2 de-confounding suite (P x crossover).")
    parser.add_argument("--generate-only", action="store_true", help="Gera/valida os 264 JSONs XoverOn.")
    parser.add_argument("--smoke", action="store_true", help="Smoke de 150 avaliacoes em diretorio temporario.")
    parser.add_argument("--run-all", action="store_true", help="Executa 264 runs + ruido + merge (1.056 registros).")
    parser.add_argument(
        "--assemble-only",
        action="store_true",
        help="Pula a execucao dos runs (usa checkpoints existentes): reavalia ruido e remonta o JSON.",
    )
    parser.add_argument("--workers", type=int, default=max(1, min(10, cpu_count())))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    executed = False
    if args.generate_only:
        configs, _ = generate_factorial_suite()
        print(f"✅ {len(configs)} JSONs fatoriais gerados em {FACTORIAL_TESTS_DIR}")
        executed = True
    if args.smoke:
        t0 = time.perf_counter()
        payload = run_factorial_smoke(workers=args.workers)
        print(f"✅ Smoke fatorial OK: {len(payload['records'])} registros em {time.perf_counter() - t0:.1f}s")
        executed = True
    if args.run_all or args.assemble_only:
        run_factorial_all(workers=args.workers, assemble_only=args.assemble_only and not args.run_all)
        executed = True
    if not executed:
        raise SystemExit("Especifique --generate-only, --smoke, --run-all ou --assemble-only.")


if __name__ == "__main__":
    main()
