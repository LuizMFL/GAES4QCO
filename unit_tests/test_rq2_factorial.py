from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import build_stage7_qsp_suite as suite
import pytest
import rq2_factorial_suite as fact

ROW_INVARIANT_KEYS = (
    "population_size",
    "elitism_size",
    "tournament_size",
    "c_factor",
    "optimizer_type",
    "resume_from_checkpoint",
    "max_evaluations",
)
PHASE_INVARIANT_KEYS = (
    "fitness_evaluator",
    "use_stepsize",
    "use_adaptive_rates",
    "use_bandit_mutation",
    "use_fitness_sharing",
    "mutation_rate",
    "parent_selection",
    "survivor_selection",
)


def _spec(name: str = "Haar-4") -> suite.TargetSpec:
    base = {s.name: s for s in suite.TARGET_SPECS}[name]
    return suite.TargetSpec(
        base.name,
        base.num_qubits,
        base.target_relpath,
        (100,),
        150,
        base.min_depth,
        base.target_depth,
        base.max_depth,
        base.max_allowed_cx,
    )


def _pm_eff(pc: float, pm: float) -> float:
    return 1.0 - pc * (1.0 - pm)


def test_new_and_archived_cells_are_the_four_factorial_cells() -> None:
    assert set(fact.NEW_CELLS) == {"Fact_P100_XoverOn", "Fact_P10_XoverOn"}
    assert fact.ARCHIVED_ALIASES == {
        "MutationOnlyGA_P100": "Fact_P100_XoverOff",
        "MuPlusLambdaES_P10": "Fact_P10_XoverOff",
    }
    assert set(fact.ALL_CELLS) == {
        "Fact_P100_XoverOn",
        "Fact_P100_XoverOff",
        "Fact_P10_XoverOn",
        "Fact_P10_XoverOff",
    }


@pytest.mark.parametrize(
    ("on_cell", "off_alias", "pop", "elite", "gens"),
    [
        ("Fact_P100_XoverOn", "MutationOnlyGA_P100", 100, 10, 1000),
        ("Fact_P10_XoverOn", "MuPlusLambdaES_P10", 10, 2, 5000),
    ],
)
def test_xover_on_off_differ_solely_in_crossover_rate(
    on_cell: str, off_alias: str, pop: int, elite: int, gens: int
) -> None:
    spec = _spec()
    on = fact.build_factorial_config_dict(spec, on_cell, 100, results_subdir="x")
    off = suite.build_method_config_dict(spec, off_alias, 100, results_subdir="x")

    for key in ROW_INVARIANT_KEYS:
        assert on[key] == off[key], key
    assert on["population_size"] == pop
    assert on["elitism_size"] == elite
    assert on["tournament_size"] == 3
    assert on["c_factor"] == 0.85
    assert on["resume_from_checkpoint"] is True

    assert len(on["phases"]) == len(off["phases"]) == 1
    p_on, p_off = on["phases"][0], off["phases"][0]
    for key in PHASE_INVARIANT_KEYS:
        assert p_on[key] == p_off[key], key
    assert p_on["fitness_evaluator"] == "CNOT_PENALTY"
    assert p_on["generations"] == p_off["generations"] == gens
    assert p_on["use_stepsize"] is True
    assert p_on["use_adaptive_rates"] is False
    assert p_on["use_bandit_mutation"] is False
    assert p_on["use_fitness_sharing"] is False

    assert p_on["crossover_rate"] == pytest.approx(0.70)
    assert p_off["crossover_rate"] == pytest.approx(0.0)
    assert p_on["crossover_strategy"] == "blockwise"
    assert p_off["crossover_strategy"] == "singlepoint"
    assert _pm_eff(p_on["crossover_rate"], p_on["mutation_rate"]) == pytest.approx(1.0)
    assert _pm_eff(p_off["crossover_rate"], p_off["mutation_rate"]) == pytest.approx(1.0)
    assert fact.effective_mutation_rate(p_on["crossover_rate"], p_on["mutation_rate"]) == pytest.approx(1.0)

    # Everything outside phases differs only by metadata.method.
    on_top = {k: v for k, v in on.items() if k not in ("phases", "metadata")}
    off_top = {k: v for k, v in off.items() if k not in ("phases", "metadata")}
    assert on_top == off_top
    assert on["metadata"]["method"] == on_cell


def test_unknown_cell_rejected() -> None:
    with pytest.raises(ValueError):
        fact.build_factorial_config_dict(_spec(), "Fact_P100_XoverOff", 100)


def test_archived_parity_against_real_controls() -> None:
    controls = suite.RQ2_TESTS_DIR
    if not controls.exists():
        pytest.skip("tests/Etapa7_RQ2_Controls ausente")
    checked = fact.verify_archived_control_parity(controls)
    assert checked == {"MutationOnlyGA_P100": 132, "MuPlusLambdaES_P10": 132}


def test_archived_parity_detects_mismatch(tmp_path: Path) -> None:
    spec = _spec()
    cfg = suite.build_method_config_dict(spec, "MutationOnlyGA_P100", 100, results_subdir="x")
    cfg["phases"][0]["crossover_rate"] = 0.7
    (tmp_path / "bad.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        fact.verify_archived_control_parity(tmp_path)


def test_generate_factorial_suite_writes_unique_configs(tmp_path: Path) -> None:
    spec = _spec()
    configs, files = fact.generate_factorial_suite(
        suite_dir=tmp_path / "suite",
        results_subdir=str(tmp_path / "runs"),
        target_specs=(spec,),
    )
    assert len(configs) == len(files) == 2 * len(spec.seeds)
    names = sorted(p.name for p in (tmp_path / "suite").glob("*.json"))
    assert names == [
        "QSP_4q_Haar-4_Fact_P100_XoverOn_seed100.json",
        "QSP_4q_Haar-4_Fact_P10_XoverOn_seed100.json",
    ]
    for p in (tmp_path / "suite").glob("*.json"):
        raw = json.loads(p.read_text(encoding="utf-8"))
        assert raw["resume_from_checkpoint"] is True
        assert raw["phases"][0]["crossover_rate"] == pytest.approx(0.70)


def test_full_suite_size_is_264() -> None:
    assert fact.expected_new_run_count() == 264


def _fake_archived(method: str, spec: suite.TargetSpec) -> list[dict[str, Any]]:
    return [
        {
            "num_qubits": spec.num_qubits,
            "target": spec.name,
            "method": method,
            "seed": 100,
            "topology": topo,
            "final_stopping_reason": "max_evaluations_reached",
            "tvd_exact": 0.1,
            "noisy_fidelity": 0.5,
        }
        for topo in ("line_4", "ring_4")
    ]


def test_merge_remaps_archived_and_keeps_new(tmp_path: Path) -> None:
    spec = _spec()
    archived = _fake_archived("MutationOnlyGA_P100", spec) + _fake_archived("MuPlusLambdaES_P10", spec)
    archived += _fake_archived("StaticGA_Matched", spec)  # must be ignored
    new = _fake_archived("Fact_P100_XoverOn", spec) + _fake_archived("Fact_P10_XoverOn", spec)
    merged = fact.merge_factorial_records(new, archived)
    assert len(merged) == 8
    by_method: dict[str, list[dict[str, Any]]] = {}
    for rec in merged:
        by_method.setdefault(rec["method"], []).append(rec)
    assert set(by_method) == set(fact.ALL_CELLS)
    for cell, recs in by_method.items():
        assert len(recs) == 2
        if cell.endswith("XoverOff"):
            alias = {v: k for k, v in fact.ARCHIVED_ALIASES.items()}[cell]
            assert all(r["archived_alias"] == alias for r in recs)
        else:
            assert all("archived_alias" not in r for r in recs)
    # input records are not mutated
    assert all(r["method"] != "Fact_P100_XoverOff" for r in archived)


def test_merge_rejects_missing_archived_cell() -> None:
    spec = _spec()
    with pytest.raises(ValueError):
        fact.merge_factorial_records(_fake_archived("Fact_P100_XoverOn", spec), [])


def test_validate_payload_counts() -> None:
    spec = _spec()
    archived = _fake_archived("MutationOnlyGA_P100", spec) + _fake_archived("MuPlusLambdaES_P10", spec)
    new = _fake_archived("Fact_P100_XoverOn", spec) + _fake_archived("Fact_P10_XoverOn", spec)
    merged = fact.merge_factorial_records(new, archived)
    fact.validate_factorial_records(merged, expected_per_cell=2)
    with pytest.raises(ValueError):
        fact.validate_factorial_records(merged[:-1], expected_per_cell=2)


def test_smoke_end_to_end_150_evals(tmp_path: Path) -> None:
    payload = fact.run_factorial_smoke(workers=2, base_dir=tmp_path, budget=150)
    recs = payload["records"]
    assert len(recs) == 8  # 4 cells * 1 target-seed * 2 topologies
    assert {r["method"] for r in recs} == set(fact.ALL_CELLS)
    for r in recs:
        assert 0.0 <= float(r["noisy_fidelity"]) <= 1.0
        assert "tvd_exact" in r
    new_recs = [r for r in recs if r["method"] in fact.NEW_CELLS]
    assert len(new_recs) == 4
    for r in new_recs:
        assert r["total_evaluations"] >= 150
        assert r["final_stopping_reason"] == "max_evaluations_reached"
    assert (tmp_path / "rq2_factorial_smoke.json").exists()
