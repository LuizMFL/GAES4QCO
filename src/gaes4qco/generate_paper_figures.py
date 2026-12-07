from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "paper_natcomp"
PAPER_OUT_DIR = Path("/home/LuizMFL/Projects/sci-studio/papers/gaes4qco-natcomp")

# ---------------------------------------------------------------------------
# Springer Nature (Natural Computing) visual specification
# ---------------------------------------------------------------------------
FIG_WIDTH_MM = 174.0
FIG_WIDTH_IN = FIG_WIDTH_MM / 25.4  # 6.8504 inches (~493.23 pt)

METHODS_ORDER: tuple[str, ...] = (
    "MultiPhase_AdaptiveGA",
    "MultiPhase_StaticGA",
    "SinglePhase_CoupledGA",
    "OnePlusOneES",
    "RandomSearch",
)

METHOD_LABELS: dict[str, str] = {
    "MultiPhase_AdaptiveGA": "MP-AdaptGA",
    "MultiPhase_StaticGA": "MP-StaticGA",
    "SinglePhase_CoupledGA": "SP-CoupledGA",
    "OnePlusOneES": "(1+1)-ES",
    "RandomSearch": "RandomSearch",
}

# Okabe-Ito colorblind-safe palette + B&W print discriminators
METHOD_STYLE: dict[str, dict[str, Any]] = {
    "MultiPhase_AdaptiveGA": {
        "color": "#0072B2",
        "ls": "-",
        "marker": "o",
        "hatch": "",
    },
    "MultiPhase_StaticGA": {
        "color": "#009E73",
        "ls": "--",
        "marker": "s",
        "hatch": "//",
    },
    "SinglePhase_CoupledGA": {
        "color": "#E69F00",
        "ls": "-.",
        "marker": "^",
        "hatch": "\\\\",
    },
    "OnePlusOneES": {
        "color": "#D55E00",
        "ls": ":",
        "marker": "D",
        "hatch": "xx",
    },
    "RandomSearch": {
        "color": "#CC79A7",
        "ls": (0, (3, 1, 1, 1)),
        "marker": "v",
        "hatch": "..",
    },
}


def configure_matplotlib() -> None:
    """Apply Springer Nature Natural Computing Matplotlib rcParams."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 8.5,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def _save_pdf(fig: Figure, filename: str) -> Path:
    """Save figure at exact 174 mm width without tight-bbox width distortion."""
    PAPER_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PAPER_OUT_DIR / filename
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Data loaders (100% real empirical JSONs)
# ---------------------------------------------------------------------------
def load_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_stage7_records() -> list[dict[str, Any]]:
    data = load_json(RESULTS_DIR / "stage7_noisy_evaluation.json")
    return list(data["records"])


def load_qiskit_baselines() -> list[dict[str, Any]]:
    data = load_json(RESULTS_DIR / "qiskit_deterministic_baselines.json")
    return list(data["records"])


def load_stages_1_to_6() -> dict[str, Any]:
    return load_json(RESULTS_DIR / "stages_1_to_6_audit.json")


def _build_phase0_index(p0_dir: Path) -> dict[tuple[int, int, str], Path]:
    """Index Phase 0 *_results.json files by (seed, num_qubits, target_name)."""
    index: dict[tuple[int, int, str], Path] = {}
    for cfg_path in p0_dir.glob("*_config.json"):
        cfg = load_json(cfg_path)
        key = (
            int(cfg["seed"]),
            int(cfg["num_qubits"]),
            Path(str(cfg["filename_target_circuit"])).name,
        )
        run_id = cfg_path.name.replace("_config.json", "")
        res_path = p0_dir / f"{run_id}_results.json"
        if res_path.exists():
            index[key] = res_path
    return index


def load_convergence_trajectories(
    stage7_records: list[dict[str, Any]],
    eval_grids_by_scale: dict[int, np.ndarray[Any, Any]],
) -> dict[tuple[str, str], dict[str, np.ndarray[Any, Any]]]:
    """Load real per-evaluation fidelity and depth trajectories from runs/.

    For MultiPhase methods, Phase 0 (40% of B(n): 8k/10k/12k evals) and Phase 1
    (60% of B(n): 12k/15k/18k evals) are concatenated cleanly using matched
    (seed, num_qubits, target) keys onto the scale-specific evaluation grid.
    Returns mapping (target, method) -> {'fidelity': (n_runs, len(grid)), 'depth': (n_runs, len(grid))}.
    """
    # Deduplicate by optimization run (line_n and ring_n share the same evolved circuit)
    unique_runs = [r for r in stage7_records if str(r["topology"]).startswith("line_")]
    p0_cache: dict[Path, dict[tuple[int, int, str], Path]] = {}
    grouped_fid: dict[tuple[str, str], list[np.ndarray[Any, Any]]] = defaultdict(list)
    grouped_dep: dict[tuple[str, str], list[np.ndarray[Any, Any]]] = defaultdict(list)

    for rec in unique_runs:
        nq = int(rec["num_qubits"])
        eval_grid = eval_grids_by_scale[nq]
        cf = Path(str(rec["circuit_file"]))
        if not cf.is_absolute():
            cf = REPO_ROOT / cf
        run_id = cf.parent.name.replace("_circuits", "")
        run_dir = cf.parent.parent
        res_path = run_dir / f"{run_id}_results.json"
        if not res_path.exists():
            continue

        evals_list: list[float] = []
        fids_list: list[float] = []
        deps_list: list[float] = []

        # Stitch Phase 0 before Phase 1 for MultiPhase runs
        offset = 0.0
        if "pha=1" in run_dir.name:
            p0_dir = run_dir.parent
            if p0_dir not in p0_cache:
                p0_cache[p0_dir] = _build_phase0_index(p0_dir)
            cfg1_path = run_dir / f"{run_id}_config.json"
            if cfg1_path.exists():
                cfg1 = load_json(cfg1_path)
                key0 = (
                    int(cfg1["seed"]),
                    int(cfg1["num_qubits"]),
                    Path(str(cfg1["filename_target_circuit"])).name,
                )
                p0_res_path = p0_cache[p0_dir].get(key0)
                if p0_res_path is not None and p0_res_path.exists():
                    p0_res = load_json(p0_res_path)
                    for g in p0_res.get("generations", []):
                        evals_list.append(float(g["total_evaluations"]))
                        fids_list.append(float(g["best_fidelity"]))
                        deps_list.append(float(g["best_depth"]))
                    if evals_list:
                        offset = evals_list[-1]

        res = load_json(res_path)
        for g in res.get("generations", []):
            evals_list.append(offset + float(g["total_evaluations"]))
            fids_list.append(float(g["best_fidelity"]))
            deps_list.append(float(g["best_depth"]))

        if not evals_list:
            continue

        x = np.asarray(evals_list, dtype=float)
        y_fid = np.asarray(fids_list, dtype=float)
        y_dep = np.asarray(deps_list, dtype=float)

        # Ensure strictly non-decreasing x for clean interpolation
        order = np.argsort(x, kind="mergesort")
        x = x[order]
        y_fid = y_fid[order]
        y_dep = y_dep[order]

        fid_interp = np.interp(eval_grid, x, y_fid, left=y_fid[0], right=y_fid[-1])
        dep_interp = np.interp(eval_grid, x, y_dep, left=y_dep[0], right=y_dep[-1])

        key = (str(rec["target"]), str(rec["method"]))
        grouped_fid[key].append(fid_interp)
        grouped_dep[key].append(dep_interp)

    out: dict[tuple[str, str], dict[str, np.ndarray[Any, Any]]] = {}
    for key, fid_arrays in grouped_fid.items():
        out[key] = {
            "fidelity": np.vstack(fid_arrays),
            "depth": np.vstack(grouped_dep[key]),
        }
    return out


# ---------------------------------------------------------------------------
# Figure 1: Modular Architecture Pipeline (Vector Diagram)
# ---------------------------------------------------------------------------
def generate_fig1_architecture() -> Path:
    """Fig. 1: Modular architecture pipeline of GAES4QCO (exact 174 mm width)."""
    fig_height_in = 3.25
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, fig_height_in))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.04)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 48.0)
    ax.axis("off")

    ax.text(
        50.0,
        46.2,
        "GAES4QCO Modular Architecture & Multi-Scale NISQ Evaluation Pipeline",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#111111",
    )

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: list[str],
        facecolor: str,
        edgecolor: str,
        linestyle: str = "-",
        hatch: str = "",
        title_bg: str | None = None,
    ) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.45,rounding_size=1.2",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.1,
            linestyle=linestyle,
            hatch=hatch,
            zorder=2,
        )
        ax.add_patch(box)
        if title_bg:
            header = FancyBboxPatch(
                (x, y + h - 4.4),
                w,
                4.4,
                boxstyle="round,pad=0.45,rounding_size=1.0",
                facecolor=title_bg,
                edgecolor=edgecolor,
                linewidth=0.9,
                zorder=3,
            )
            ax.add_patch(header)
            title_y = y + h - 2.2
            title_color = "#FFFFFF"
        else:
            title_y = y + h - 2.3
            title_color = "#111111"

        ax.text(
            x + w / 2.0,
            title_y,
            title,
            ha="center",
            va="center",
            fontsize=6.95,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        body_text = "\n".join(lines)
        ax.text(
            x + w / 2.0,
            y + (h - 4.8) / 2.0,
            body_text,
            ha="center",
            va="center",
            fontsize=6.3,
            color="#1A1A1A",
            linespacing=1.35,
            zorder=4,
        )

    def draw_arrow(
        p1: tuple[float, float],
        p2: tuple[float, float],
        label: str = "",
        rad: float = 0.0,
        ls: str = "-",
        color: str = "#222222",
        label_offset: tuple[float, float] = (0.0, 1.4),
    ) -> None:
        arr = FancyArrowPatch(
            p1,
            p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            linewidth=1.0,
            linestyle=ls,
            color=color,
            zorder=5,
        )
        ax.add_patch(arr)
        if label:
            mx = (p1[0] + p2[0]) / 2.0 + label_offset[0]
            my = (p1[1] + p2[1]) / 2.0 + label_offset[1]
            ax.text(
                mx,
                my,
                label,
                ha="center",
                va="center",
                fontsize=6.0,
                fontstyle="italic",
                color=color,
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "#FFFFFF",
                    "edgecolor": "none",
                    "alpha": 0.9,
                },
                zorder=6,
            )

    # Top row: 5 main modular stages
    y_top = 18.0
    h_top = 24.0

    draw_box(
        1.2,
        y_top,
        17.0,
        h_top,
        "1. ExperimentConfig",
        [
            "JSON Schema & Phases",
            "• n ∈ {4, 5, 6} qubits",
            "• Targets: GHZ, W,",
            "  Dicke-4-2, Haar-n",
            "• B(n): 20k/25k/30k",
            "• max_allowed_cx(n)",
            "• Deterministic seeds",
        ],
        facecolor="#F2F7FB",
        edgecolor="#0072B2",
        linestyle="-",
        title_bg="#0072B2",
    )

    draw_box(
        21.1,
        y_top,
        17.4,
        h_top,
        "2. AppContainer (DI)",
        [
            "Strict Constructor DI",
            "• Zero global state",
            "• Wires IOptimizer,",
            "  IFitnessEvaluator,",
            "  ISelection / Mutation",
            "• Phase transitions",
            "  & elitism transfer",
        ],
        facecolor="#F1FAF6",
        edgecolor="#009E73",
        linestyle="--",
        title_bg="#009E73",
    )

    draw_box(
        41.4,
        y_top,
        17.0,
        h_top,
        "3. IOptimizer Engine",
        [
            "Pluggable Search:",
            "• GeneticAlgorithm",
            "  - MP-AdaptGA",
            "  - MP-StaticGA",
            "  - SP-CoupledGA",
            "• OnePlusOneES",
            "• RandomSearch",
        ],
        facecolor="#FFF9EE",
        edgecolor="#E69F00",
        linestyle="-.",
        title_bg="#B87D00",
    )

    draw_box(
        61.3,
        y_top,
        17.2,
        h_top,
        "4. Genome & Fitness",
        [
            "Linkage Group Genome",
            "• Column-based circuit",
            "• Gate–param coupling",
            "IFitnessEvaluator:",
            "• Ideal Fidelity F(ψ)",
            "• Composite Penalty",
            "• Scalable CX cap",
        ],
        facecolor="#FDF3EE",
        edgecolor="#D55E00",
        linestyle=":",
        title_bg="#D55E00",
    )

    draw_box(
        81.4,
        y_top,
        17.4,
        h_top,
        "5. QiskitExecutor",
        [
            "IQuantumCircuitAdapter",
            "• Search: Statevector",
            "• Post-hoc NISQ Audit:",
            "  - Topologies: line_n,",
            "    ring_n (n=4,5,6)",
            "  - SABRE routing",
            "  - TVD, depth, SWAPs",
        ],
        facecolor="#FAF2F7",
        edgecolor="#CC79A7",
        linestyle="-",
        title_bg="#9E4B7A",
    )

    # Forward pipeline arrows
    y_mid = y_top + h_top / 2.0 - 1.5
    draw_arrow((18.7, y_mid), (20.6, y_mid))
    draw_arrow((39.0, y_mid), (40.9, y_mid))
    draw_arrow((58.9, y_mid), (60.8, y_mid))
    draw_arrow((79.0, y_mid), (80.9, y_mid))

    # Bottom row: Search Loop & Outputs (concise wrapped lines, zero overflow)
    draw_box(
        1.2,
        2.0,
        37.3,
        11.2,
        "Baselines & Reproducibility",
        [
            "• Qiskit transpile (opt_level ∈ {0..3})",
            "  on identical line_n / ring_n noise",
            "• JSONs: runs/*, stage7 (1,320 recs)",
        ],
        facecolor="#F7F7F7",
        edgecolor="#555555",
        linestyle=":",
    )

    draw_box(
        41.4,
        2.0,
        37.1,
        11.2,
        "Iterative Search Loop: B(n) = 20k/25k/30k",
        [
            "Statevector Fidelity + HW Penalty -> Select / Mutate",
            "Phase 0 (40%): Fidelity Discovery (8k/10k/12k)",
            "Phase 1 (60%): Pruning & Refinement (12k/15k/18k)",
        ],
        facecolor="#F7F7F7",
        edgecolor="#444444",
        linestyle="--",
    )

    draw_box(
        81.4,
        2.0,
        17.4,
        11.2,
        "Stats & Audit",
        [
            "• Wilcoxon, Cliff's δ",
            "• Holm-Bonferroni",
            "• Failure diagnostics",
        ],
        facecolor="#F7F7F7",
        edgecolor="#333333",
        linestyle="-",
    )

    # Loop arrows between Optimizer/Fitness and Loop box (non-overlapping labels)
    draw_arrow(
        (49.9, 13.7),
        (49.9, y_top - 0.5),
        label="next gen",
        label_offset=(-4.2, 0.0),
    )
    draw_arrow(
        (69.9, y_top - 0.5),
        (69.9, 13.7),
        label="fitness",
        label_offset=(3.6, 0.0),
    )
    # Audit arrow from QiskitExecutor to Statistical & Audit
    draw_arrow(
        (90.1, y_top - 0.5),
        (90.1, 13.7),
        label="1,320 evals",
        label_offset=(-4.8, 0.0),
    )
    # Arrow from Search Loop to Stats & Audit
    draw_arrow(
        (79.0, 7.6),
        (80.9, 7.6),
        ls="--",
    )

    return _save_pdf(fig, "fig1_architecture_pipeline.pdf")


# ---------------------------------------------------------------------------
# Figure 2: Stages 1-6 Ablation Evolution (4q)
# ---------------------------------------------------------------------------
def generate_fig2_ablation_stages1to6() -> Path:
    """Fig. 2: Stages 1-6 ablation evolution from stages_1_to_6_audit.json."""
    audit = load_stages_1_to_6()
    stages_dict: dict[str, Any] = audit["stages"]

    stage_keys = list(stages_dict.keys())
    short_labels = [
        "S1\nOperators",
        "S2\nFitness",
        "S3\nHeuristics",
        "S4\nMulti-Ph",
        "S5\nResilience",
        "S6\nUnified",
    ]
    stage_colors = [
        "#56B4E9",
        "#009E73",
        "#E69F00",
        "#0072B2",
        "#CC79A7",
        "#D55E00",
    ]
    stage_hatches = ["", "//", "\\\\", "xx", "..", "--"]

    fids_per_stage: list[list[float]] = []
    deps_per_stage: list[list[float]] = []
    xlabels: list[str] = []

    for idx, key in enumerate(stage_keys):
        runs = stages_dict[key]["runs"]
        fids = [float(r["final_best_fidelity"]) for r in runs]
        deps = [float(r["final_best_depth"]) for r in runs]
        fids_per_stage.append(fids)
        deps_per_stage.append(deps)
        xlabels.append(f"{short_labels[idx]}\n(n={len(runs)})")

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(FIG_WIDTH_IN, 2.95),
        constrained_layout=True,
    )

    rng = np.random.default_rng(42)
    positions = np.arange(1, len(stage_keys) + 1)

    for ax, data_list, ylabel, title, ylim in [
        (
            ax1,
            fids_per_stage,
            "Final Best Ideal Fidelity",
            "(a) Ideal Fidelity Across Stages (4q)",
            (0.0, 1.08),
        ),
        (
            ax2,
            deps_per_stage,
            "Final Best Logical Depth (columns)",
            "(b) Logical Depth Across Stages (4q)",
            (0.0, 44.0),
        ),
    ]:
        bp = ax.boxplot(
            data_list,
            positions=positions,
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.4},
            whiskerprops={"color": "#333333", "linewidth": 0.8},
            capprops={"color": "#333333", "linewidth": 0.8},
        )
        for patch, color, hatch in zip(bp["boxes"], stage_colors, stage_hatches):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
            patch.set_edgecolor("#111111")
            patch.set_linewidth(0.8)
            patch.set_hatch(hatch)

        medians = [float(np.median(vals)) for vals in data_list]
        for pos, vals in zip(positions, data_list):
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                pos + jitter,
                vals,
                s=9,
                color="#222222",
                alpha=0.45,
                edgecolors="none",
                zorder=3,
            )

        ax.plot(
            positions,
            medians,
            color="#111111",
            linestyle="-",
            marker="o",
            markersize=3.8,
            linewidth=1.0,
            zorder=4,
            label="Stage median",
        )
        for pos, med in zip(positions, medians):
            offset_y = 0.035 if ax is ax1 else 1.6
            fmt = f"{med:.3f}" if ax is ax1 else f"{med:.1f}"
            ax.text(
                pos,
                med + offset_y,
                fmt,
                ha="center",
                va="bottom",
                fontsize=6.3,
                fontweight="bold",
                color="#111111",
                bbox={
                    "boxstyle": "round,pad=0.12",
                    "facecolor": "#FFFFFF",
                    "edgecolor": "none",
                    "alpha": 0.78,
                },
                zorder=5,
            )

        ax.set_title(title, pad=5, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(positions)
        ax.set_xticklabels(xlabels, fontsize=6.4)
        ax.set_ylim(*ylim)
        ax.grid(axis="y")

    ax2.annotate(
        "47% median depth\nreduction (S1 -> S6)",
        xy=(6, float(np.median(deps_per_stage[-1]))),
        xytext=(3.7, 34.5),
        fontsize=6.5,
        fontweight="bold",
        color="#111111",
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 0.8},
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#FFF8E7",
            "edgecolor": "#555555",
            "lw": 0.6,
        },
    )

    return _save_pdf(fig, "fig2_ablation_stages1to6.pdf")


# ---------------------------------------------------------------------------
# Figure 3: Multi-Scale Convergence & Logical Depth Bloat (4q, 5q, 6q)
# ---------------------------------------------------------------------------
def generate_fig3_convergence_bloat(
    stage7_records: list[dict[str, Any]],
) -> Path:
    """Fig. 3: Convergence curves (median + IQR) and logical depth evolution."""
    scale_cfg: dict[int, dict[str, Any]] = {
        4: {
            "grid": np.linspace(0.0, 20000.0, 81),
            "xlim": (0.0, 20.0),
            "xticks": [0, 5, 10, 15, 20],
            "phase_split": 8.0,
        },
        5: {
            "grid": np.linspace(0.0, 25000.0, 101),
            "xlim": (0.0, 25.0),
            "xticks": [0, 5, 10, 15, 20, 25],
            "phase_split": 10.0,
        },
        6: {
            "grid": np.linspace(0.0, 30000.0, 121),
            "xlim": (0.0, 30.0),
            "xticks": [0, 6, 12, 18, 24, 30],
            "phase_split": 12.0,
        },
    }
    eval_grids_by_scale = {nq: cfg["grid"] for nq, cfg in scale_cfg.items()}
    trajectories = load_convergence_trajectories(stage7_records, eval_grids_by_scale)

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(FIG_WIDTH_IN, 5.45),
        constrained_layout=True,
    )

    # Row 0: 4q Fidelity (GHZ-4, W-4, Haar-4, Dicke-4-2)
    # Row 1: 5q Fidelity (GHZ-5, W-5, Haar-5) + Col 3: 4q Logical Depth vs Evals
    # Row 2: 6q Fidelity (GHZ-6, W-6, Haar-6) + Col 3: Multi-scale Final Depth Bloat (4q->6q)
    fid_panels: list[tuple[int, int, str, int]] = [
        (0, 0, "GHZ-4", 4),
        (0, 1, "W-4", 4),
        (0, 2, "Haar-4", 4),
        (0, 3, "Dicke-4-2", 4),
        (1, 0, "GHZ-5", 5),
        (1, 1, "W-5", 5),
        (1, 2, "Haar-5", 5),
        (2, 0, "GHZ-6", 6),
        (2, 1, "W-6", 6),
        (2, 2, "Haar-6", 6),
    ]

    for row, col, target, nq in fid_panels:
        ax = axes[row, col]
        cfg = scale_cfg[nq]
        x_k = cfg["grid"] / 1000.0  # in thousands of evaluations
        mark_idx = np.linspace(8, len(x_k) - 1, 5, dtype=int)
        for method in METHODS_ORDER:
            entry = trajectories.get((target, method))
            if entry is None:
                continue
            mat = entry["fidelity"]
            med = np.median(mat, axis=0)
            q25 = np.percentile(mat, 25, axis=0)
            q75 = np.percentile(mat, 75, axis=0)
            st = METHOD_STYLE[method]
            ax.fill_between(
                x_k,
                q25,
                q75,
                color=st["color"],
                alpha=0.14,
                linewidth=0.0,
            )
            ax.plot(
                x_k,
                med,
                color=st["color"],
                linestyle=st["ls"],
                marker=st["marker"],
                markevery=mark_idx,
                markersize=3.0,
                linewidth=1.15,
                label=METHOD_LABELS[method],
            )
        ax.axvline(
            cfg["phase_split"],
            color="#666666",
            linestyle=":",
            linewidth=0.75,
            alpha=0.85,
        )
        if target.startswith("GHZ"):
            ax.axhline(0.5, color="#444444", linestyle="--", linewidth=0.65, alpha=0.7)
        ax.set_title(target, pad=3, fontweight="bold")
        ax.set_xlim(*cfg["xlim"])
        ax.set_ylim(0.0, 1.05)
        ax.set_xticks(cfg["xticks"])
        ax.grid(True)
        if col == 0:
            ax.set_ylabel("Ideal Fidelity")
        else:
            ax.set_yticklabels([])
        if row == 2:
            ax.set_xlabel("Evaluations (×10³)")

    # Panel (1, 3): Logical depth evolution over evaluations (pooled 4q targets)
    ax_dep4 = axes[1, 3]
    x_k4 = scale_cfg[4]["grid"] / 1000.0
    mark_idx4 = np.linspace(8, len(x_k4) - 1, 5, dtype=int)
    targets_4q = ("GHZ-4", "W-4", "Haar-4", "Dicke-4-2")
    for method in METHODS_ORDER:
        mats = [
            trajectories[(t, method)]["depth"]
            for t in targets_4q
            if (t, method) in trajectories
        ]
        if not mats:
            continue
        all_dep = np.vstack(mats)
        med = np.median(all_dep, axis=0)
        q25 = np.percentile(all_dep, 25, axis=0)
        q75 = np.percentile(all_dep, 75, axis=0)
        st = METHOD_STYLE[method]
        ax_dep4.fill_between(
            x_k4, q25, q75, color=st["color"], alpha=0.14, linewidth=0.0
        )
        ax_dep4.plot(
            x_k4,
            med,
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            markevery=mark_idx4,
            markersize=3.0,
            linewidth=1.15,
        )
    ax_dep4.axvline(8.0, color="#666666", linestyle=":", linewidth=0.75, alpha=0.85)
    ax_dep4.axhline(40.0, color="#222222", linestyle="--", linewidth=0.7, alpha=0.7)
    ax_dep4.text(19.5, 41.2, "max_depth=40", ha="right", va="bottom", fontsize=5.8)
    ax_dep4.set_title("Depth Trajectory (4q)", pad=3, fontweight="bold")
    ax_dep4.set_ylabel("Logical Depth")
    ax_dep4.set_xlim(0.0, 20.0)
    ax_dep4.set_ylim(0.0, 46.0)
    ax_dep4.set_xticks([0, 5, 10, 15, 20])
    ax_dep4.set_xlabel("Evaluations (×10³)")
    ax_dep4.grid(True)

    # Panel (2, 3): Multi-scale Final Logical Depth Bloat (4q -> 5q -> 6q)
    ax_bloat = axes[2, 3]
    unique_runs = [r for r in stage7_records if str(r["topology"]).startswith("line_")]
    q_scales = [4, 5, 6]
    max_depths = [40, 50, 60]
    ax_bloat.plot(
        q_scales,
        max_depths,
        color="#222222",
        linestyle="--",
        linewidth=0.85,
        label="max_depth cap",
    )
    offsets = np.linspace(-0.12, 0.12, len(METHODS_ORDER))
    for offset, method in zip(offsets, METHODS_ORDER):
        meds: list[float] = []
        yerr_low: list[float] = []
        yerr_high: list[float] = []
        for nq in q_scales:
            vals = [
                float(r["logical_depth"])
                for r in unique_runs
                if r["num_qubits"] == nq and r["method"] == method
            ]
            med = float(np.median(vals))
            q25 = float(np.percentile(vals, 25))
            q75 = float(np.percentile(vals, 75))
            meds.append(med)
            yerr_low.append(med - q25)
            yerr_high.append(q75 - med)
        st = METHOD_STYLE[method]
        ax_bloat.errorbar(
            np.asarray(q_scales) + offset,
            meds,
            yerr=[yerr_low, yerr_high],
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            markersize=3.4,
            linewidth=1.1,
            capsize=2.0,
            elinewidth=0.7,
        )
    ax_bloat.set_title("Depth Bloat Scaling", pad=3, fontweight="bold")
    ax_bloat.set_ylabel("Final Logical Depth")
    ax_bloat.set_xlabel("Qubits (n)")
    ax_bloat.set_xticks(q_scales)
    ax_bloat.set_xticklabels(["4q", "5q", "6q"])
    ax_bloat.set_ylim(0.0, 66.0)
    ax_bloat.grid(True)

    # Shared top legend
    handles = [
        Line2D(
            [0],
            [0],
            color=METHOD_STYLE[m]["color"],
            linestyle=METHOD_STYLE[m]["ls"],
            marker=METHOD_STYLE[m]["marker"],
            markersize=3.8,
            linewidth=1.25,
            label=METHOD_LABELS[m],
        )
        for m in METHODS_ORDER
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color="#666666",
            linestyle=":",
            linewidth=0.95,
            label="Phase 0->1 (40%: 8k/10k/12k)",
        )
    )
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        handlelength=2.1,
        columnspacing=1.2,
    )

    return _save_pdf(fig, "fig3_convergence_bloat_multiscale.pdf")


# ---------------------------------------------------------------------------
# Figure 4: Noisy TVD Distribution & Topology Scaling (line_n vs ring_n)
# ---------------------------------------------------------------------------
def _qiskit_median(
    recs: list[dict[str, Any]],
    opt_level: int,
    key: str = "tvd",
) -> float | None:
    """Return exact median of Qiskit baseline metric across all seeds for a given optimization level."""
    vals = [
        float(r[key])
        for r in recs
        if int(r["optimization_level"]) == opt_level and key in r and r[key] is not None
    ]
    return float(np.median(vals)) if vals else None


def _wilson_ci95(
    successes: int,
    n: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Return Wilson (1927) 95% confidence interval [low, high] as proportions in [0, 1]."""
    if n <= 0:
        return (0.0, 0.0)
    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n))) / denom
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == n else min(1.0, center + half)
    return (float(low), float(high))


def generate_fig4_topology_tvd(
    stage7_records: list[dict[str, Any]],
    qiskit_records: list[dict[str, Any]],
) -> Path:
    """Fig. 4: Noisy TVD distribution (line_n vs ring_n) + Qiskit O0..O3 refs."""
    fig, axes = plt.subplots(
        3,
        4,
        figsize=(FIG_WIDTH_IN, 4.95),
        constrained_layout=True,
    )

    target_panels: list[tuple[int, int, str]] = [
        (0, 0, "GHZ-4"),
        (0, 1, "W-4"),
        (0, 2, "Haar-4"),
        (0, 3, "Dicke-4-2"),
        (1, 0, "GHZ-5"),
        (1, 1, "W-5"),
        (1, 2, "Haar-5"),
        (2, 0, "GHZ-6"),
        (2, 1, "W-6"),
        (2, 2, "Haar-6"),
    ]

    x_idx = np.arange(len(METHODS_ORDER))
    bar_w = 0.36
    short_m = ["MP-A", "MP-S", "SP-C", "ES", "RS"]

    for row, col, target in target_panels:
        ax = axes[row, col]
        for m_i, method in enumerate(METHODS_ORDER):
            line_vals = [
                float(r["tvd"])
                for r in stage7_records
                if r["target"] == target
                and r["method"] == method
                and str(r["topology"]).startswith("line_")
            ]
            ring_vals = [
                float(r["tvd"])
                for r in stage7_records
                if r["target"] == target
                and r["method"] == method
                and str(r["topology"]).startswith("ring_")
            ]
            st = METHOD_STYLE[method]
            for shift, vals, is_ring in [
                (-bar_w / 2.0, line_vals, False),
                (bar_w / 2.0, ring_vals, True),
            ]:
                if not vals:
                    continue
                med = float(np.median(vals))
                q25 = float(np.percentile(vals, 25))
                q75 = float(np.percentile(vals, 75))
                ax.bar(
                    m_i + shift,
                    med,
                    width=bar_w,
                    color=st["color"] if not is_ring else "#FFFFFF",
                    edgecolor=st["color"] if is_ring else "#111111",
                    linewidth=0.75 if is_ring else 0.6,
                    hatch=st["hatch"] if not is_ring else "///",
                    alpha=0.88 if not is_ring else 1.0,
                    zorder=2,
                )
                ax.errorbar(
                    m_i + shift,
                    med,
                    yerr=[[med - q25], [q75 - med]],
                    fmt="none",
                    ecolor="#111111",
                    elinewidth=0.7,
                    capsize=1.6,
                    zorder=3,
                )

        # Qiskit opt_level=0..3 per-(target, topology, opt_level) seed-median references
        q_line = [
            r
            for r in qiskit_records
            if r["target"] == target and str(r["topology"]).startswith("line_")
        ]
        q_ring = [
            r
            for r in qiskit_records
            if r["target"] == target and str(r["topology"]).startswith("ring_")
        ]
        q_med_span = [
            m
            for m in (
                [_qiskit_median(q_line, o) for o in (0, 1, 2, 3)]
                + [_qiskit_median(q_ring, o) for o in (0, 1, 2, 3)]
            )
            if m is not None
        ]
        if q_med_span:
            ax.axhspan(
                min(q_med_span),
                max(q_med_span),
                color="#888888",
                alpha=0.14,
                zorder=1,
            )
        q_o0_line = _qiskit_median(q_line, 0)
        q_o3_line = _qiskit_median(q_line, 3)
        q_o3_ring = _qiskit_median(q_ring, 3)
        if q_o0_line is not None:
            ax.axhline(
                q_o0_line,
                color="#777777",
                linestyle=":",
                linewidth=0.8,
                zorder=4,
            )
        if q_o3_line is not None:
            ax.axhline(
                q_o3_line,
                color="#111111",
                linestyle="--",
                linewidth=0.95,
                zorder=4,
            )
        if q_o3_ring is not None:
            ax.axhline(
                q_o3_ring,
                color="#444444",
                linestyle="-.",
                linewidth=0.95,
                zorder=4,
            )

        ax.set_title(target, pad=3, fontweight="bold")
        ax.set_ylim(0.0, 0.72)
        ax.set_xticks(x_idx)
        if row == 2 or (row == 0 and col == 3):
            ax.set_xticklabels(short_m, rotation=28, ha="right")
        else:
            ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel("Noisy TVD (↓ better)")
        else:
            ax.set_yticklabels([])
        ax.grid(axis="y")

    # Panel (1, 3): Multi-scale TVD Scaling (4q -> 5q -> 6q) on line_n
    ax_scale = axes[1, 3]
    q_scales = [4, 5, 6]
    for method in METHODS_ORDER:
        meds = []
        for nq in q_scales:
            vals = [
                float(r["tvd"])
                for r in stage7_records
                if r["num_qubits"] == nq
                and r["method"] == method
                and str(r["topology"]).startswith("line_")
            ]
            meds.append(float(np.median(vals)))
        st = METHOD_STYLE[method]
        ax_scale.plot(
            q_scales,
            meds,
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            markersize=3.6,
            linewidth=1.15,
        )
    # Qiskit O3 median scaling across 4, 5, 6q
    q_o3_meds = [
        float(
            np.median(
                [
                    float(r["tvd"])
                    for r in qiskit_records
                    if r["num_qubits"] == nq
                    and r["optimization_level"] == 3
                    and str(r["topology"]).startswith("line_")
                ]
            )
        )
        for nq in q_scales
    ]
    ax_scale.plot(
        q_scales,
        q_o3_meds,
        color="#111111",
        linestyle="--",
        marker="x",
        markersize=4.0,
        linewidth=1.1,
    )
    ax_scale.set_title("TVD Scaling (line_n)", pad=3, fontweight="bold")
    ax_scale.set_ylabel("Median TVD")
    ax_scale.set_xticks(q_scales)
    ax_scale.set_xticklabels(["4q", "5q", "6q"])
    ax_scale.set_ylim(0.0, 0.72)
    ax_scale.grid(True)

    # Panel (2, 3): Disaggregated Paired Topology Gain ΔTVD = TVD(line) - TVD(ring)
    # Separates (1+1)-ES from pooled Population GAs (MP-A, MP-S, SP-C) per qubit scale
    ax_delta = axes[2, 3]
    by_run: dict[tuple[int, str, str, int], dict[str, float]] = defaultdict(dict)
    for r in stage7_records:
        topo_kind = "line" if str(r["topology"]).startswith("line_") else "ring"
        key = (int(r["num_qubits"]), str(r["target"]), str(r["method"]), int(r["seed"]))
        by_run[key][topo_kind] = float(r["tvd"])

    ga_methods = {
        "MultiPhase_AdaptiveGA",
        "MultiPhase_StaticGA",
        "SinglePhase_CoupledGA",
    }
    es_deltas_by_q: list[list[float]] = []
    ga_deltas_by_q: list[list[float]] = []
    for nq in q_scales:
        es_deltas_by_q.append(
            [
                v["line"] - v["ring"]
                for (k_nq, _, m, _), v in by_run.items()
                if k_nq == nq and m == "OnePlusOneES" and "line" in v and "ring" in v
            ]
        )
        ga_deltas_by_q.append(
            [
                v["line"] - v["ring"]
                for (k_nq, _, m, _), v in by_run.items()
                if k_nq == nq and m in ga_methods and "line" in v and "ring" in v
            ]
        )

    es_positions = [nq - 0.18 for nq in q_scales]
    ga_positions = [nq + 0.18 for nq in q_scales]
    bp_es = ax_delta.boxplot(
        es_deltas_by_q,
        positions=es_positions,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.15},
        whiskerprops={"color": "#333333", "linewidth": 0.7},
        capprops={"color": "#333333", "linewidth": 0.7},
    )
    for patch in bp_es["boxes"]:
        patch.set_facecolor(METHOD_STYLE["OnePlusOneES"]["color"])
        patch.set_alpha(0.75)
        patch.set_edgecolor("#111111")
        patch.set_hatch("xx")

    bp_ga = ax_delta.boxplot(
        ga_deltas_by_q,
        positions=ga_positions,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.15},
        whiskerprops={"color": "#333333", "linewidth": 0.7},
        capprops={"color": "#333333", "linewidth": 0.7},
    )
    for patch in bp_ga["boxes"]:
        patch.set_facecolor("#56B4E9")
        patch.set_alpha(0.75)
        patch.set_edgecolor("#111111")
        patch.set_hatch("//")

    ax_delta.axhline(0.0, color="#111111", linestyle="--", linewidth=0.75)
    ax_delta.set_title("ΔTVD (line − ring)", pad=3, fontweight="bold")
    ax_delta.set_ylabel("ΔTVD (+ favors ring)")
    ax_delta.set_xlabel("Qubits (n)")
    ax_delta.set_xticks(q_scales)
    ax_delta.set_xticklabels(["4q", "5q", "6q"])
    ax_delta.set_xlim(3.45, 6.55)
    ax_delta.grid(axis="y")
    ax_delta.legend(
        handles=[
            mpatches.Patch(
                facecolor=METHOD_STYLE["OnePlusOneES"]["color"],
                edgecolor="#111111",
                hatch="xx",
                alpha=0.75,
                label="(1+1)-ES",
            ),
            mpatches.Patch(
                facecolor="#56B4E9",
                edgecolor="#111111",
                hatch="//",
                alpha=0.75,
                label="Pop. GAs",
            ),
        ],
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.88,
        edgecolor="#CCCCCC",
        fontsize=5.6,
        handlelength=1.4,
    )

    # Shared top legend (10 entries -> 2 clean rows x 5 cols)
    handles: list[Any] = [
        mpatches.Patch(
            facecolor=METHOD_STYLE[m]["color"],
            edgecolor="#111111",
            hatch=METHOD_STYLE[m]["hatch"],
            label=METHOD_LABELS[m],
        )
        for m in METHODS_ORDER
    ]
    handles.extend(
        [
            mpatches.Patch(
                facecolor="#FFFFFF",
                edgecolor="#333333",
                hatch="///",
                label="ring_n (right bar)",
            ),
            Line2D(
                [0],
                [0],
                color="#111111",
                linestyle="--",
                linewidth=1.0,
                label="Qiskit O3 (line_n)",
            ),
            Line2D(
                [0],
                [0],
                color="#444444",
                linestyle="-.",
                linewidth=1.0,
                label="Qiskit O3 (ring_n)",
            ),
            Line2D(
                [0],
                [0],
                color="#777777",
                linestyle=":",
                linewidth=0.95,
                label="Qiskit O0 (line_n)",
            ),
            mpatches.Patch(
                facecolor="#888888",
                alpha=0.22,
                edgecolor="none",
                label="Qiskit O0–O3 median span",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=5,
        frameon=False,
        columnspacing=0.85,
        handlelength=1.8,
    )

    return _save_pdf(fig, "fig4_topology_tvd_comparison.pdf")


# ---------------------------------------------------------------------------
# Figure 5: Empirical Multi-Scale Failure Modes Diagnostics (1,320 records)
# ---------------------------------------------------------------------------
def generate_fig5_failure_modes(
    stage7_records: list[dict[str, Any]],
) -> Path:
    """Fig. 5: Parity trapping (GHZ), NISQ compilation paradox, and CX starvation."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(FIG_WIDTH_IN, 3.15),
        constrained_layout=True,
    )

    # -----------------------------------------------------------------------
    # Panel (a): Parity Trapping (|F - 0.5| <= 0.01) vs. Solve Rate (F >= 0.99)
    # -----------------------------------------------------------------------
    unique_runs = [r for r in stage7_records if str(r["topology"]).startswith("line_")]
    q_scales = [4, 5, 6]
    x_q = np.arange(len(q_scales))
    bar_w = 0.155

    for m_i, method in enumerate(METHODS_ORDER):
        trap_rates: list[float] = []
        trap_err_lo: list[float] = []
        trap_err_hi: list[float] = []
        solve_rates: list[float] = []
        solve_err_lo: list[float] = []
        solve_err_hi: list[float] = []
        for nq in q_scales:
            recs = [
                r
                for r in unique_runs
                if r["num_qubits"] == nq
                and str(r["target"]).startswith("GHZ-")
                and r["method"] == method
            ]
            n_recs = len(recs)
            trapped = sum(
                1 for r in recs if abs(float(r["ideal_fidelity"]) - 0.5) <= 0.01
            )
            solved = sum(1 for r in recs if float(r["ideal_fidelity"]) >= 0.99)
            t_rate = 100.0 * trapped / n_recs if n_recs else 0.0
            s_rate = 100.0 * solved / n_recs if n_recs else 0.0
            t_lo, t_hi = _wilson_ci95(trapped, n_recs)
            s_lo, s_hi = _wilson_ci95(solved, n_recs)
            trap_rates.append(t_rate)
            trap_err_lo.append(max(0.0, t_rate - 100.0 * t_lo))
            trap_err_hi.append(max(0.0, 100.0 * t_hi - t_rate))
            solve_rates.append(s_rate)
            solve_err_lo.append(max(0.0, s_rate - 100.0 * s_lo))
            solve_err_hi.append(max(0.0, 100.0 * s_hi - s_rate))

        st = METHOD_STYLE[method]
        offset = (m_i - 2.0) * bar_w
        xs_pos = x_q + offset
        ax1.bar(
            xs_pos,
            trap_rates,
            width=bar_w,
            color=st["color"],
            edgecolor="#111111",
            linewidth=0.55,
            hatch=st["hatch"],
            label=METHOD_LABELS[method],
            zorder=2,
        )
        ax1.errorbar(
            xs_pos,
            trap_rates,
            yerr=[trap_err_lo, trap_err_hi],
            fmt="none",
            ecolor="#111111",
            elinewidth=0.65,
            capsize=1.4,
            zorder=3,
        )
        ax1.errorbar(
            xs_pos,
            solve_rates,
            yerr=[solve_err_lo, solve_err_hi],
            fmt="o",
            markersize=3.6,
            markerfacecolor="#FFFFFF",
            markeredgecolor=st["color"],
            markeredgewidth=1.0,
            ecolor=st["color"],
            elinewidth=0.65,
            capsize=1.2,
            zorder=5,
        )

    ax1.set_title(
        "(a) GHZ Trapping vs. Solve Rate\n(|F−0.5|≤0.01 vs. F≥0.99)",
        pad=4,
        fontsize=7.6,
        fontweight="bold",
    )
    ax1.set_ylabel("Runs (%) [95% Wilson CI]")
    ax1.set_xticks(x_q)
    ax1.set_xticklabels(["GHZ-4\n(n=15)", "GHZ-5\n(n=12)", "GHZ-6\n(n=12)"])
    ax1.set_ylim(-3.0, 118.0)
    ax1.grid(axis="y")
    ax1.legend(
        handles=[
            mpatches.Patch(
                facecolor="#CCCCCC",
                edgecolor="#111111",
                label="Bar: Trapped (|F−0.5|≤0.01)",
            ),
            Line2D(
                [0],
                [0],
                color="#333333",
                linestyle="none",
                marker="o",
                markersize=3.8,
                markerfacecolor="#FFFFFF",
                markeredgecolor="#111111",
                markeredgewidth=0.95,
                label="○: Solved (F≥0.99)",
            ),
        ],
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.88,
        edgecolor="#CCCCCC",
        fontsize=5.4,
        handlelength=1.4,
    )

    # -----------------------------------------------------------------------
    # Panel (b): NISQ Compilation Paradox (routed_cx_count vs. Noisy TVD)
    # -----------------------------------------------------------------------
    # Plot all 1,320 records grouped by qubit scale with distinct markers & colors
    q_style = {
        4: {"color": "#0072B2", "marker": "o", "label": "4q (n=600)"},
        5: {"color": "#E69F00", "marker": "s", "label": "5q (n=360)"},
        6: {"color": "#D55E00", "marker": "^", "label": "6q (n=360)"},
    }
    for nq in q_scales:
        recs_q = [r for r in stage7_records if r["num_qubits"] == nq]
        xs = np.asarray([float(r["routed_cx_count"]) for r in recs_q])
        ys = np.asarray([float(r["tvd"]) for r in recs_q])
        qs = q_style[nq]
        ax2.scatter(
            xs,
            ys,
            s=8.0,
            color=qs["color"],
            marker=qs["marker"],
            alpha=0.35,
            edgecolors="none",
            label=qs["label"],
            zorder=2,
        )
        # Overlay (1+1)-ES median trajectory marker to show compilation paradox
        es_recs = [r for r in recs_q if r["method"] == "OnePlusOneES"]
        es_cx = float(np.median([float(r["routed_cx_count"]) for r in es_recs]))
        es_tvd = float(np.median([float(r["tvd"]) for r in es_recs]))
        ax2.scatter(
            [es_cx],
            [es_tvd],
            s=42.0,
            color=qs["color"],
            marker=qs["marker"],
            edgecolors="#111111",
            linewidths=0.9,
            zorder=5,
        )

    # Connect (1+1)-ES 4q -> 5q -> 6q medians to highlight NISQ compilation paradox
    es_pts = []
    for nq in q_scales:
        es_recs = [
            r
            for r in stage7_records
            if r["num_qubits"] == nq and r["method"] == "OnePlusOneES"
        ]
        es_pts.append(
            (
                float(np.median([float(r["routed_cx_count"]) for r in es_recs])),
                float(np.median([float(r["tvd"]) for r in es_recs])),
            )
        )
    ax2.plot(
        [p[0] for p in es_pts],
        [p[1] for p in es_pts],
        color="#111111",
        linestyle="-",
        linewidth=1.1,
        zorder=4,
    )
    ax2.annotate(
        "(1+1)-ES\n4q→6q",
        xy=es_pts[-1],
        xytext=(es_pts[-1][0] + 24.0, es_pts[-1][1] - 0.15),
        fontsize=6.2,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 0.75},
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "#FFFFFF",
            "edgecolor": "#555555",
            "lw": 0.5,
        },
        zorder=6,
    )
    ax2.axhline(0.5, color="#555555", linestyle="--", linewidth=0.65, alpha=0.7)
    ax2.set_title(
        "(b) NISQ Compilation Paradox\n(Routed CX vs. TVD)",
        pad=4,
        fontsize=7.6,
        fontweight="bold",
    )
    ax2.set_xlabel("Routed Physical CX Count")
    ax2.set_ylabel("Noisy TVD")

    all_routed_cx = [float(r["routed_cx_count"]) for r in stage7_records]
    all_tvd = [float(r["tvd"]) for r in stage7_records]
    x_lower = -4.0
    x_upper = max(215.0, float(math.ceil(max(all_routed_cx) * 1.05))) if all_routed_cx else 215.0
    y_lower = 0.0
    y_upper = (
        max(0.78, float(math.ceil(max(all_tvd) * 100.0 + 4.0) / 100.0))
        if all_tvd
        else 0.78
    )
    ax2.set_xlim(x_lower, x_upper)
    ax2.set_ylim(y_lower, y_upper)
    visible = sum(
        1
        for cx, tvd in zip(all_routed_cx, all_tvd)
        if x_lower <= cx <= x_upper and y_lower <= tvd <= y_upper
    )
    if visible != len(stage7_records):
        raise AssertionError(
            f"Fig. 5(b) clipped points: {visible}/{len(stage7_records)} visible "
            f"(xlim=({x_lower}, {x_upper}), ylim=({y_lower}, {y_upper}))"
        )
    ax2.grid(True)
    ax2.legend(
        loc="lower right",
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.88,
        edgecolor="#CCCCCC",
        fontsize=6.2,
        markerscale=1.3,
    )

    # -----------------------------------------------------------------------
    # Panel (c): Parametric Starvation / CNOT Over-Compaction (W & Haar)
    # -----------------------------------------------------------------------
    x_q3 = np.arange(len(q_scales))
    for m_i, method in enumerate(METHODS_ORDER):
        meds: list[float] = []
        yerr_lo: list[float] = []
        yerr_hi: list[float] = []
        for nq in q_scales:
            vals = [
                float(r["cx_count"])
                for r in unique_runs
                if r["num_qubits"] == nq
                and (
                    str(r["target"]).startswith("W-")
                    or str(r["target"]).startswith("Haar-")
                )
                and r["method"] == method
            ]
            med = float(np.median(vals))
            q25 = float(np.percentile(vals, 25))
            q75 = float(np.percentile(vals, 75))
            meds.append(med)
            yerr_lo.append(med - q25)
            yerr_hi.append(q75 - med)
        st = METHOD_STYLE[method]
        offset = (m_i - 2.0) * bar_w
        ax3.bar(
            x_q3 + offset,
            meds,
            width=bar_w,
            color=st["color"],
            edgecolor="#111111",
            linewidth=0.55,
            hatch=st["hatch"],
            zorder=2,
        )
        ax3.errorbar(
            x_q3 + offset,
            meds,
            yerr=[yerr_lo, yerr_hi],
            fmt="none",
            ecolor="#111111",
            elinewidth=0.65,
            capsize=1.3,
            zorder=3,
        )

    ax3.set_title(
        "(c) CNOT Starvation\n(W & Haar Targets)",
        pad=4,
        fontsize=7.6,
        fontweight="bold",
    )
    ax3.set_ylabel("Logical CX Count (Median [Q25, Q75])")
    ax3.set_xlabel("Qubits (n)")
    ax3.set_xticks(x_q3)
    ax3.set_xticklabels(["4q", "5q", "6q"])
    ax3.set_ylim(0.0, 34.0)
    ax3.grid(axis="y")

    # Shared top legend for methods (Panels a & c)
    handles = [
        mpatches.Patch(
            facecolor=METHOD_STYLE[m]["color"],
            edgecolor="#111111",
            hatch=METHOD_STYLE[m]["hatch"],
            label=METHOD_LABELS[m],
        )
        for m in METHODS_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=5,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.8,
    )

    return _save_pdf(fig, "fig5_failure_modes_diagnostics.pdf")


def generate_all_figures() -> list[Path]:
    """Generate all 5 Springer Nature vector PDFs from real empirical data."""
    configure_matplotlib()
    stage7_records = load_stage7_records()
    qiskit_records = load_qiskit_baselines()

    outputs = [
        generate_fig1_architecture(),
        generate_fig2_ablation_stages1to6(),
        generate_fig3_convergence_bloat(stage7_records),
        generate_fig4_topology_tvd(stage7_records, qiskit_records),
        generate_fig5_failure_modes(stage7_records),
    ]
    return outputs


def main() -> None:
    outputs = generate_all_figures()
    for path in outputs:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
