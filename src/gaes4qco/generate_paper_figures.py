from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
RESULTS_DIR: Path = REPO_ROOT / "results" / "paper_natcomp"
PAPER_OUT_DIR: Path = Path("/home/LuizMFL/Projects/sci-studio/papers/gaes4qco-natcomp")

# ---------------------------------------------------------------------------
# Springer Nature (Natural Computing, sn-jnl.cls) native 1.000x width spec
# ---------------------------------------------------------------------------
SN_TEXTWIDTH_PT: float = 372.0  # Exact \textwidth of sn-jnl.cls on A4 (build/sn-article.log)
FIG_WIDTH_IN: float = SN_TEXTWIDTH_PT / 72.0  # 5.1666667 inches (131.23 mm) -> 1.000x scale

METHODS_ORDER: tuple[str, ...] = (
    "MultiPhase_AdaptiveGA",
    "MultiPhase_StaticGA",
    "SinglePhase_CoupledGA",
    "OnePlusOneES",
    "RandomSearch",
)

METHOD_LABELS: dict[str, str] = {
    "MultiPhase_AdaptiveGA": "Adapt-GA",
    "MultiPhase_StaticGA": "Static-GA",
    "SinglePhase_CoupledGA": "Coupl-GA",
    "OnePlusOneES": "(1+1)-ES",
    "RandomSearch": "Rand-Search",
}

SHORT_METHOD_TICKS: tuple[str, ...] = (
    "Adapt",
    "Static",
    "Coupl",
    "1+1-ES",
    "Rand",
)


LineStyleSpec = (
    Literal["-", "solid", "--", "dashed", "-.", "dashdot", ":", "dotted"]
    | tuple[float, Sequence[float]]
)


@dataclass(frozen=True)
class MethodVisualStyle:
    color: str
    ls: LineStyleSpec
    marker: str
    hatch: str


# Okabe-Ito colorblind-safe palette + B&W print discriminators
METHOD_STYLE: dict[str, MethodVisualStyle] = {
    "MultiPhase_AdaptiveGA": MethodVisualStyle(
        color="#0072B2",
        ls="-",
        marker="o",
        hatch="",
    ),
    "MultiPhase_StaticGA": MethodVisualStyle(
        color="#009E73",
        ls="--",
        marker="s",
        hatch="//",
    ),
    "SinglePhase_CoupledGA": MethodVisualStyle(
        color="#E69F00",
        ls="-.",
        marker="^",
        hatch="\\\\",
    ),
    "OnePlusOneES": MethodVisualStyle(
        color="#D55E00",
        ls=":",
        marker="D",
        hatch="xx",
    ),
    "RandomSearch": MethodVisualStyle(
        color="#CC79A7",
        ls=(0, (3, 1, 1, 1)),
        marker="v",
        hatch="..",
    ),
}


@dataclass(frozen=True)
class ScaleGridSpec:
    grid: npt.NDArray[np.float64]
    xlim: tuple[float, float]
    xticks: tuple[int, ...]
    phase_split: float


def _as_float(val: object) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        return float(val)
    raise TypeError(f"Expected numeric value, received {type(val).__name__}")


def _as_int(val: object) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    if isinstance(val, str):
        return int(val)
    raise TypeError(f"Expected integer value, received {type(val).__name__}")


def _as_mapping_list(val: object) -> list[dict[str, object]]:
    if not isinstance(val, list):
        raise TypeError(f"Expected list of records, received {type(val).__name__}")
    out: list[dict[str, object]] = []
    for item in val:
        if isinstance(item, dict):
            out.append({str(k): v for k, v in item.items()})
    return out


def configure_matplotlib() -> None:
    """Apply Springer Nature Natural Computing native 372.0 pt rcParams (>= 8 pt lettering)."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 8.0,
            "legend.title_fontsize": 8.2,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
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
    """Save figure at exact 372.0 pt (5.1667 in) width without tight-bbox width distortion."""
    PAPER_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PAPER_OUT_DIR / filename
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Data loaders (100% real empirical JSONs)
# ---------------------------------------------------------------------------
def load_json(path: Path) -> dict[str, object]:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Expected JSON object in {path}, got {type(raw).__name__}")
    return {str(k): v for k, v in raw.items()}


def load_stage7_records() -> list[dict[str, object]]:
    data = load_json(RESULTS_DIR / "stage7_noisy_evaluation.json")
    return _as_mapping_list(data["records"])


def load_qiskit_baselines() -> list[dict[str, object]]:
    data = load_json(RESULTS_DIR / "qiskit_deterministic_baselines.json")
    return _as_mapping_list(data["records"])


def load_stages_1_to_6() -> dict[str, object]:
    return load_json(RESULTS_DIR / "stages_1_to_6_audit.json")


def _build_phase0_index(p0_dir: Path) -> dict[tuple[int, int, str], Path]:
    """Index Phase 0 *_results.json files by (seed, num_qubits, target_name)."""
    index: dict[tuple[int, int, str], Path] = {}
    for cfg_path in p0_dir.glob("*_config.json"):
        cfg = load_json(cfg_path)
        key = (
            _as_int(cfg["seed"]),
            _as_int(cfg["num_qubits"]),
            Path(str(cfg["filename_target_circuit"])).name,
        )
        run_id = cfg_path.name.replace("_config.json", "")
        res_path = p0_dir / f"{run_id}_results.json"
        if res_path.exists():
            index[key] = res_path
    return index


def load_convergence_trajectories(
    stage7_records: Sequence[Mapping[str, object]],
    eval_grids_by_scale: Mapping[int, npt.NDArray[np.float64]],
) -> dict[tuple[str, str], dict[str, npt.NDArray[np.float64]]]:
    """Load real per-evaluation fidelity and depth trajectories from runs/.

    For MultiPhase methods, Phase 0 (40% of B(n): 8k/10k/12k evals) and Phase 1
    (60% of B(n): 12k/15k/18k evals) are concatenated cleanly using matched
    (seed, num_qubits, target) keys onto the scale-specific evaluation grid.
    """
    unique_runs = [r for r in stage7_records if str(r["topology"]).startswith("line_")]
    p0_cache: dict[Path, dict[tuple[int, int, str], Path]] = {}
    grouped_fid: dict[tuple[str, str], list[npt.NDArray[np.float64]]] = defaultdict(list)
    grouped_dep: dict[tuple[str, str], list[npt.NDArray[np.float64]]] = defaultdict(list)

    for rec in unique_runs:
        nq = _as_int(rec["num_qubits"])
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

        offset = 0.0
        if "pha=1" in run_dir.name:
            p0_dir = run_dir.parent
            if p0_dir not in p0_cache:
                p0_cache[p0_dir] = _build_phase0_index(p0_dir)
            cfg1_path = run_dir / f"{run_id}_config.json"
            if cfg1_path.exists():
                cfg1 = load_json(cfg1_path)
                key0 = (
                    _as_int(cfg1["seed"]),
                    _as_int(cfg1["num_qubits"]),
                    Path(str(cfg1["filename_target_circuit"])).name,
                )
                p0_res_path = p0_cache[p0_dir].get(key0)
                if p0_res_path is not None and p0_res_path.exists():
                    p0_res = load_json(p0_res_path)
                    for g in _as_mapping_list(p0_res.get("generations", [])):
                        evals_list.append(_as_float(g["total_evaluations"]))
                        fids_list.append(_as_float(g["best_fidelity"]))
                        deps_list.append(_as_float(g["best_depth"]))
                    if evals_list:
                        offset = evals_list[-1]

        res = load_json(res_path)
        for g in _as_mapping_list(res.get("generations", [])):
            evals_list.append(offset + _as_float(g["total_evaluations"]))
            fids_list.append(_as_float(g["best_fidelity"]))
            deps_list.append(_as_float(g["best_depth"]))

        if not evals_list:
            continue

        x = np.asarray(evals_list, dtype=np.float64)
        y_fid = np.asarray(fids_list, dtype=np.float64)
        y_dep = np.asarray(deps_list, dtype=np.float64)

        order = np.argsort(x, kind="mergesort")
        x = x[order]
        y_fid = y_fid[order]
        y_dep = y_dep[order]

        fid_interp = np.asarray(
            np.interp(eval_grid, x, y_fid, left=float(y_fid[0]), right=float(y_fid[-1])),
            dtype=np.float64,
        )
        dep_interp = np.asarray(
            np.interp(eval_grid, x, y_dep, left=float(y_dep[0]), right=float(y_dep[-1])),
            dtype=np.float64,
        )

        key = (str(rec["target"]), str(rec["method"]))
        grouped_fid[key].append(fid_interp)
        grouped_dep[key].append(dep_interp)

    out: dict[tuple[str, str], dict[str, npt.NDArray[np.float64]]] = {}
    for key, fid_arrays in grouped_fid.items():
        out[key] = {
            "fidelity": np.vstack(fid_arrays),
            "depth": np.vstack(grouped_dep[key]),
        }
    return out


# ---------------------------------------------------------------------------
# Figure 1: Modular Architecture Pipeline (Native 372.0 pt Vector Diagram)
# ---------------------------------------------------------------------------
def generate_fig1_architecture() -> Path:
    """Fig. 1: Modular 5-layer DI architecture and experimental audit pipeline (372.0 pt)."""
    fig_height_in = 4.60
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, fig_height_in))
    fig.subplots_adjust(left=0.008, right=0.992, top=0.992, bottom=0.008)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 89.0)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: Sequence[str],
        facecolor: str,
        edgecolor: str,
        title_bg: str,
        linestyle: str = "-",
    ) -> None:
        header_h = 5.6
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.1,
            linestyle=linestyle,
            zorder=2,
        )
        ax.add_patch(box)

        header = FancyBboxPatch(
            (x, y + h - header_h),
            w,
            header_h,
            boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor=title_bg,
            edgecolor=edgecolor,
            linewidth=0.95,
            zorder=3,
        )
        ax.add_patch(header)

        ax.text(
            x + w / 2.0,
            y + h - header_h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color="#FFFFFF",
            zorder=4,
        )
        body_text = "\n".join(lines)
        ax.text(
            x + w / 2.0,
            y + (h - header_h - 0.3) / 2.0,
            body_text,
            ha="center",
            va="center",
            fontsize=8.0,
            color="#151515",
            linespacing=1.32,
            zorder=4,
        )

    def draw_arrow(
        p1: tuple[float, float],
        p2: tuple[float, float],
        label: str = "",
        style: str = "-|>,head_length=4.2,head_width=2.5",
        rad: float = 0.0,
        ls: str = "-",
        color: str = "#222222",
        label_pos: tuple[float, float] | None = None,
    ) -> None:
        arr = FancyArrowPatch(
            p1,
            p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle=style,
            linewidth=1.05,
            linestyle=ls,
            color=color,
            zorder=5,
        )
        ax.add_patch(arr)
        if label:
            lx, ly = (
                label_pos
                if label_pos is not None
                else ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
            )
            ax.text(
                lx,
                ly,
                label,
                ha="center",
                va="center",
                fontsize=8.0,
                color=color,
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "#FFFFFF",
                    "edgecolor": "#CCCCCC",
                    "linewidth": 0.5,
                    "alpha": 0.95,
                },
                zorder=6,
            )

    # -----------------------------------------------------------------------
    # Row 1 (Top): Layers 1-3 (Declarative Config -> DI Container -> Optimizers)
    # -----------------------------------------------------------------------
    y_r1 = 63.2
    h_r1 = 24.6
    w_3col = 30.8

    draw_box(
        0.8,
        y_r1,
        w_3col,
        h_r1,
        "1. ExperimentConfig",
        [
            "Immutable schema & SHA",
            "Seeds; n ∈ {4, 5, 6}",
            "B(n) ∈ {20k, 25k, 30k}",
            "max_allowed_cx(n) cap",
        ],
        facecolor="#F2F7FB",
        edgecolor="#0072B2",
        title_bg="#0072B2",
        linestyle="-",
    )

    draw_box(
        34.6,
        y_r1,
        w_3col,
        h_r1,
        "2. AppContainer (DI)",
        [
            "Strict constructor DI",
            "Zero global state",
            "Phase-boundary wiring",
            "Elite & pop. handoff",
        ],
        facecolor="#F1FAF6",
        edgecolor="#009E73",
        title_bg="#00825E",
        linestyle="--",
    )

    draw_box(
        68.4,
        y_r1,
        w_3col,
        h_r1,
        "3. IOptimizer Engines",
        [
            "Adapt-GA, Static-GA",
            "Coupl-GA, (1+1)-ES",
            "ES+COBYLA, HEA+COBYLA",
            "Rand-Search baseline",
        ],
        facecolor="#FFF9EE",
        edgecolor="#C88A00",
        title_bg="#A67000",
        linestyle="-.",
    )

    y_r1_mid = y_r1 + (h_r1 - 5.6) / 2.0
    draw_arrow((32.1, y_r1_mid), (34.1, y_r1_mid))
    draw_arrow((65.9, y_r1_mid), (67.9, y_r1_mid))

    # -----------------------------------------------------------------------
    # Row 2 (Middle): Layers 4-5 (CountingFitnessEvaluator <-> CircuitAdapter)
    # -----------------------------------------------------------------------
    y_r2 = 31.2
    h_r2 = 24.4
    w_2col = 46.8

    draw_box(
        0.8,
        y_r2,
        w_2col,
        h_r2,
        "4. CountingFitnessEvaluator",
        [
            "Exact simulation budget counter",
            "Gate-coupled σ step-size genome",
            "monotone objective f_mono (F, r_cx)",
            "Phase 0 (40%) → Phase 1 (60%) loop",
        ],
        facecolor="#FDF3EE",
        edgecolor="#D55E00",
        title_bg="#C45200",
        linestyle="-",
    )

    draw_box(
        52.4,
        y_r2,
        w_2col,
        h_r2,
        "5. IQuantumCircuitAdapter",
        [
            "Search: exact Statevector simulator",
            "Post-hoc NISQ audit (line_n, ring_n)",
            "Layout-aligned final_index_layout",
            "F_noisy, TVD & SABRE SWAP counts",
        ],
        facecolor="#FAF2F7",
        edgecolor="#9E4B7A",
        title_bg="#8F3F6D",
        linestyle="-",
    )

    # Inter-tier wiring: DI container -> Layer 4; Optimizers <-> Evaluator; Evaluator <-> Adapter
    draw_arrow(
        (38.5, y_r1 - 0.7),
        (38.5, y_r2 + h_r2 + 0.7),
        label="DI wire",
        ls="--",
        color="#00825E",
        label_pos=(30.6, 59.4),
    )
    draw_arrow(
        (75.5, y_r1 - 0.7),
        (44.5, y_r2 + h_r2 + 0.7),
        label="candidates ↔ f_mono",
        style="<|-|>,head_length=3.8,head_width=2.3",
        color="#222222",
        label_pos=(63.0, 59.4),
    )
    y_r2_mid = y_r2 + (h_r2 - 5.6) / 2.0
    draw_arrow(
        (48.1, y_r2_mid),
        (51.9, y_r2_mid),
        style="<|-|>,head_length=3.6,head_width=2.2",
    )

    # -----------------------------------------------------------------------
    # Row 3 (Bottom): Connected 3-Stage Experimental & Statistical Pipeline
    # -----------------------------------------------------------------------
    y_r3 = 1.2
    h_r3 = 23.6

    draw_box(
        0.8,
        y_r3,
        w_3col,
        h_r3,
        "(a) Search & 2×2 RQ2",
        [
            "Matched-budget B(n) runs",
            "2×2 factorial (P × Xover)",
            "Small-P & 250k horizon",
            "Operator diagnostics",
        ],
        facecolor="#F8FAFC",
        edgecolor="#334155",
        title_bg="#334155",
        linestyle="-",
    )

    draw_box(
        34.6,
        y_r3,
        w_3col,
        h_r3,
        "(b) Compiler & QSP",
        [
            "Qiskit L0–L3 baselines",
            "Sparse & Approx QSP",
            "Analytic-Canon circuits",
            "Haar-15 generalization",
        ],
        facecolor="#F8FAFC",
        edgecolor="#475569",
        title_bg="#475569",
        linestyle="--",
    )

    draw_box(
        68.4,
        y_r3,
        w_3col,
        h_r3,
        "(c) Statistical Audit",
        [
            "Stratified permutation",
            "Paired Wilcoxon & Holm",
            "TOST equivalence (±0.02)",
            "Wilson CIs & Cliff's δ",
        ],
        facecolor="#F8FAFC",
        edgecolor="#1E293B",
        title_bg="#1E293B",
        linestyle="-",
    )

    # Vertical feeds from Layers 4 & 5 into Bottom Pipeline + horizontal (a)->(b)->(c) flow
    draw_arrow((16.2, y_r2 - 0.7), (16.2, y_r3 + h_r3 + 0.7))
    draw_arrow(
        (58.5, y_r2 - 0.7),
        (50.0, y_r3 + h_r3 + 0.7),
        ls="--",
        color="#475569",
    )
    draw_arrow(
        (83.8, y_r2 - 0.7),
        (83.8, y_r3 + h_r3 + 0.7),
        label="2,640 sims",
        label_pos=(91.2, 28.0),
    )

    y_r3_mid = y_r3 + (h_r3 - 5.6) / 2.0
    draw_arrow((32.1, y_r3_mid), (34.1, y_r3_mid))
    draw_arrow((65.9, y_r3_mid), (67.9, y_r3_mid))

    return _save_pdf(fig, "fig1_architecture_pipeline.pdf")


# ---------------------------------------------------------------------------
# Figure 2: Stages 1-6 Ablation Evolution (4q, Native 372.0 pt)
# ---------------------------------------------------------------------------
def generate_fig2_ablation_stages1to6() -> Path:
    """Fig. 2: Stages 1-6 screening distributions with regime divider at x=3.5."""
    audit = load_stages_1_to_6()
    stages_raw = audit["stages"]
    if not isinstance(stages_raw, dict):
        raise TypeError("Expected 'stages' mapping in stages_1_to_6_audit.json")

    stage_keys = [str(k) for k in stages_raw]
    stage_colors = (
        "#56B4E9",
        "#009E73",
        "#E69F00",
        "#0072B2",
        "#CC79A7",
        "#D55E00",
    )
    stage_hatches = ("", "//", "\\\\", "xx", "..", "--")

    fids_per_stage: list[list[float]] = []
    deps_per_stage: list[list[float]] = []
    xlabels: list[str] = []

    for idx, key in enumerate(stage_keys):
        stage_obj = stages_raw[key]
        if not isinstance(stage_obj, dict):
            continue
        runs = _as_mapping_list(stage_obj["runs"])
        fids = [_as_float(r["final_best_fidelity"]) for r in runs]
        deps = [_as_float(r["final_best_depth"]) for r in runs]
        fids_per_stage.append(fids)
        deps_per_stage.append(deps)
        xlabels.append(f"S{idx + 1}\n({len(runs)})")

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(FIG_WIDTH_IN, 2.85),
        constrained_layout=True,
    )

    rng = np.random.default_rng(42)
    positions = np.arange(1, len(stage_keys) + 1, dtype=np.float64)

    panel_specs: tuple[tuple[Axes, list[list[float]], str, str, tuple[float, float], bool], ...] = (
        (
            ax1,
            fids_per_stage,
            "Final Best Ideal Fidelity",
            "(a) Ideal Fidelity (4q)",
            (0.45, 1.11),
            True,
        ),
        (
            ax2,
            deps_per_stage,
            "Final Logical Depth (cols)",
            "(b) Logical Depth (4q)",
            (0.0, 52.0),
            False,
        ),
    )

    for ax, data_list, ylabel, title, ylim, is_fid in panel_specs:
        bp = ax.boxplot(
            data_list,
            positions=positions,
            widths=0.48,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.4},
            whiskerprops={"color": "#333333", "linewidth": 0.8},
            capprops={"color": "#333333", "linewidth": 0.8},
        )
        for patch, color, hatch in zip(bp["boxes"], stage_colors, stage_hatches):
            patch.set_facecolor(color)
            patch.set_alpha(0.68)
            patch.set_edgecolor("#111111")
            patch.set_linewidth(0.8)
            patch.set_hatch(hatch)

        medians = [float(np.median(vals)) for vals in data_list]
        for pos, vals in zip(positions, data_list):
            jitter = rng.uniform(-0.13, 0.13, size=len(vals))
            ax.scatter(
                pos + jitter,
                vals,
                s=8.0,
                color="#222222",
                alpha=0.42,
                edgecolors="none",
                zorder=3,
            )

        # Regime divider at x = 3.5; connect medians ONLY within homogeneous target regimes
        ax.axvline(3.5, color="#444444", linestyle="--", linewidth=0.95, zorder=2)
        ax.plot(
            positions[:3],
            medians[:3],
            color="#111111",
            linestyle="--",
            marker="o",
            markersize=3.6,
            linewidth=0.95,
            zorder=4,
        )
        ax.plot(
            positions[3:],
            medians[3:],
            color="#111111",
            linestyle="--",
            marker="o",
            markersize=3.6,
            linewidth=0.95,
            zorder=4,
        )

        # Place median numeric pills cleanly above upper caps without colliding with whiskers
        for idx, (pos, med) in enumerate(zip(positions, medians)):
            upper_cap_y = float(bp["caps"][2 * idx + 1].get_ydata()[0])
            if is_fid:
                stagger = 0.014 if idx % 2 == 0 else 0.052
                y_pill = max(upper_cap_y, med) + stagger
                fmt = f"{med:.3f}"
            else:
                y_pill = upper_cap_y + 1.1
                fmt = f"{med:.1f}"
            ax.text(
                float(pos),
                y_pill,
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#111111",
                bbox={
                    "boxstyle": "round,pad=0.08",
                    "facecolor": "#FFFFFF",
                    "edgecolor": "none",
                    "alpha": 0.92,
                },
                zorder=5,
            )

        ax.set_title(title, pad=4, fontweight="bold", fontsize=8.8)
        ax.set_ylabel(ylabel, fontsize=8.4)
        ax.set_xticks(positions)
        ax.set_xticklabels(xlabels, fontsize=7.8)
        ax.set_xlim(0.42, 6.58)
        ax.set_ylim(*ylim)
        ax.grid(axis="y")

    # Regime transition label in Panel (a)'s open bottom band (all data >= 0.543)
    ax1.text(
        3.5,
        0.468,
        "2 targets → 3 targets",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="#222222",
        bbox={
            "boxstyle": "round,pad=0.16",
            "facecolor": "#FFF8E7",
            "edgecolor": "#666666",
            "linewidth": 0.55,
        },
        zorder=6,
    )

    # Upper-right depth compaction callout in Panel (b) cleanly above S4-S6 median pills
    ax2.annotate(
        "47% depth drop\n(S1 → S6)",
        xy=(6.0, 33.8),
        xytext=(3.66, 42.2),
        fontsize=8.0,
        fontweight="bold",
        color="#111111",
        arrowprops={
            "arrowstyle": "->",
            "color": "#111111",
            "lw": 0.9,
            "connectionstyle": "arc3,rad=-0.16",
        },
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#FFF8E7",
            "edgecolor": "#555555",
            "lw": 0.6,
        },
        zorder=6,
    )

    return _save_pdf(fig, "fig2_ablation_stages1to6.pdf")


# ---------------------------------------------------------------------------
# Figure 3: Multi-Scale Convergence & Logical Depth Bloat (4 x 3 Grid, 372.0 pt)
# ---------------------------------------------------------------------------
def generate_fig3_convergence_bloat(
    stage7_records: Sequence[Mapping[str, object]],
) -> Path:
    """Fig. 3: 4x3 scale-aligned convergence curves (a)-(j) and depth bloat (k)-(l)."""
    scale_cfg: dict[int, ScaleGridSpec] = {
        4: ScaleGridSpec(
            grid=np.linspace(0.0, 20000.0, 81, dtype=np.float64),
            xlim=(0.0, 20.0),
            xticks=(0, 5, 10, 15, 20),
            phase_split=8.0,
        ),
        5: ScaleGridSpec(
            grid=np.linspace(0.0, 25000.0, 101, dtype=np.float64),
            xlim=(0.0, 25.0),
            xticks=(0, 5, 10, 15, 20, 25),
            phase_split=10.0,
        ),
        6: ScaleGridSpec(
            grid=np.linspace(0.0, 30000.0, 121, dtype=np.float64),
            xlim=(0.0, 30.0),
            xticks=(0, 10, 20, 30),
            phase_split=12.0,
        ),
    }
    eval_grids_by_scale = {nq: cfg.grid for nq, cfg in scale_cfg.items()}
    trajectories = load_convergence_trajectories(stage7_records, eval_grids_by_scale)

    fig, axes = plt.subplots(
        4,
        3,
        figsize=(FIG_WIDTH_IN, 5.92),
        constrained_layout=True,
    )

    fid_panels: tuple[tuple[int, int, str, str, int], ...] = (
        (0, 0, "(a)", "GHZ-4", 4),
        (0, 1, "(b)", "W-4", 4),
        (0, 2, "(c)", "Haar-4", 4),
        (1, 0, "(d)", "GHZ-5", 5),
        (1, 1, "(e)", "W-5", 5),
        (1, 2, "(f)", "Haar-5", 5),
        (2, 0, "(g)", "GHZ-6", 6),
        (2, 1, "(h)", "W-6", 6),
        (2, 2, "(i)", "Haar-6", 6),
        (3, 0, "(j)", "Dicke-4-2", 4),
    )

    for row, col, panel_tag, target, nq in fid_panels:
        ax = axes[row, col]
        cfg = scale_cfg[nq]
        x_k = cfg.grid / 1000.0
        mark_idx = [int(i) for i in np.linspace(8, len(x_k) - 1, 5, dtype=int)]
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
                color=st.color,
                alpha=0.14,
                linewidth=0.0,
            )
            ax.plot(
                x_k,
                med,
                color=st.color,
                linestyle=st.ls,
                marker=st.marker,
                markevery=mark_idx,
                markersize=3.0,
                linewidth=1.1,
                label=METHOD_LABELS[method],
            )
        ax.axvline(
            cfg.phase_split,
            color="#666666",
            linestyle=":",
            linewidth=0.85,
            alpha=0.9,
        )
        if target.startswith("GHZ"):
            ax.axhline(
                0.50,
                color="#444444",
                linestyle="--",
                linewidth=0.75,
                alpha=0.8,
            )
        ax.set_title(f"{panel_tag} {target}", pad=2.5, fontweight="bold", fontsize=8.6)
        ax.set_xlim(*cfg.xlim)
        ax.set_ylim(0.0, 1.06)
        ax.set_xticks(list(cfg.xticks))
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.grid(True)
        if col == 0:
            ax.set_ylabel("Ideal Fidelity", fontsize=8.3)
        else:
            ax.set_yticklabels([])
        if row in (2, 3):
            ax.set_xlabel("Evals (×10³)", fontsize=8.2)

    # Panel (k): Logical depth trajectory across 4q targets
    ax_dep4 = axes[3, 1]
    x_k4 = scale_cfg[4].grid / 1000.0
    mark_idx4 = [int(i) for i in np.linspace(8, len(x_k4) - 1, 5, dtype=int)]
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
            x_k4, q25, q75, color=st.color, alpha=0.14, linewidth=0.0
        )
        ax_dep4.plot(
            x_k4,
            med,
            color=st.color,
            linestyle=st.ls,
            marker=st.marker,
            markevery=mark_idx4,
            markersize=3.0,
            linewidth=1.1,
        )
    ax_dep4.axvline(8.0, color="#666666", linestyle=":", linewidth=0.85, alpha=0.9)
    ax_dep4.axhline(40.0, color="#111111", linestyle=(0, (5, 2)), linewidth=0.9)
    ax_dep4.set_title("(k) Depth Traj. (4q)", pad=2.5, fontweight="bold", fontsize=8.6)
    ax_dep4.set_ylabel("Logical Depth", fontsize=8.3)
    ax_dep4.set_xlim(0.0, 20.0)
    ax_dep4.set_ylim(0.0, 46.5)
    ax_dep4.set_xticks([0, 5, 10, 15, 20])
    ax_dep4.set_yticks([0, 20, 40])
    ax_dep4.set_xlabel("Evals (×10³)", fontsize=8.2)
    ax_dep4.grid(True)

    # Panel (l): Multi-scale Final Logical Depth Bloat (4q -> 5q -> 6q) with d_max = 10n
    ax_bloat = axes[3, 2]
    unique_runs = [r for r in stage7_records if str(r["topology"]).startswith("line_")]
    q_scales = [4, 5, 6]
    max_depths = [40.0, 50.0, 60.0]
    ax_bloat.plot(
        q_scales,
        max_depths,
        color="#111111",
        linestyle=(0, (5, 2)),
        linewidth=1.05,
        zorder=2,
    )
    offsets = np.linspace(-0.14, 0.14, len(METHODS_ORDER))
    for offset, method in zip(offsets, METHODS_ORDER):
        meds: list[float] = []
        yerr_low: list[float] = []
        yerr_high: list[float] = []
        for nq in q_scales:
            vals = [
                _as_float(r["logical_depth"])
                for r in unique_runs
                if _as_int(r["num_qubits"]) == nq and str(r["method"]) == method
            ]
            med_v = float(np.median(vals))
            q25_v = float(np.percentile(vals, 25))
            q75_v = float(np.percentile(vals, 75))
            meds.append(med_v)
            yerr_low.append(med_v - q25_v)
            yerr_high.append(q75_v - med_v)
        st = METHOD_STYLE[method]
        ax_bloat.errorbar(
            np.asarray(q_scales, dtype=np.float64) + float(offset),
            meds,
            yerr=[yerr_low, yerr_high],
            color=st.color,
            linestyle=st.ls,
            marker=st.marker,
            markersize=3.4,
            linewidth=1.05,
            capsize=1.8,
            elinewidth=0.7,
            zorder=3,
        )
    ax_bloat.set_title("(l) Depth Bloat", pad=2.5, fontweight="bold", fontsize=8.6)
    ax_bloat.set_ylabel("Final Depth", fontsize=8.3)
    ax_bloat.set_xlabel("Qubits (n)", fontsize=8.2)
    ax_bloat.set_xticks(q_scales)
    ax_bloat.set_xticklabels(["4q", "5q", "6q"])
    ax_bloat.set_yticks([0, 20, 40, 60])
    ax_bloat.set_xlim(3.65, 6.35)
    ax_bloat.set_ylim(0.0, 66.0)
    ax_bloat.grid(True)

    # Shared top legend (8 entries: 5 canonical methods + Phase 0->1 + GHZ F=0.50 + d_max = 10n)
    handles: list[Line2D] = [
        Line2D(
            [0],
            [0],
            color=METHOD_STYLE[m].color,
            linestyle=METHOD_STYLE[m].ls,
            marker=METHOD_STYLE[m].marker,
            markersize=3.8,
            linewidth=1.2,
            label=METHOD_LABELS[m],
        )
        for m in METHODS_ORDER
    ]
    handles.extend(
        [
            Line2D(
                [0],
                [0],
                color="#666666",
                linestyle=":",
                linewidth=1.0,
                label="Phase 0→1 (40%)",
            ),
            Line2D(
                [0],
                [0],
                color="#444444",
                linestyle="--",
                linewidth=0.95,
                label="GHZ plateau (F = 0.50)",
            ),
            Line2D(
                [0],
                [0],
                color="#111111",
                linestyle=(0, (5, 2)),
                linewidth=1.05,
                label="d_max = 10n",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=8.0,
        handlelength=1.8,
        columnspacing=1.0,
    )

    return _save_pdf(fig, "fig3_convergence_bloat_multiscale.pdf")


# ---------------------------------------------------------------------------
# Figure 4: Noisy TVD Distribution & Topology Scaling (4 x 3 Grid, 372.0 pt)
# ---------------------------------------------------------------------------
def _qiskit_median(
    recs: Sequence[Mapping[str, object]],
    opt_level: int,
    key: str = "tvd",
) -> float | None:
    """Return exact median of Qiskit baseline metric across all seeds for a given optimization level."""
    vals = [
        _as_float(r[key])
        for r in recs
        if _as_int(r["optimization_level"]) == opt_level
        and key in r
        and r[key] is not None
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
    stage7_records: Sequence[Mapping[str, object]],
    qiskit_records: Sequence[Mapping[str, object]],
) -> Path:
    """Fig. 4: 4x3 layout-aligned noisy TVD across line_n (solid) vs ring_n (open)."""
    fig, axes = plt.subplots(
        4,
        3,
        figsize=(FIG_WIDTH_IN, 5.85),
        constrained_layout=True,
    )

    target_panels: tuple[tuple[int, int, str, str], ...] = (
        (0, 0, "(a)", "GHZ-4"),
        (0, 1, "(b)", "W-4"),
        (0, 2, "(c)", "Haar-4"),
        (1, 0, "(d)", "GHZ-5"),
        (1, 1, "(e)", "W-5"),
        (1, 2, "(f)", "Haar-5"),
        (2, 0, "(g)", "GHZ-6"),
        (2, 1, "(h)", "W-6"),
        (2, 2, "(i)", "Haar-6"),
        (3, 0, "(j)", "Dicke-4-2"),
    )

    x_idx = np.arange(len(METHODS_ORDER), dtype=np.float64)
    bar_w = 0.36

    for row, col, panel_tag, target in target_panels:
        ax = axes[row, col]
        for m_i, method in enumerate(METHODS_ORDER):
            line_vals = [
                _as_float(r["tvd"])
                for r in stage7_records
                if str(r["target"]) == target
                and str(r["method"]) == method
                and str(r["topology"]).startswith("line_")
            ]
            ring_vals = [
                _as_float(r["tvd"])
                for r in stage7_records
                if str(r["target"]) == target
                and str(r["method"]) == method
                and str(r["topology"]).startswith("ring_")
            ]
            st = METHOD_STYLE[method]
            for shift, vals, is_ring in (
                (-bar_w / 2.0, line_vals, False),
                (bar_w / 2.0, ring_vals, True),
            ):
                if not vals:
                    continue
                med = float(np.median(vals))
                q25 = float(np.percentile(vals, 25))
                q75 = float(np.percentile(vals, 75))
                # Solid method color for line_n (left bar); open white + colored hatch for ring_n (right bar)
                ax.bar(
                    float(m_i) + shift,
                    med,
                    width=bar_w,
                    color=st.color if not is_ring else "#FFFFFF",
                    edgecolor="#111111" if not is_ring else st.color,
                    linewidth=0.6 if not is_ring else 0.9,
                    hatch="" if not is_ring else "///",
                    alpha=0.90 if not is_ring else 1.0,
                    zorder=2,
                )
                ax.errorbar(
                    float(m_i) + shift,
                    med,
                    yerr=[[med - q25], [q75 - med]],
                    fmt="none",
                    ecolor="#111111",
                    elinewidth=0.65,
                    capsize=1.5,
                    zorder=3,
                )

        q_line = [
            r
            for r in qiskit_records
            if str(r["target"]) == target and str(r["topology"]).startswith("line_")
        ]
        q_ring = [
            r
            for r in qiskit_records
            if str(r["target"]) == target and str(r["topology"]).startswith("ring_")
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
                alpha=0.15,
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
                linewidth=0.85,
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

        ax.set_title(f"{panel_tag} {target}", pad=2.5, fontweight="bold", fontsize=8.6)
        ax.set_ylim(0.0, 0.68)
        ax.set_yticks([0.0, 0.3, 0.6])
        ax.set_xticks(x_idx)
        # Show short method x-ticks on all 6q panels (g)-(i) and bottom-left (j)
        if row == 2 or (row == 3 and col == 0):
            ax.set_xticklabels(
                list(SHORT_METHOD_TICKS),
                rotation=90,
                ha="center",
                va="top",
                fontsize=7.8,
            )
        else:
            ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel("Noisy TVD (↓)", fontsize=8.3)
        else:
            ax.set_yticklabels([])
        ax.grid(axis="y")

    # Panel (k): Multi-scale TVD Scaling (4q -> 5q -> 6q) on line_n
    ax_scale = axes[3, 1]
    q_scales = [4, 5, 6]
    for method in METHODS_ORDER:
        meds: list[float] = []
        for nq in q_scales:
            vals = [
                _as_float(r["tvd"])
                for r in stage7_records
                if _as_int(r["num_qubits"]) == nq
                and str(r["method"]) == method
                and str(r["topology"]).startswith("line_")
            ]
            meds.append(float(np.median(vals)))
        st = METHOD_STYLE[method]
        ax_scale.plot(
            q_scales,
            meds,
            color=st.color,
            linestyle=st.ls,
            marker=st.marker,
            markersize=3.6,
            linewidth=1.15,
        )
    q_o3_meds = [
        float(
            np.median(
                [
                    _as_float(r["tvd"])
                    for r in qiskit_records
                    if _as_int(r["num_qubits"]) == nq
                    and _as_int(r["optimization_level"]) == 3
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
        markersize=4.6,
        markeredgewidth=1.15,
        linewidth=1.1,
    )
    ax_scale.set_title("(k) TVD Scaling", pad=2.5, fontweight="bold", fontsize=8.6)
    ax_scale.set_ylabel("Median TVD", fontsize=8.3)
    ax_scale.set_xlabel("Qubits (n)", fontsize=8.2)
    ax_scale.set_xticks(q_scales)
    ax_scale.set_xticklabels(["4q", "5q", "6q"])
    ax_scale.set_yticks([0.0, 0.3, 0.6])
    ax_scale.set_xlim(3.75, 6.25)
    ax_scale.set_ylim(0.0, 0.68)
    ax_scale.grid(True)

    # Panel (l): Disaggregated Paired Topology Gain ΔTVD = TVD(line_n) - TVD(ring_n)
    ax_delta = axes[3, 2]
    by_run: dict[tuple[int, str, str, int], dict[str, float]] = defaultdict(dict)
    for r in stage7_records:
        topo_kind = "line" if str(r["topology"]).startswith("line_") else "ring"
        run_key = (
            _as_int(r["num_qubits"]),
            str(r["target"]),
            str(r["method"]),
            _as_int(r["seed"]),
        )
        by_run[run_key][topo_kind] = _as_float(r["tvd"])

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

    es_positions = [float(nq) - 0.18 for nq in q_scales]
    ga_positions = [float(nq) + 0.18 for nq in q_scales]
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
        patch.set_facecolor(METHOD_STYLE["OnePlusOneES"].color)
        patch.set_alpha(0.80)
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
        patch.set_alpha(0.80)
        patch.set_edgecolor("#111111")
        patch.set_hatch("//")

    ax_delta.axhline(0.0, color="#111111", linestyle="--", linewidth=0.75)
    ax_delta.set_title("(l) Paired ΔTVD", pad=2.5, fontweight="bold", fontsize=8.6)
    ax_delta.set_ylabel("ΔTVD (line−ring)", fontsize=8.2)
    ax_delta.set_xlabel("Qubits (n)", fontsize=8.2)
    ax_delta.set_xticks(q_scales)
    ax_delta.set_xticklabels(["4q", "5q", "6q"])
    ax_delta.set_xlim(3.45, 6.55)
    ax_delta.set_ylim(-0.022, 0.105)
    ax_delta.grid(axis="y")
    ax_delta.legend(
        handles=[
            mpatches.Patch(
                facecolor=METHOD_STYLE["OnePlusOneES"].color,
                edgecolor="#111111",
                hatch="xx",
                alpha=0.80,
                label="(1+1)-ES",
            ),
            mpatches.Patch(
                facecolor="#56B4E9",
                edgecolor="#111111",
                hatch="//",
                alpha=0.80,
                label="Pop. GAs",
            ),
        ],
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.90,
        edgecolor="#CCCCCC",
        fontsize=8.0,
        handlelength=1.2,
        borderpad=0.25,
        labelspacing=0.22,
    )

    # Shared top legend: solid patches match solid line_n bars; 'x' marker matches Panel (k) Qiskit-L3
    handles: list[mpatches.Patch | Line2D] = [
        mpatches.Patch(
            facecolor=METHOD_STYLE[m].color,
            edgecolor="#111111",
            hatch="",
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
                label="ring_n (open bar)",
            ),
            Line2D(
                [0],
                [0],
                color="#111111",
                linestyle="--",
                marker="x",
                markersize=4.5,
                markeredgewidth=1.1,
                linewidth=1.0,
                label="Qiskit-L3 (line_n)",
            ),
            Line2D(
                [0],
                [0],
                color="#444444",
                linestyle="-.",
                linewidth=1.0,
                label="Qiskit-L3 (ring_n)",
            ),
            Line2D(
                [0],
                [0],
                color="#777777",
                linestyle=":",
                linewidth=0.95,
                label="Qiskit-L0 (line_n)",
            ),
            mpatches.Patch(
                facecolor="#888888",
                alpha=0.22,
                edgecolor="none",
                label="Qiskit L0–L3 span",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=8.0,
        columnspacing=0.85,
        handlelength=1.6,
    )

    return _save_pdf(fig, "fig4_topology_tvd_comparison.pdf")


# ---------------------------------------------------------------------------
# Figure 5: Empirical Multi-Scale Failure Modes Diagnostics (372.0 pt, 2x2)
# ---------------------------------------------------------------------------
def generate_fig5_failure_modes(
    stage7_records: Sequence[Mapping[str, object]],
    qiskit_records: Sequence[Mapping[str, object]] | None = None,
) -> Path:
    """Fig. 5: Separated GHZ trap/solve rates (a1,a2), NISQ paradox (b), and CX starvation (c)."""
    if qiskit_records is None:
        qk_path = RESULTS_DIR / "qiskit_deterministic_baselines.json"
        qiskit_records = load_qiskit_baselines() if qk_path.is_file() else []

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(FIG_WIDTH_IN, 5.15),
        constrained_layout=True,
    )
    ax_a1 = axes[0, 0]
    ax_a2 = axes[0, 1]
    ax_b = axes[1, 0]
    ax_c = axes[1, 1]

    unique_runs = [r for r in stage7_records if str(r["topology"]).startswith("line_")]
    q_scales = [4, 5, 6]
    x_q = np.arange(len(q_scales), dtype=np.float64)
    bar_w = 0.155

    # -----------------------------------------------------------------------
    # Top Row: Panel (a1) Separable Trapping & Panel (a2) Near-Optimal Solve Rate
    # -----------------------------------------------------------------------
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
                if _as_int(r["num_qubits"]) == nq
                and str(r["target"]).startswith("GHZ-")
                and str(r["method"]) == method
            ]
            n_recs = len(recs)
            trapped = sum(
                1 for r in recs if abs(_as_float(r["ideal_fidelity"]) - 0.5) <= 0.01
            )
            solved = sum(1 for r in recs if _as_float(r["ideal_fidelity"]) >= 0.99)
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
        offset = (float(m_i) - 2.0) * bar_w
        xs_pos = x_q + offset

        for ax_sub, rates, err_lo, err_hi in (
            (ax_a1, trap_rates, trap_err_lo, trap_err_hi),
            (ax_a2, solve_rates, solve_err_lo, solve_err_hi),
        ):
            ax_sub.bar(
                xs_pos,
                rates,
                width=bar_w,
                color=st.color,
                edgecolor="#111111",
                linewidth=0.55,
                hatch=st.hatch,
                zorder=2,
            )
            ax_sub.errorbar(
                xs_pos,
                rates,
                yerr=[err_lo, err_hi],
                fmt="none",
                ecolor="#111111",
                elinewidth=0.65,
                capsize=1.3,
                zorder=3,
            )

    ghz_ticks = ["GHZ-4\n(n=15)", "GHZ-5\n(n=12)", "GHZ-6\n(n=12)"]
    ax_a1.set_title(
        "(a1) GHZ Trapping (|F−0.5|≤0.01)",
        pad=3.5,
        fontsize=8.5,
        fontweight="bold",
    )
    ax_a1.set_ylabel("Trapped Runs (%)", fontsize=8.3)
    ax_a1.set_xticks(x_q)
    ax_a1.set_xticklabels(ghz_ticks, fontsize=7.8)
    ax_a1.set_ylim(0.0, 108.0)
    ax_a1.grid(axis="y")

    ax_a2.set_title(
        "(a2) GHZ Solve Rate (F≥0.99)",
        pad=3.5,
        fontsize=8.5,
        fontweight="bold",
    )
    ax_a2.set_ylabel("Solved Runs (%)", fontsize=8.3)
    ax_a2.set_xticks(x_q)
    ax_a2.set_xticklabels(ghz_ticks, fontsize=7.8)
    ax_a2.set_ylim(0.0, 108.0)
    ax_a2.grid(axis="y")

    # -----------------------------------------------------------------------
    # Bottom-Left Panel (b): NISQ Compilation Paradox (Paul Tol Qubit Palette)
    # -----------------------------------------------------------------------
    q_style: dict[int, tuple[str, str, str]] = {
        4: ("#332288", "o", "4q"),
        5: ("#117733", "s", "5q"),
        6: ("#882255", "^", "6q"),
    }
    for nq in q_scales:
        recs_q = [r for r in stage7_records if _as_int(r["num_qubits"]) == nq]
        xs = np.asarray([_as_float(r["routed_cx_count"]) for r in recs_q], dtype=np.float64)
        ys = np.asarray([_as_float(r["tvd"]) for r in recs_q], dtype=np.float64)
        q_col, q_mk, q_lbl = q_style[nq]
        ax_b.scatter(
            xs,
            ys,
            s=8.5,
            color=q_col,
            marker=q_mk,
            alpha=0.34,
            edgecolors="none",
            label=q_lbl,
            zorder=2,
        )

    # Overlay (1+1)-ES 4q->6q median trajectory
    es_pts: list[tuple[float, float]] = []
    for nq in q_scales:
        es_recs = [
            r
            for r in stage7_records
            if _as_int(r["num_qubits"]) == nq and str(r["method"]) == "OnePlusOneES"
        ]
        if es_recs:
            es_pts.append(
                (
                    float(np.median([_as_float(r["routed_cx_count"]) for r in es_recs])),
                    float(np.median([_as_float(r["tvd"]) for r in es_recs])),
                )
            )
    if es_pts:
        ax_b.plot(
            [p[0] for p in es_pts],
            [p[1] for p in es_pts],
            color="#D55E00",
            linestyle="-",
            marker="D",
            markersize=4.8,
            markeredgecolor="#111111",
            markeredgewidth=0.8,
            linewidth=1.3,
            label="(1+1)-ES",
            zorder=5,
        )

    # Overlay Qiskit-L3 4q->6q median trajectory (19.5 -> 60.0 -> 129.0 routed CX)
    qk_pts: list[tuple[float, float]] = []
    for nq in q_scales:
        qk_recs = [
            r
            for r in qiskit_records
            if _as_int(r["num_qubits"]) == nq
            and _as_int(r["optimization_level"]) == 3
        ]
        if qk_recs:
            cx_field = "routed_cx_count" if "routed_cx_count" in qk_recs[0] else "cx_count"
            qk_pts.append(
                (
                    float(np.median([_as_float(r[cx_field]) for r in qk_recs])),
                    float(np.median([_as_float(r["tvd"]) for r in qk_recs])),
                )
            )
    if qk_pts:
        ax_b.plot(
            [p[0] for p in qk_pts],
            [p[1] for p in qk_pts],
            color="#111111",
            linestyle="--",
            marker="X",
            markersize=5.2,
            markerfacecolor="#FFFFFF",
            markeredgecolor="#111111",
            markeredgewidth=1.0,
            linewidth=1.25,
            label="Qiskit-L3",
            zorder=6,
        )

    ax_b.axhline(0.5, color="#666666", linestyle=":", linewidth=0.75, alpha=0.8)
    ax_b.set_title(
        "(b) NISQ Paradox (CX vs. TVD)",
        pad=3.5,
        fontsize=8.5,
        fontweight="bold",
    )
    ax_b.set_xlabel("Routed Physical CX Count", fontsize=8.3)
    ax_b.set_ylabel("Noisy TVD", fontsize=8.3)

    all_routed_cx = [_as_float(r["routed_cx_count"]) for r in stage7_records]
    all_tvd = [_as_float(r["tvd"]) for r in stage7_records]
    max_data_cx = max(
        all_routed_cx + ([p[0] for p in qk_pts] if qk_pts else [0.0])
    )
    x_lower = -4.0
    x_upper = float(math.ceil(max_data_cx * 1.05)) if all_routed_cx else 162.0
    y_lower = 0.0
    y_upper = max(0.98, float(math.ceil(max(all_tvd) * 100.0 + 4.0) / 100.0)) if all_tvd else 0.98
    ax_b.set_xlim(x_lower, x_upper)
    ax_b.set_ylim(y_lower, y_upper)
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
    ax_b.grid(True)
    b_handles: list[Line2D] = [
        Line2D(
            [0],
            [0],
            color=q_style[nq][0],
            marker=q_style[nq][1],
            linestyle="none",
            markersize=4.8,
            alpha=0.90,
            label=q_style[nq][2],
        )
        for nq in q_scales
    ]
    if es_pts:
        b_handles.append(
            Line2D(
                [0],
                [0],
                color="#D55E00",
                linestyle="-",
                marker="D",
                markersize=4.8,
                markeredgecolor="#111111",
                markeredgewidth=0.8,
                linewidth=1.3,
                label="(1+1)-ES",
            )
        )
    if qk_pts:
        b_handles.append(
            Line2D(
                [0],
                [0],
                color="#111111",
                linestyle="--",
                marker="X",
                markersize=5.2,
                markerfacecolor="#FFFFFF",
                markeredgecolor="#111111",
                markeredgewidth=1.0,
                linewidth=1.25,
                label="Qiskit-L3",
            )
        )
    ax_b.legend(
        handles=b_handles,
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.92,
        edgecolor="#CCCCCC",
        fontsize=8.0,
        handletextpad=0.35,
        columnspacing=0.65,
        borderpad=0.25,
        labelspacing=0.22,
    )

    # -----------------------------------------------------------------------
    # Bottom-Right Panel (c): Logical CNOT Starvation + Shende/Plesch Bounds
    # -----------------------------------------------------------------------
    x_q3 = np.arange(len(q_scales), dtype=np.float64)
    for m_i, method in enumerate(METHODS_ORDER):
        meds: list[float] = []
        yerr_lo: list[float] = []
        yerr_hi: list[float] = []
        for nq in q_scales:
            vals = [
                _as_float(r["cx_count"])
                for r in unique_runs
                if _as_int(r["num_qubits"]) == nq
                and (
                    str(r["target"]).startswith("W-")
                    or str(r["target"]).startswith("Haar-")
                )
                and str(r["method"]) == method
            ]
            med_c = float(np.median(vals))
            q25_c = float(np.percentile(vals, 25))
            q75_c = float(np.percentile(vals, 75))
            meds.append(med_c)
            yerr_lo.append(med_c - q25_c)
            yerr_hi.append(q75_c - med_c)
        st = METHOD_STYLE[method]
        offset = (float(m_i) - 2.0) * bar_w
        ax_c.bar(
            x_q3 + offset,
            meds,
            width=bar_w,
            color=st.color,
            edgecolor="#111111",
            linewidth=0.55,
            hatch=st.hatch,
            zorder=2,
        )
        ax_c.errorbar(
            x_q3 + offset,
            meds,
            yerr=[yerr_lo, yerr_hi],
            fmt="none",
            ecolor="#111111",
            elinewidth=0.65,
            capsize=1.3,
            zorder=3,
        )

    # Overlay Shende/Plesch generic Haar-random CNOT lower bounds: 5, 12, 27 CX
    shende_bounds = (5.0, 12.0, 27.0)
    for idx_q, lb_cx in enumerate(shende_bounds):
        ax_c.hlines(
            lb_cx,
            float(idx_q) - 0.42,
            float(idx_q) + 0.42,
            colors="#111111",
            linestyles="--",
            linewidth=1.35,
            zorder=5,
        )

    ax_c.set_title(
        "(c) CX Starvation (W & Haar)",
        pad=3.5,
        fontsize=8.5,
        fontweight="bold",
    )
    ax_c.set_ylabel("Logical CX Count", fontsize=8.3)
    ax_c.set_xlabel("Qubits (n)", fontsize=8.3)
    ax_c.set_xticks(x_q3)
    ax_c.set_xticklabels(["4q", "5q", "6q"], fontsize=7.8)
    ax_c.set_ylim(0.0, 38.5)
    ax_c.grid(axis="y")
    ax_c.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="#111111",
                linestyle="--",
                linewidth=1.3,
                label="Shende LB (5, 12, 27)",
            )
        ],
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.92,
        edgecolor="#CCCCCC",
        fontsize=8.0,
        handlelength=1.5,
        borderpad=0.25,
    )

    # Shared top legend scoped explicitly to Panels (a1), (a2) & (c)
    handles: list[mpatches.Patch] = [
        mpatches.Patch(
            facecolor=METHOD_STYLE[m].color,
            edgecolor="#111111",
            hatch=METHOD_STYLE[m].hatch,
            label=METHOD_LABELS[m],
        )
        for m in METHODS_ORDER
    ]
    fig.legend(
        handles=handles,
        title="Evolutionary Methods — Panels (a1), (a2) & (c)",
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=8.0,
        columnspacing=1.0,
        handlelength=1.6,
    )

    return _save_pdf(fig, "fig5_failure_modes_diagnostics.pdf")


def generate_all_figures() -> list[Path]:
    """Generate all 5 Springer Nature native 372.0 pt vector PDFs from real empirical data."""
    configure_matplotlib()
    stage7_records = load_stage7_records()
    qiskit_records = load_qiskit_baselines()

    outputs = [
        generate_fig1_architecture(),
        generate_fig2_ablation_stages1to6(),
        generate_fig3_convergence_bloat(stage7_records),
        generate_fig4_topology_tvd(stage7_records, qiskit_records),
        generate_fig5_failure_modes(stage7_records, qiskit_records),
    ]
    return outputs


def main() -> None:
    outputs = generate_all_figures()
    for path in outputs:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
