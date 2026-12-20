from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import warnings
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)

METRICS: tuple[str, ...] = (
    "ideal_fidelity",
    "noisy_fidelity",
    "tvd",
    "tvd_exact",
    "logical_depth",
    "physical_depth",
    "cx_count",
    "routed_cx_count",
    "swap_count",
    "total_evaluations",
    "noisy_fidelity_opt0",
    "tvd_opt0",
    "tvd_exact_opt0",
    "physical_depth_opt0",
    "routed_cx_count_opt0",
    "swap_count_opt0",
)

QISKIT_METRIC_MAP: dict[str, str] = {
    "noisy_fidelity": "noisy_fidelity",
    "tvd": "tvd",
    "tvd_exact": "tvd_exact",
    "physical_depth": "physical_depth",
    "routed_cx_count": "cx_count",
    "swap_count": "swap_count",
}

METHOD_ORDER: tuple[str, ...] = (
    "MultiPhase_AdaptiveGA",
    "MultiPhase_StaticGA",
    "SinglePhase_CoupledGA",
    "OnePlusOneES",
    "RandomSearch",
)

METHOD_LATEX_LABELS: dict[str, str] = {
    "MultiPhase_AdaptiveGA": "Adapt-GA",
    "MultiPhase_StaticGA": "Static-GA",
    "SinglePhase_CoupledGA": "Coupl-GA",
    "OnePlusOneES": "(1+1)-ES",
    "RandomSearch": "Rand-Search",
    "Qiskit_opt3": "Qiskit-L3",
    "OnePlusOneES_COBYLA": "ES+COBYLA",
    "HEA_COBYLA": "HEA+COBYLA",
    "Sparse_GleinigHoefler": "Sparse-QSP",
    "Approx_SparseQSP": "Approx-QSP",
    "Analytic_Canonical": "Analytic-Canon",
    "Tuned_CrossoverGA": "Tuned-GA",
    "Tuned_OnePlusOneES": "Tuned-ES",
    "P100_XoverOn": "GA (P=100, Xover-On)",
    "Fact_P100_XoverOn": "Fact (P=100, Xover-On)",
    "Fact_P100_XoverOff": "Fact (P=100, Xover-Off)",
    "Fact_P10_XoverOn": "Fact (P=10, Xover-On)",
    "Fact_P10_XoverOff": "Fact (P=10, Xover-Off)",
    "SmallGA_P20_XoverOn": "Small-GA (P=20)",
    "SmallGA_P50_XoverOn": "Small-GA (P=50)",
    "StaticGA_Matched": "Static-GA (Matched)",
    "StaticGA_PlusStepsize": "Static-GA + Stepsize",
    "StaticGA_PlusUCB1": "Static-GA + UCB1",
    "StaticGA_PlusSharing": "Static-GA + Sharing",
    "StaticGA_PlusAdaptiveRates": "Static-GA + AdaptRates",
    "SinglePhase_Static_Matched": "SP-Static (Matched)",
    "MutationOnlyGA_P100": "MutOnly-GA (P=100)",
    "MuPlusLambdaES_P10": "(1+9)-ES (P=10)",
    "StaticGA_PlusArity": "Static-GA + Arity",
    "StaticGA_PlusSlidingRankUCB1": "Static-GA + RankUCB1",
    "StaticGA_PlusArityAndSlidingRankUCB1": "Static-GA + Arity + RankUCB1",
    "OnePlusOneES_PlusArity": "(1+1)-ES + Arity",
}

# All C(5, 2) = 10 evolutionary method pairs
PAIRED_METHOD_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("MultiPhase_AdaptiveGA", "MultiPhase_StaticGA"),
    ("MultiPhase_AdaptiveGA", "SinglePhase_CoupledGA"),
    ("MultiPhase_AdaptiveGA", "OnePlusOneES"),
    ("MultiPhase_AdaptiveGA", "RandomSearch"),
    ("OnePlusOneES", "MultiPhase_StaticGA"),
    ("OnePlusOneES", "SinglePhase_CoupledGA"),
    ("OnePlusOneES", "RandomSearch"),
    ("MultiPhase_StaticGA", "SinglePhase_CoupledGA"),
    ("MultiPhase_StaticGA", "RandomSearch"),
    ("SinglePhase_CoupledGA", "RandomSearch"),
)

NOISELESS_METRICS: tuple[str, ...] = (
    "ideal_fidelity",
    "logical_depth",
    "cx_count",
    "total_evaluations",
)

TOPOLOGY_METRICS: tuple[str, ...] = (
    "noisy_fidelity",
    "tvd",
    "tvd_exact",
    "physical_depth",
    "routed_cx_count",
    "swap_count",
    "noisy_fidelity_opt0",
    "tvd_opt0",
    "tvd_exact_opt0",
    "physical_depth_opt0",
    "routed_cx_count_opt0",
    "swap_count_opt0",
)

SOLVE_THRESHOLDS: tuple[float, ...] = (0.90, 0.95, 0.99, 0.999)

DEFAULT_RUNTIME_SUITE_DIRS: tuple[Path, ...] = (
    PROJECT_ROOT / "tests" / "Etapa7_QSP_Benchmark",
    PROJECT_ROOT / "tests" / "Etapa7_RQ2_Controls",
    PROJECT_ROOT / "tests" / "Etapa7_RQ2_Factorial",
    PROJECT_ROOT / "tests" / "Etapa7_Regime_Sweep",
    PROJECT_ROOT / "tests" / "Etapa7_P1_Memetic",
    PROJECT_ROOT / "tests" / "Etapa7_Operator_Diagnostics",
    PROJECT_ROOT / "tests" / "Etapa7_P1_Haar",
)

if set(NOISELESS_METRICS) | set(TOPOLOGY_METRICS) != set(METRICS) or not set(
    NOISELESS_METRICS
).isdisjoint(TOPOLOGY_METRICS):
    raise RuntimeError("NOISELESS_METRICS and TOPOLOGY_METRICS must form an exact partition of METRICS")


def compute_descriptive_stats(
    values: Sequence[float],
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, float]:
    """Compute non-parametric and parametric descriptive statistics with deterministic bootstrap 95% CI."""
    if len(values) == 0:
        raise ValueError("values must not be empty")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")

    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    q25_val = float(np.percentile(arr, 25))
    median_val = float(np.percentile(arr, 50))
    q75_val = float(np.percentile(arr, 75))
    iqr_val = float(q75_val - q25_val)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    if n == 1 or np.allclose(arr, arr[0]):
        ci95_low = median_val
        ci95_high = median_val
    else:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(n_boot, n))
        boot_medians = np.median(arr[indices], axis=1)
        ci95_low = float(np.percentile(boot_medians, 2.5))
        ci95_high = float(np.percentile(boot_medians, 97.5))

    return {
        "n": n,
        "mean": mean_val,
        "std": std_val,
        "median": median_val,
        "iqr": iqr_val,
        "q25": q25_val,
        "q75": q75_val,
        "min": min_val,
        "max": max_val,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
    }


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute non-parametric effect size Cliff's delta in [-1.0, 1.0]."""
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")

    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    diff = arr_x[:, None] - arr_y[None, :]
    n_greater = int(np.sum(diff > 0.0))
    n_less = int(np.sum(diff < 0.0))
    return float((n_greater - n_less) / (arr_x.size * arr_y.size))


def cliffs_delta_magnitude(delta: float) -> str:
    """Classify Cliff's delta magnitude using Romano et al. (2006) thresholds."""
    abs_d = abs(delta)
    if abs_d < 0.147:
        return "negligible"
    if abs_d < 0.33:
        return "small"
    if abs_d < 0.474:
        return "medium"
    return "large"


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni FWER correction preserving original order."""
    m = len(p_values)
    if m == 0:
        return []

    order = sorted(range(m), key=lambda idx: float(p_values[idx]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        raw_p = float(p_values[orig_idx])
        candidate = min(1.0, max(0.0, (m - rank) * raw_p))
        running_max = max(running_max, candidate)
        adjusted[orig_idx] = running_max
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Apply step-up Benjamini-Hochberg FDR adjustment preserving original order."""
    m = len(p_values)
    if m == 0:
        return []

    order = sorted(range(m), key=lambda idx: float(p_values[idx]))
    adjusted = [0.0] * m
    running_min = 1.0
    for rev_pos in range(m - 1, -1, -1):
        orig_idx = order[rev_pos]
        raw_p = float(p_values[orig_idx])
        candidate = min(1.0, max(0.0, (m / float(rev_pos + 1)) * raw_p))
        running_min = min(running_min, candidate)
        adjusted[orig_idx] = running_min
    return adjusted


def hodges_lehmann_pseudomedian(values: Sequence[float]) -> float:
    """Compute Hodges-Lehmann one-sample / paired pseudo-median over Walsh averages (d_i + d_j) / 2."""
    if len(values) == 0:
        raise ValueError("values must not be empty")
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 1 or np.allclose(arr, arr[0]):
        return float(arr[0])
    if n <= 2000:
        i_idx, j_idx = np.triu_indices(n)
        walsh = 0.5 * (arr[i_idx] + arr[j_idx])
        return float(np.median(walsh))
    return float(np.median(arr))


def hodges_lehmann_ci(
    values: Sequence[float],
    confidence: float = 0.90,
) -> tuple[float, float]:
    """Compute Bauer (1972) Wilcoxon signed-rank confidence interval over sorted Walsh averages."""
    if len(values) == 0:
        raise ValueError("values must not be empty")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")

    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 1 or np.allclose(arr, arr[0]):
        v = float(arr[0])
        return (v, v)

    if n > 2000:
        alpha_half = (1.0 - confidence) * 50.0
        return (float(np.percentile(arr, alpha_half)), float(np.percentile(arr, 100.0 - alpha_half)))

    i_idx, j_idx = np.triu_indices(n)
    walsh = np.sort(0.5 * (arr[i_idx] + arr[j_idx]))
    total_pairs = int(walsh.size)
    alpha_tail = 0.5 * (1.0 - confidence)

    if n <= 50:
        max_t = n * (n + 1) // 2
        dp = np.zeros(max_t + 1, dtype=np.float64)
        dp[0] = 1.0
        for r in range(1, n + 1):
            dp[r:] += dp[:-r]
        cdf = np.cumsum(dp) / (2.0**n)
        valid_k = np.where(cdf <= alpha_tail + 1e-15)[0]
        k = int(valid_k[-1]) + 1 if valid_k.size > 0 else 0
    else:
        mu_t = n * (n + 1) / 4.0
        sigma_t = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z = float(stats.norm.ppf(1.0 - alpha_tail))
        k = max(0, math.floor(mu_t - 0.5 - z * sigma_t))

    low_idx = min(max(0, k), total_pairs - 1)
    high_idx = max(0, min(total_pairs - 1, total_pairs - 1 - k))
    if low_idx > high_idx:
        low_idx, high_idx = 0, total_pairs - 1
    return (float(walsh[low_idx]), float(walsh[high_idx]))


def rank_biserial_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Kerby (2014) matched-pairs rank-biserial correlation r_rb in [-1.0, 1.0].

    Over non-zero paired differences d_i = x_i - y_i != 0 (n_nz = |{i : d_i != 0}|)
    with mid-rank ties R_i = rank(|d_i|):
        r_rb = (sum_{d_i > 0} R_i - sum_{d_i < 0} R_i) / (n_nz * (n_nz + 1) / 2),
    returning 0.0 when n_nz == 0.
    """
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")
    if len(x) != len(y):
        raise ValueError(f"Paired samples must have equal length (got {len(x)} and {len(y)})")

    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    diff = arr_x - arr_y
    nz_mask = ~np.isclose(diff, 0.0, rtol=0.0, atol=1e-15)
    nz_diff = diff[nz_mask]
    n_nz = int(nz_diff.size)
    if n_nz == 0:
        return 0.0

    ranks = stats.rankdata(np.abs(nz_diff), method="average")
    w_plus = float(np.sum(ranks[nz_diff > 0.0]))
    w_minus = float(np.sum(ranks[nz_diff < 0.0]))
    denom = n_nz * (n_nz + 1) / 2.0
    r_rb = (w_plus - w_minus) / denom
    return float(max(-1.0, min(1.0, r_rb)))


def wilson_score_interval(
    successes: int,
    n: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute Wilson (1927) score confidence interval [low, high] for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError(f"successes must be in [0, {n}] (got {successes})")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")

    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n))) / denom
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == n else min(1.0, center + half)
    return (float(low), float(high))


def compare_paired_methods(
    x: Sequence[float],
    y: Sequence[float],
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Run paired Wilcoxon signed-rank (with tie & Pratt sensitivity diagnostics), r_rb, MWU, and Cliff's delta.

    Note: ``median_diff`` is explicitly defined as ``Delta Med(x, y) := median_i(x_i - y_i)``.
    """
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")
    if len(x) != len(y):
        raise ValueError(f"Paired samples must have equal length (got {len(x)} and {len(y)})")

    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    diff = arr_x - arr_y
    nz_mask = ~np.isclose(diff, 0.0, rtol=0.0, atol=1e-15)
    n_nonzero = int(np.sum(nz_mask))
    n_zero = int(diff.size - n_nonzero)

    if n_nonzero == 0 or np.allclose(diff, 0.0):
        w_stat = 0.0
        w_p = 1.0
        pratt_p = 1.0
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                w_res = stats.wilcoxon(arr_x, arr_y, alternative=alternative, zero_method="wilcox")
            w_stat = float(w_res.statistic)
            w_p = float(w_res.pvalue)
        except ValueError:
            w_stat = 0.0
            w_p = 1.0
        if n_zero == 0:
            pratt_p = w_p
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    pratt_res = stats.wilcoxon(arr_x, arr_y, alternative=alternative, zero_method="pratt")
                pratt_p = float(pratt_res.pvalue)
            except ValueError:
                pratt_p = 1.0

    r_rb = rank_biserial_correlation(x, y)
    hl_est = hodges_lehmann_pseudomedian(diff.tolist())
    mw_method = "exact" if (arr_x.size + arr_y.size) <= 16 else "auto"
    mw_res = stats.mannwhitneyu(arr_x, arr_y, alternative=alternative, method=mw_method)
    mw_u = float(mw_res.statistic)
    mw_p = float(mw_res.pvalue)
    delta = cliffs_delta(x, y)

    return {
        "n": int(arr_x.size),
        "n_zero": n_zero,
        "n_nonzero": n_nonzero,
        "zero_method": "wilcox",
        "statistic": w_stat,
        "p_value": w_p,
        "wilcoxon_statistic": w_stat,
        "wilcoxon_p_value": w_p,
        "pratt_p_value": pratt_p,
        "rank_biserial_r": r_rb,
        "hodges_lehmann": hl_est,
        "mannwhitney_u": mw_u,
        "mannwhitney_p_value": mw_p,
        "cliffs_delta": delta,
        "median_x": float(np.median(arr_x)),
        "median_y": float(np.median(arr_y)),
        "median_diff": float(np.median(diff)),
        "mean_diff": float(np.mean(diff)),
    }


def compare_against_scalar(
    x: Sequence[float],
    baseline_value: float,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """[DEPRECATED] Compare a stochastic sample against a constant scalar baseline.

    Retained strictly for backward API/test compatibility. Production Qiskit comparisons
    must use seed-matched paired runs via ``_build_qiskit_opt3_comparisons`` to avoid
    scalar pseudo-replication.
    """
    if len(x) == 0:
        raise ValueError("x must not be empty")
    baseline_vec = [float(baseline_value)] * len(x)
    return compare_paired_methods(x, baseline_vec, alternative=alternative)


def stratified_paired_permutation_test(
    x: Sequence[float],
    y: Sequence[float],
    strata: Sequence[Any],
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Target-stratified Rademacher sign-flip permutation test giving equal 1/G weight to each target stratum."""
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")
    if len(x) != len(y) or len(x) != len(strata):
        raise ValueError("x, y, and strata must have identical lengths")
    if n_perm <= 0:
        raise ValueError("n_perm must be positive")

    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    diff = arr_x - arr_y
    n_obs = int(diff.size)

    stratum_labels = [str(s) for s in strata]
    unique_strata = sorted(set(stratum_labels))
    n_strata = len(unique_strata)
    stratum_indices: list[npt.NDArray[np.int64]] = [
        np.array([idx for idx, s in enumerate(stratum_labels) if s == u_s], dtype=np.int64)
        for u_s in unique_strata
    ]

    obs_medians = np.array([float(np.median(diff[idx_arr])) for idx_arr in stratum_indices], dtype=np.float64)
    obs_means = np.array([float(np.mean(diff[idx_arr])) for idx_arr in stratum_indices], dtype=np.float64)
    t_obs_median = float(np.mean(obs_medians))
    t_obs_mean = float(np.mean(obs_means))

    if np.allclose(diff, 0.0, rtol=0.0, atol=1e-15):
        p_perm_median = 1.0
        p_perm_mean = 1.0
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, n_obs))
        perm_diffs = signs * diff[None, :]

        perm_stratum_medians = np.empty((n_perm, n_strata), dtype=np.float64)
        perm_stratum_means = np.empty((n_perm, n_strata), dtype=np.float64)
        for g_idx, idx_arr in enumerate(stratum_indices):
            sub = perm_diffs[:, idx_arr]
            perm_stratum_medians[:, g_idx] = np.median(sub, axis=1)
            perm_stratum_means[:, g_idx] = np.mean(sub, axis=1)

        t_perm_median = np.mean(perm_stratum_medians, axis=1)
        t_perm_mean = np.mean(perm_stratum_means, axis=1)

        exceed_med = int(np.sum(np.abs(t_perm_median) >= abs(t_obs_median) - 1e-15))
        exceed_mean = int(np.sum(np.abs(t_perm_mean) >= abs(t_obs_mean) - 1e-15))
        p_perm_median = float((1 + exceed_med) / (n_perm + 1))
        p_perm_mean = float((1 + exceed_mean) / (n_perm + 1))

    if n_strata < 2 or np.allclose(obs_medians, 0.0, rtol=0.0, atol=1e-15):
        cluster_w_stat = 0.0
        cluster_w_p = 1.0
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                cw = stats.wilcoxon(obs_medians, alternative="two-sided", zero_method="wilcox")
            cluster_w_stat = float(cw.statistic)
            cluster_w_p = float(cw.pvalue)
        except ValueError:
            cluster_w_stat = 0.0
            cluster_w_p = 1.0

    cluster_r_rb = rank_biserial_correlation(obs_medians.tolist(), [0.0] * n_strata)

    return {
        "n_obs": float(n_obs),
        "n_strata": float(n_strata),
        "n_perm": float(n_perm),
        "t_obs_median": t_obs_median,
        "t_obs_mean": t_obs_mean,
        "p_perm": p_perm_median,
        "p_perm_median": p_perm_median,
        "p_perm_mean": p_perm_mean,
        "cluster_median_of_medians": float(np.median(obs_medians)),
        "cluster_wilcoxon_statistic": cluster_w_stat,
        "cluster_wilcoxon_p_value": cluster_w_p,
        "cluster_rank_biserial_r": cluster_r_rb,
    }


def tost_paired_wilcoxon(
    x: Sequence[float],
    y: Sequence[float],
    margin: float = 0.02,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, float | bool]:
    """Non-parametric paired Wilcoxon TOST equivalence test against symmetric [-margin, +margin]."""
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")
    if len(x) != len(y):
        raise ValueError(f"Paired samples must have equal length (got {len(x)} and {len(y)})")
    if margin <= 0.0:
        raise ValueError("margin must be strictly positive")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")

    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    d = arr_x - arr_y
    n = int(d.size)

    shifted_low = d + margin
    if np.allclose(shifted_low, 0.0, rtol=0.0, atol=1e-15):
        p_lower = 1.0
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                res_low = stats.wilcoxon(shifted_low, alternative="greater", zero_method="wilcox")
            p_lower = float(res_low.pvalue)
        except ValueError:
            p_lower = 1.0

    shifted_high = d - margin
    if np.allclose(shifted_high, 0.0, rtol=0.0, atol=1e-15):
        p_upper = 1.0
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                res_high = stats.wilcoxon(shifted_high, alternative="less", zero_method="wilcox")
            p_upper = float(res_high.pvalue)
        except ValueError:
            p_upper = 1.0

    p_tost = float(max(p_lower, p_upper))
    med_diff = float(np.median(d))
    hl_est = hodges_lehmann_pseudomedian(d.tolist())
    hl_ci90_low, hl_ci90_high = hodges_lehmann_ci(d.tolist(), confidence=0.90)

    if n == 1 or np.allclose(d, d[0]):
        ci90_low = med_diff
        ci90_high = med_diff
    else:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(n_boot, n))
        boot_medians = np.median(d[indices], axis=1)
        ci90_low = float(np.percentile(boot_medians, 5.0))
        ci90_high = float(np.percentile(boot_medians, 95.0))

    equivalent = bool((p_tost < 0.05) and (ci90_low > -margin) and (ci90_high < margin))
    return {
        "n": float(n),
        "margin": float(margin),
        "median_diff": med_diff,
        "hodges_lehmann": hl_est,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "ci90_low": ci90_low,
        "ci90_high": ci90_high,
        "hl_ci90_low": hl_ci90_low,
        "hl_ci90_high": hl_ci90_high,
        "equivalent": equivalent,
    }


def _apply_holm_to_rows(rows: list[dict[str, Any]], group_keys: tuple[str, ...]) -> None:
    """Populate p_holm, p_fdr_bh, mannwhitney_p_holm, and holm_family_size in-place per family."""
    families: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        family_id = tuple(row[k] for k in group_keys)
        families[family_id].append(idx)

    for indices in families.values():
        raw_p = [float(rows[i]["p_raw"]) for i in indices]
        adj_p = holm_bonferroni(raw_p)
        fdr_p = benjamini_hochberg(raw_p)
        has_mw = all("mannwhitney_p_raw" in rows[i] for i in indices)
        mw_adj_p: list[float | None] = (
            [float(v) for v in holm_bonferroni([float(rows[i]["mannwhitney_p_raw"]) for i in indices])]
            if has_mw
            else [None] * len(indices)
        )
        family_size = len(indices)
        for idx, p_h, p_q, mw_h in zip(indices, adj_p, fdr_p, mw_adj_p):
            rows[idx]["p_holm"] = p_h
            rows[idx]["p_fdr_bh"] = p_q
            if mw_h is not None:
                rows[idx]["mannwhitney_p_holm"] = mw_h
            rows[idx]["holm_family_size"] = family_size
            rows[idx]["significant_005"] = p_h < 0.05
            rows[idx]["significant_fdr_005"] = p_q < 0.05


def _method_sort_key(method: str) -> tuple[int, str]:
    try:
        return (METHOD_ORDER.index(method), method)
    except ValueError:
        return (len(METHOD_ORDER), method)


def _available_metrics(
    records: Sequence[dict[str, Any]],
    candidates: Sequence[str],
) -> tuple[str, ...]:
    """Return subset of candidate metrics present and non-null across all records."""
    if not records:
        return ()
    return tuple(m for m in candidates if all(m in r and r[m] is not None for r in records))


def _topology_family(topology: str) -> str:
    if topology.startswith("line_"):
        return "line_n"
    if topology.startswith("ring_"):
        return "ring_n"
    return topology


def _record_field_value(rec: dict[str, Any], field: str) -> Any:
    if field == "topology_family":
        return _topology_family(str(rec["topology"]))
    return rec[field]


def _average_records_across_topologies(
    records: Sequence[dict[str, Any]],
    key_fields: tuple[str, ...],
    avg_metrics: Sequence[str],
) -> list[dict[str, Any]]:
    """Average topology-dependent metrics within each independent run (across line_n and ring_n)."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = tuple(rec[f] for f in key_fields)
        grouped[key].append(rec)

    averaged: list[dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        grp = sorted(
            grouped[key],
            key=lambda r: (0 if str(r.get("topology", "")).startswith("line_") else 1, str(r.get("topology", ""))),
        )
        base = dict(grp[0])
        base["topology"] = "topology_mean"
        for metric in avg_metrics:
            if all(metric in r and r[metric] is not None for r in grp):
                base[metric] = float(np.mean([float(r[metric]) for r in grp]))
        averaged.append(base)
    return averaged


def _compute_solve_rate_ecdf(
    fidelities: Sequence[float],
    thresholds: Sequence[float] = SOLVE_THRESHOLDS,
) -> dict[str, dict[str, Any]]:
    """Compute empirical solve-rate proportion and 95% Wilson CIs across fidelity thresholds."""
    n = len(fidelities)
    if n == 0:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for tau in thresholds:
        cnt = sum(1 for f in fidelities if float(f) >= tau)
        lo, hi = wilson_score_interval(cnt, n, confidence=0.95)
        out[f"ge_{tau}"] = {
            "threshold": float(tau),
            "count": cnt,
            "n": n,
            "rate": float(cnt / n),
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "wilson_ci95": [lo, hi],
        }
    return out


def aggregate_qiskit_medians(
    qiskit_records: Sequence[dict[str, Any]],
    metric: str = "tvd",
) -> dict[tuple[str, str, int], float]:
    """Aggregate seeded Qiskit baseline records by per-(target, topology, optimization_level) median."""
    grouped: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for qrec in qiskit_records:
        if metric not in qrec or qrec[metric] is None:
            continue
        key = (
            str(qrec["target"]),
            str(qrec["topology"]),
            int(qrec["optimization_level"]),
        )
        grouped[key].append(float(qrec[metric]))
    return {k: float(np.median(vals)) for k, vals in grouped.items()}


def _build_descriptive_by_stratum(
    records: list[dict[str, Any]],
    seed: int,
    n_boot: int,
) -> list[dict[str, Any]]:
    active_metrics = _available_metrics(records, METRICS)
    grouped: dict[tuple[int, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (
            int(rec["num_qubits"]),
            str(rec["target"]),
            str(rec["method"]),
            str(rec["topology"]),
        )
        grouped[key].append(rec)

    results: list[dict[str, Any]] = []
    for key in sorted(grouped.keys(), key=lambda k: (k[0], k[1], k[3], _method_sort_key(k[2]))):
        num_qubits, target, method, topology = key
        recs = grouped[key]
        metrics_stats: dict[str, dict[str, float]] = {}
        for metric in active_metrics:
            vals = [float(r[metric]) for r in recs]
            metrics_stats[metric] = compute_descriptive_stats(vals, seed=seed, n_boot=n_boot)
        results.append(
            {
                "num_qubits": num_qubits,
                "target": target,
                "method": method,
                "topology": topology,
                "n": len(recs),
                "metrics": metrics_stats,
            }
        )
    return results


def _deduplicate_noiseless_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate Stage 7 records to unique evolutionary runs keyed by (num_qubits, target, method, seed)."""
    active_noiseless = _available_metrics(records, NOISELESS_METRICS)
    grouped: dict[tuple[int, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (
            int(rec.get("num_qubits", 4)),
            str(rec["target"]),
            str(rec["method"]),
            int(rec["seed"]),
        )
        grouped[key].append(rec)

    unique_records: list[dict[str, Any]] = []
    for key in sorted(grouped.keys(), key=lambda k: (k[0], k[1], _method_sort_key(k[2]), k[3])):
        group_recs = sorted(
            grouped[key],
            key=lambda r: (0 if str(r.get("topology", "")).startswith("line_") else 1, str(r.get("topology", ""))),
        )
        canonical = group_recs[0]
        for other in group_recs[1:]:
            for metric in active_noiseless:
                val_a = float(canonical[metric])
                val_b = float(other[metric])
                if not math.isclose(val_a, val_b, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(
                        f"Inconsistent noiseless metric '{metric}' for run {key}: "
                        f"{val_a} ({canonical.get('topology')}) vs {val_b} ({other.get('topology')})"
                    )
        unique_records.append(canonical)
    return unique_records


def _build_descriptive_by_group(
    records: list[dict[str, Any]],
    group_fields: tuple[str, ...],
    seed: int,
    n_boot: int,
    unique_records: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    active_metrics = _available_metrics(records, METRICS)
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = tuple(_record_field_value(rec, f) for f in group_fields)
        grouped[key].append(rec)

    dedup_noiseless = "topology" not in group_fields and "topology_family" not in group_fields
    grouped_unique: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    if dedup_noiseless:
        u_recs = unique_records if unique_records is not None else _deduplicate_noiseless_records(records)
        for rec in u_recs:
            key = tuple(_record_field_value(rec, f) for f in group_fields)
            grouped_unique[key].append(rec)

    def _sort_key(k: tuple[Any, ...]) -> tuple[Any, ...]:
        out: list[Any] = []
        for field, val in zip(group_fields, k):
            if field == "method":
                out.append(_method_sort_key(str(val)))
            else:
                out.append(val)
        return tuple(out)

    results: list[dict[str, Any]] = []
    for key in sorted(grouped.keys(), key=_sort_key):
        recs = grouped[key]
        u_group_recs = grouped_unique[key] if dedup_noiseless else recs
        entry: dict[str, Any] = {field: val for field, val in zip(group_fields, key)}
        entry["n"] = len(recs)
        entry["n_unique_runs"] = len(u_group_recs)
        entry["n_noisy_evaluations"] = len(recs)
        metrics_stats: dict[str, dict[str, float]] = {}
        for metric in active_metrics:
            source_recs = u_group_recs if (dedup_noiseless and metric in NOISELESS_METRICS) else recs
            metrics_stats[metric] = compute_descriptive_stats(
                [float(r[metric]) for r in source_recs],
                seed=seed,
                n_boot=n_boot,
            )
        entry["metrics"] = metrics_stats
        if "ideal_fidelity" in active_metrics:
            entry["solve_rate_ecdf"] = _compute_solve_rate_ecdf([float(r["ideal_fidelity"]) for r in u_group_recs])
        results.append(entry)
    return results


def _build_paired_comparisons(
    records: list[dict[str, Any]],
    group_fields: tuple[str, ...],
    align_fields: tuple[str, ...],
    unique_records: list[dict[str, Any]] | None = None,
    apply_holm: bool = True,
    method_pairs: Sequence[tuple[str, str]] = PAIRED_METHOD_COMPARISONS,
) -> list[dict[str, Any]]:
    """Compute paired comparisons aligned strictly by align_fields (including seed)."""
    active_metrics = _available_metrics(records, METRICS)
    has_topology_grouping = "topology" in group_fields or "topology_family" in group_fields

    if not has_topology_grouping:
        u_recs = unique_records if unique_records is not None else _deduplicate_noiseless_records(records)
        avg_recs = _average_records_across_topologies(
            records,
            key_fields=("num_qubits", "target", "method", "seed"),
            avg_metrics=TOPOLOGY_METRICS,
        )
        run_align_fields = tuple(f for f in align_fields if f not in ("topology", "topology_family"))

        grouped_noiseless: dict[tuple[Any, ...], dict[str, dict[tuple[Any, ...], dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for rec in u_recs:
            group_key = tuple(_record_field_value(rec, f) for f in group_fields)
            align_key = tuple(_record_field_value(rec, f) for f in run_align_fields)
            grouped_noiseless[group_key][str(rec["method"])][align_key] = rec

        grouped_topo: dict[tuple[Any, ...], dict[str, dict[tuple[Any, ...], dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for rec in avg_recs:
            group_key = tuple(_record_field_value(rec, f) for f in group_fields)
            align_key = tuple(_record_field_value(rec, f) for f in run_align_fields)
            grouped_topo[group_key][str(rec["method"])][align_key] = rec
        topo_agg_label = "within_run_mean"
    else:
        grouped_topo = defaultdict(lambda: defaultdict(dict))
        for rec in records:
            group_key = tuple(_record_field_value(rec, f) for f in group_fields)
            align_key = tuple(_record_field_value(rec, f) for f in align_fields)
            grouped_topo[group_key][str(rec["method"])][align_key] = rec
        grouped_noiseless = grouped_topo
        topo_agg_label = "per_topology"

    rows: list[dict[str, Any]] = []
    for group_key in sorted(grouped_topo.keys()):
        for method_a, method_b in method_pairs:
            for metric in active_metrics:
                source_grouped = grouped_noiseless if metric in NOISELESS_METRICS else grouped_topo
                method_map = source_grouped[group_key]
                if method_a not in method_map or method_b not in method_map:
                    continue
                shared_keys = sorted(set(method_map[method_a].keys()) & set(method_map[method_b].keys()))
                if not shared_keys:
                    continue
                x = [float(method_map[method_a][k][metric]) for k in shared_keys]
                y = [float(method_map[method_b][k][metric]) for k in shared_keys]
                comp = compare_paired_methods(x, y, alternative="two-sided")
                row: dict[str, Any] = {field: val for field, val in zip(group_fields, group_key)}
                row.update(
                    {
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": metric,
                        "n_pairs": comp["n"],
                        "n_zero": comp["n_zero"],
                        "n_nonzero": comp["n_nonzero"],
                        "zero_method": comp["zero_method"],
                        "topology_aggregation": topo_agg_label,
                        "median_a": comp["median_x"],
                        "median_b": comp["median_y"],
                        "median_diff": comp["median_diff"],
                        "hodges_lehmann": comp["hodges_lehmann"],
                        "wilcoxon_statistic": comp["wilcoxon_statistic"],
                        "p_raw": comp["wilcoxon_p_value"],
                        "pratt_p_raw": comp["pratt_p_value"],
                        "p_holm": comp["wilcoxon_p_value"],
                        "rank_biserial_r": comp["rank_biserial_r"],
                        "mannwhitney_u": comp["mannwhitney_u"],
                        "mannwhitney_p_raw": comp["mannwhitney_p_value"],
                        "mannwhitney_p_holm": comp["mannwhitney_p_value"],
                        "cliffs_delta": comp["cliffs_delta"],
                        "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
                    }
                )
                rows.append(row)

    if apply_holm:
        _apply_holm_to_rows(rows, group_keys=(*group_fields, "metric"))
    return rows


def _build_qiskit_opt3_comparisons(
    records: list[dict[str, Any]],
    qiskit_records: list[dict[str, Any]],
    group_fields: tuple[str, ...],
    apply_holm: bool = True,
) -> list[dict[str, Any]]:
    """Compare each stochastic method against Qiskit transpile(opt_level=3)."""
    opt3_qrecs = [q for q in qiskit_records if int(q["optimization_level"]) == 3]
    if not opt3_qrecs or not records:
        return []

    qiskit_seeded: dict[tuple[int, str, str, int], dict[str, Any]] = {}
    for qrec in opt3_qrecs:
        if "seed" in qrec and qrec["seed"] is not None:
            qkey = (
                int(qrec["num_qubits"]),
                str(qrec["target"]),
                str(qrec["topology"]),
                int(qrec["seed"]),
            )
            qiskit_seeded[qkey] = qrec

    has_seed_matches = any(
        (int(r["num_qubits"]), str(r["target"]), str(r["topology"]), int(r["seed"])) in qiskit_seeded
        for r in records
    )
    pairing_mode = "seed_matched" if has_seed_matches else "legacy_single_seed_fallback"

    has_topology_grouping = "topology" in group_fields or "topology_family" in group_fields
    q_metric_keys = tuple(sorted(set(QISKIT_METRIC_MAP.values())))

    qk_lookup_seeded: dict[tuple[Any, ...], dict[str, Any]] = {}
    qk_lookup_legacy: dict[tuple[Any, ...], dict[str, Any]] = {}

    if not has_topology_grouping:
        ea_source = _average_records_across_topologies(
            records,
            key_fields=("num_qubits", "target", "method", "seed"),
            avg_metrics=TOPOLOGY_METRICS,
        )
        if has_seed_matches:
            qk_avg = _average_records_across_topologies(
                opt3_qrecs,
                key_fields=("num_qubits", "target", "seed"),
                avg_metrics=q_metric_keys,
            )
            qk_lookup_seeded = {
                (int(q["num_qubits"]), str(q["target"]), int(q["seed"])): q for q in qk_avg
            }
        else:
            qk_avg_legacy = _average_records_across_topologies(
                opt3_qrecs,
                key_fields=("num_qubits", "target"),
                avg_metrics=q_metric_keys,
            )
            qk_lookup_legacy = {
                (int(q["num_qubits"]), str(q["target"])): q for q in qk_avg_legacy
            }
        topo_agg_label = "within_run_mean"
    else:
        ea_source = list(records)
        if has_seed_matches:
            qk_lookup_seeded = {
                (int(q["num_qubits"]), str(q["target"]), str(q["topology"]), int(q["seed"])): q
                for q in opt3_qrecs
                if "seed" in q and q["seed"] is not None
            }
        else:
            grouped_legacy: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
            for q in opt3_qrecs:
                grouped_legacy[(int(q["num_qubits"]), str(q["target"]), str(q["topology"]))].append(q)
            for lkey, grp in grouped_legacy.items():
                agg = dict(grp[0])
                for qm in q_metric_keys:
                    if all(qm in r and r[qm] is not None for r in grp):
                        agg[qm] = float(np.median([float(r[qm]) for r in grp]))
                qk_lookup_legacy[lkey] = agg
        topo_agg_label = "per_topology"

    grouped: dict[tuple[Any, ...], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in ea_source:
        group_key = tuple(_record_field_value(rec, f) for f in group_fields)
        grouped[group_key][str(rec["method"])].append(rec)

    rows: list[dict[str, Any]] = []
    for group_key in sorted(grouped.keys()):
        method_map = grouped[group_key]
        for method in sorted(method_map.keys(), key=_method_sort_key):
            recs = sorted(
                method_map[method],
                key=lambda r: (int(r["num_qubits"]), str(r["target"]), str(r["topology"]), int(r["seed"])),
            )
            matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for r in recs:
                if not has_topology_grouping:
                    if has_seed_matches:
                        q_rec = qk_lookup_seeded.get((int(r["num_qubits"]), str(r["target"]), int(r["seed"])))
                    else:
                        q_rec = qk_lookup_legacy.get((int(r["num_qubits"]), str(r["target"])))
                else:
                    if has_seed_matches:
                        q_rec = qk_lookup_seeded.get(
                            (int(r["num_qubits"]), str(r["target"]), str(r["topology"]), int(r["seed"]))
                        )
                    else:
                        q_rec = qk_lookup_legacy.get(
                            (int(r["num_qubits"]), str(r["target"]), str(r["topology"]))
                        )
                if q_rec is not None:
                    matched.append((r, q_rec))
            if not matched:
                continue

            for metric, q_metric in QISKIT_METRIC_MAP.items():
                if not all(metric in r and r[metric] is not None for r, _ in matched):
                    continue
                if not all(q_metric in q and q[q_metric] is not None for _, q in matched):
                    continue
                x = [float(r[metric]) for r, _ in matched]
                y = [float(q[q_metric]) for _, q in matched]
                comp = compare_paired_methods(x, y, alternative="two-sided")
                row: dict[str, Any] = {field: val for field, val in zip(group_fields, group_key)}
                row.update(
                    {
                        "method_a": method,
                        "method_b": "Qiskit_opt3",
                        "metric": metric,
                        "qiskit_metric": q_metric,
                        "n_pairs": comp["n"],
                        "n_zero": comp["n_zero"],
                        "n_nonzero": comp["n_nonzero"],
                        "zero_method": comp["zero_method"],
                        "topology_aggregation": topo_agg_label,
                        "qiskit_pairing_mode": pairing_mode,
                        "median_a": comp["median_x"],
                        "median_b": comp["median_y"],
                        "median_diff": comp["median_diff"],
                        "hodges_lehmann": comp["hodges_lehmann"],
                        "wilcoxon_statistic": comp["wilcoxon_statistic"],
                        "p_raw": comp["wilcoxon_p_value"],
                        "pratt_p_raw": comp["pratt_p_value"],
                        "p_holm": comp["wilcoxon_p_value"],
                        "rank_biserial_r": comp["rank_biserial_r"],
                        "mannwhitney_u": comp["mannwhitney_u"],
                        "mannwhitney_p_raw": comp["mannwhitney_p_value"],
                        "mannwhitney_p_holm": comp["mannwhitney_p_value"],
                        "cliffs_delta": comp["cliffs_delta"],
                        "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
                    }
                )
                rows.append(row)

    if apply_holm:
        _apply_holm_to_rows(rows, group_keys=(*group_fields, "metric"))
    return rows


def _build_topology_comparisons(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare linear (line_n) vs ring (ring_n) topologies paired by (num_qubits, target, seed)."""
    active_topo_metrics = _available_metrics(records, TOPOLOGY_METRICS)
    grouped: dict[tuple[int, str], dict[str, dict[tuple[str, int], dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for rec in records:
        nq = int(rec["num_qubits"])
        method = str(rec["method"])
        topo = str(rec["topology"])
        topo_kind = "line" if topo.startswith("line_") else "ring"
        align_key = (str(rec["target"]), int(rec["seed"]))
        grouped[(nq, method)][topo_kind][align_key] = rec

    rows: list[dict[str, Any]] = []
    for nq, method in sorted(grouped.keys(), key=lambda k: (k[0], _method_sort_key(k[1]))):
        line_map = grouped[(nq, method)].get("line", {})
        ring_map = grouped[(nq, method)].get("ring", {})
        shared_keys = sorted(set(line_map.keys()) & set(ring_map.keys()))
        if not shared_keys:
            continue
        for metric in active_topo_metrics:
            x = [float(line_map[k][metric]) for k in shared_keys]
            y = [float(ring_map[k][metric]) for k in shared_keys]
            comp = compare_paired_methods(x, y, alternative="two-sided")
            row: dict[str, Any] = {
                "num_qubits": nq,
                "method": method,
                "topology_a": f"line_{nq}",
                "topology_b": f"ring_{nq}",
                "metric": metric,
                "n_pairs": comp["n"],
                "n_zero": comp["n_zero"],
                "n_nonzero": comp["n_nonzero"],
                "zero_method": comp["zero_method"],
                "median_line": comp["median_x"],
                "median_ring": comp["median_y"],
                "median_diff": comp["median_diff"],
                "hodges_lehmann": comp["hodges_lehmann"],
                "wilcoxon_statistic": comp["wilcoxon_statistic"],
                "p_raw": comp["wilcoxon_p_value"],
                "pratt_p_raw": comp["pratt_p_value"],
                "p_holm": comp["wilcoxon_p_value"],
                "rank_biserial_r": comp["rank_biserial_r"],
                "mannwhitney_u": comp["mannwhitney_u"],
                "mannwhitney_p_raw": comp["mannwhitney_p_value"],
                "mannwhitney_p_holm": comp["mannwhitney_p_value"],
                "cliffs_delta": comp["cliffs_delta"],
                "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
            }
            if metric in ("tvd", "tvd_exact"):
                row["median_delta_tvd"] = comp["median_diff"]
            rows.append(row)

    _apply_holm_to_rows(rows, group_keys=("num_qubits", "metric"))
    return rows


def _build_failure_modes(unique_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize empirical failure modes (GHZ parity trapping & solve-rate ECDFs) with Wilson 95% CIs."""
    ghz_trapping: list[dict[str, Any]] = []
    grouped_ghz: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    grouped_method: dict[str, list[float]] = defaultdict(list)
    grouped_scale_method: dict[tuple[int, str], list[float]] = defaultdict(list)

    for rec in unique_records:
        fid_val = float(rec["ideal_fidelity"])
        m_name = str(rec["method"])
        nq = int(rec["num_qubits"])
        grouped_method[m_name].append(fid_val)
        grouped_scale_method[(nq, m_name)].append(fid_val)
        if str(rec["target"]).startswith("GHZ-"):
            grouped_ghz[(nq, str(rec["target"]), m_name)].append(rec)

    for (nq, target, method), recs in sorted(
        grouped_ghz.items(), key=lambda item: (item[0][0], item[0][1], _method_sort_key(item[0][2]))
    ):
        fids = [float(r["ideal_fidelity"]) for r in recs]
        n_runs = len(fids)
        trapped_05 = sum(1 for f in fids if abs(f - 0.5) <= 0.01)
        near_optimal = sum(1 for f in fids if f >= 0.99)
        trapped_lo, trapped_hi = wilson_score_interval(trapped_05, n_runs, confidence=0.95)
        solved_lo, solved_hi = wilson_score_interval(near_optimal, n_runs, confidence=0.95)
        ghz_trapping.append(
            {
                "num_qubits": nq,
                "target": target,
                "method": method,
                "n_runs": n_runs,
                "trapped_at_0_5_count": trapped_05,
                "trapped_at_0_5_rate": float(trapped_05 / n_runs),
                "trapped_at_0_5_wilson_ci95_low": trapped_lo,
                "trapped_at_0_5_wilson_ci95_high": trapped_hi,
                "trapped_at_0_5_wilson_ci95": [trapped_lo, trapped_hi],
                "near_optimal_ge_0_99_count": near_optimal,
                "near_optimal_ge_0_99_rate": float(near_optimal / n_runs),
                "near_optimal_ge_0_99_wilson_ci95_low": solved_lo,
                "near_optimal_ge_0_99_wilson_ci95_high": solved_hi,
                "near_optimal_ge_0_99_wilson_ci95": [solved_lo, solved_hi],
                "solve_rate_ecdf": _compute_solve_rate_ecdf(fids),
                "median_fidelity": float(np.median(fids)),
            }
        )

    solve_ecdf_global = [
        {"method": m, "n_runs": len(vals), "ecdf": _compute_solve_rate_ecdf(vals)}
        for m, vals in sorted(grouped_method.items(), key=lambda kv: _method_sort_key(kv[0]))
    ]
    solve_ecdf_by_scale = [
        {"num_qubits": nq, "method": m, "n_runs": len(vals), "ecdf": _compute_solve_rate_ecdf(vals)}
        for (nq, m), vals in sorted(grouped_scale_method.items(), key=lambda kv: (kv[0][0], _method_sort_key(kv[0][1])))
    ]

    return {
        "ghz_parity_trapping": ghz_trapping,
        "solve_rate_ecdf_global": solve_ecdf_global,
        "solve_rate_ecdf_by_scale": solve_ecdf_by_scale,
    }


def _resolve_factorial_cell(rec: dict[str, Any]) -> tuple[int, str] | None:
    method = str(rec.get("method", ""))
    mapping: dict[str, tuple[int, str]] = {
        "Fact_P100_XoverOn": (100, "On"),
        "Fact_P100_XoverOff": (100, "Off"),
        "Fact_P10_XoverOn": (10, "On"),
        "Fact_P10_XoverOff": (10, "Off"),
        "MutationOnlyGA_P100": (100, "Off"),
        "MuPlusLambdaES_P10": (10, "Off"),
    }
    if method in mapping:
        return mapping[method]
    pop = rec.get("population_size")
    xover = rec.get("crossover")
    if pop in (10, 100) and str(xover) in ("On", "Off"):
        return (int(pop), str(xover))
    return None


def compute_factorial_2x2_effects(
    factorial_records: Sequence[dict[str, Any]],
    metric: str = "ideal_fidelity",
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute paired 2x2 factorial main effects (crossover, population) and interaction with Wilcoxon & CIs."""
    if not factorial_records:
        return {"metric": metric, "n_blocks": 0, "cells": [], "contrasts": []}

    is_noiseless = metric in NOISELESS_METRICS
    cell_block_vals: dict[tuple[int, str], dict[tuple[int, str, int], list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    cell_block_fids: dict[tuple[int, str], dict[tuple[int, str, int], list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for rec in factorial_records:
        cell = _resolve_factorial_cell(rec)
        if cell is None or metric not in rec or rec[metric] is None:
            continue
        bkey = (int(rec.get("num_qubits", 4)), str(rec["target"]), int(rec["seed"]))
        cell_block_vals[cell][bkey].append(float(rec[metric]))
        if "ideal_fidelity" in rec and rec["ideal_fidelity"] is not None:
            cell_block_fids[cell][bkey].append(float(rec["ideal_fidelity"]))

    required_cells: tuple[tuple[int, str], ...] = ((100, "On"), (100, "Off"), (10, "On"), (10, "Off"))
    if any(c not in cell_block_vals for c in required_cells):
        return {"metric": metric, "n_blocks": 0, "cells": [], "contrasts": []}

    common_blocks = sorted(
        set(cell_block_vals[(100, "On")].keys())
        & set(cell_block_vals[(100, "Off")].keys())
        & set(cell_block_vals[(10, "On")].keys())
        & set(cell_block_vals[(10, "Off")].keys())
    )
    if not common_blocks:
        return {"metric": metric, "n_blocks": 0, "cells": [], "contrasts": []}

    def _agg(vals: list[float]) -> float:
        return float(vals[0]) if is_noiseless else float(np.mean(vals))

    y_100_on = np.array([_agg(cell_block_vals[(100, "On")][b]) for b in common_blocks], dtype=np.float64)
    y_100_off = np.array([_agg(cell_block_vals[(100, "Off")][b]) for b in common_blocks], dtype=np.float64)
    y_10_on = np.array([_agg(cell_block_vals[(10, "On")][b]) for b in common_blocks], dtype=np.float64)
    y_10_off = np.array([_agg(cell_block_vals[(10, "Off")][b]) for b in common_blocks], dtype=np.float64)
    strata = [b[1] for b in common_blocks]

    cell_Method_names: dict[tuple[int, str], str] = {
        (100, "On"): "Fact_P100_XoverOn",
        (100, "Off"): "Fact_P100_XoverOff",
        (10, "On"): "Fact_P10_XoverOn",
        (10, "Off"): "Fact_P10_XoverOff",
    }
    cell_arrays: dict[tuple[int, str], npt.NDArray[np.float64]] = {
        (100, "On"): y_100_on,
        (100, "Off"): y_100_off,
        (10, "On"): y_10_on,
        (10, "Off"): y_10_off,
    }

    has_fids = all(len(cell_block_fids[c]) == len(common_blocks) for c in required_cells)
    ghz_indices = [idx for idx, b in enumerate(common_blocks) if b[1].startswith("GHZ")]
    fid_arrays: dict[tuple[int, str], npt.NDArray[np.float64]] = {}
    if has_fids:
        for c in required_cells:
            fid_arrays[c] = np.array([float(cell_block_fids[c][b][0]) for b in common_blocks], dtype=np.float64)

    cells_summary: list[dict[str, Any]] = []
    for c in required_cells:
        arr_c = cell_arrays[c]
        cell_entry: dict[str, Any] = {
            "method": cell_Method_names[c],
            "population_size": c[0],
            "crossover": c[1],
            "n_blocks": len(common_blocks),
            "stats": compute_descriptive_stats(arr_c.tolist(), seed=seed, n_boot=n_boot),
        }
        if has_fids:
            f_arr = fid_arrays[c]
            solved_cnt = int(np.sum(f_arr >= 0.99))
            s_lo, s_hi = wilson_score_interval(solved_cnt, len(common_blocks), confidence=0.95)
            cell_entry["solve_ge_0_99"] = {
                "count": solved_cnt,
                "n": len(common_blocks),
                "rate": float(solved_cnt / len(common_blocks)),
                "wilson_ci95": [s_lo, s_hi],
            }
            cell_entry["solve_rate_ecdf"] = _compute_solve_rate_ecdf(f_arr.tolist())
            if ghz_indices:
                ghz_f = f_arr[ghz_indices]
                trap_cnt = int(np.sum(np.abs(ghz_f - 0.5) <= 0.01))
                t_lo, t_hi = wilson_score_interval(trap_cnt, len(ghz_indices), confidence=0.95)
                ghz_sol_cnt = int(np.sum(ghz_f >= 0.99))
                gs_lo, gs_hi = wilson_score_interval(ghz_sol_cnt, len(ghz_indices), confidence=0.95)
                cell_entry["ghz_trapped_at_0_5"] = {
                    "count": trap_cnt,
                    "n": len(ghz_indices),
                    "rate": float(trap_cnt / len(ghz_indices)),
                    "wilson_ci95": [t_lo, t_hi],
                }
                cell_entry["ghz_solve_ge_0_99"] = {
                    "count": ghz_sol_cnt,
                    "n": len(ghz_indices),
                    "rate": float(ghz_sol_cnt / len(ghz_indices)),
                    "wilson_ci95": [gs_lo, gs_hi],
                }
        cells_summary.append(cell_entry)

    d_xover_100 = y_100_off - y_100_on
    d_xover_10 = y_10_off - y_10_on
    m_xover = 0.5 * (d_xover_100 + d_xover_10)
    m_pop = 0.5 * ((y_10_on - y_100_on) + (y_10_off - y_100_off))
    inter = 0.5 * (d_xover_10 - d_xover_100)
    joint_shift = y_10_off - y_100_on

    contrast_specs: list[tuple[str, str, npt.NDArray[np.float64]]] = [
        ("simple_xover_at_P100", "Y(100, Off) - Y(100, On)", d_xover_100),
        ("simple_xover_at_P10", "Y(10, Off) - Y(10, On)", d_xover_10),
        ("main_effect_disabling_xover", "0.5 * [(Y(100,Off)-Y(100,On)) + (Y(10,Off)-Y(10,On))]", m_xover),
        ("main_effect_pop_100_to_10", "0.5 * [(Y(10,On)-Y(100,On)) + (Y(10,Off)-Y(100,Off))]", m_pop),
        ("interaction_xover_by_pop", "0.5 * [(Y(10,Off)-Y(10,On)) - (Y(100,Off)-Y(100,On))]", inter),
    ]

    zeros = [0.0] * len(common_blocks)
    contrasts_out: list[dict[str, Any]] = []
    for cname, formula, vec in contrast_specs:
        desc = compute_descriptive_stats(vec.tolist(), seed=seed, n_boot=n_boot)
        comp = compare_paired_methods(vec.tolist(), zeros, alternative="two-sided")
        perm = stratified_paired_permutation_test(vec.tolist(), zeros, strata=strata, n_perm=10000, seed=seed)
        contrasts_out.append({
            "contrast": cname,
            "formula": formula,
            "metric": metric,
            "n_blocks": len(common_blocks),
            "median": desc["median"],
            "iqr": desc["iqr"],
            "q25": desc["q25"],
            "q75": desc["q75"],
            "mean": desc["mean"],
            "std": desc["std"],
            "ci95_low": desc["ci95_low"],
            "ci95_high": desc["ci95_high"],
            "hodges_lehmann": hodges_lehmann_pseudomedian(vec.tolist()),
            "n_zero": comp["n_zero"],
            "n_nonzero": comp["n_nonzero"],
            "zero_method": comp["zero_method"],
            "wilcoxon_statistic": comp["wilcoxon_statistic"],
            "p_raw": comp["wilcoxon_p_value"],
            "pratt_p_raw": comp["pratt_p_value"],
            "p_holm": comp["wilcoxon_p_value"],
            "p_perm": perm["p_perm"],
            "t_obs_stratum_median": perm["t_obs_median"],
            "cluster_wilcoxon_p_value": perm["cluster_wilcoxon_p_value"],
            "rank_biserial_r": comp["rank_biserial_r"],
        })

    _apply_holm_to_rows(contrasts_out, group_keys=("metric",))

    joint_desc = compute_descriptive_stats(joint_shift.tolist(), seed=seed, n_boot=n_boot)
    joint_comp = compare_paired_methods(joint_shift.tolist(), zeros, alternative="two-sided")
    joint_perm = stratified_paired_permutation_test(joint_shift.tolist(), zeros, strata=strata, n_perm=10000, seed=seed)

    solve_rate_differences: dict[str, float] = {}
    if has_fids:
        s100_on = float(np.mean(fid_arrays[(100, "On")] >= 0.99))
        s100_off = float(np.mean(fid_arrays[(100, "Off")] >= 0.99))
        s10_on = float(np.mean(fid_arrays[(10, "On")] >= 0.99))
        s10_off = float(np.mean(fid_arrays[(10, "Off")] >= 0.99))
        solve_rate_differences = {
            "simple_xover_at_P100": float(s100_off - s100_on),
            "simple_xover_at_P10": float(s10_off - s10_on),
            "main_effect_disabling_xover": float(0.5 * ((s100_off - s100_on) + (s10_off - s10_on))),
            "main_effect_pop_100_to_10": float(0.5 * ((s10_on - s100_on) + (s10_off - s100_off))),
            "interaction_xover_by_pop": float(0.5 * ((s10_off - s10_on) - (s100_off - s100_on))),
            "joint_P100On_to_P10Off": float(s10_off - s100_on),
        }

    return {
        "metric": metric,
        "n_blocks": len(common_blocks),
        "n_targets": len(set(strata)),
        "cells": cells_summary,
        "contrasts": contrasts_out,
        "total_joint_shift_P100On_to_P10Off": {
            "formula": "Y(10, Off) - Y(100, On) == M_xover + M_P + Interaction",
            "median": joint_desc["median"],
            "iqr": joint_desc["iqr"],
            "ci95_low": joint_desc["ci95_low"],
            "ci95_high": joint_desc["ci95_high"],
            "hodges_lehmann": hodges_lehmann_pseudomedian(joint_shift.tolist()),
            "p_raw": joint_comp["wilcoxon_p_value"],
            "p_perm": joint_perm["p_perm"],
            "rank_biserial_r": joint_comp["rank_biserial_r"],
        },
        "solve_rate_differences_ge_0_99": solve_rate_differences,
    }


def summarize_dereplicated_deterministic_baselines(
    canon_records: Sequence[dict[str, Any]],
    qiskit_records: Sequence[dict[str, Any]],
    sparse_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """De-replicate deterministic synthesis baselines to 1 point estimate per (target, topology) at opt_level=3.

    Eliminates the pseudo-replicated n=93 seed-pooled Wilcoxon test between deterministic circuits,
    reporting exact target-level deterministic dominance across N=7 structured targets (14 target-topology
    pairs) and all N=10 targets for Sparse_GleinigHoefler and Approx_SparseQSP.
    """
    def _agg_det(
        recs: Sequence[dict[str, Any]],
        method_filter: str | None = None,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            if int(r.get("optimization_level", 3)) != 3:
                continue
            if method_filter is not None and str(r.get("method", "")) != method_filter:
                continue
            topo_fam = _topology_family(str(r["topology"]))
            grouped[(str(r["target"]), topo_fam)].append(r)

        out: dict[tuple[str, str], dict[str, Any]] = {}
        for (target, topo_fam), items in sorted(grouped.items()):
            nq = int(items[0]["num_qubits"])
            routed_cx_vals = [
                float(it["routed_cx_count"]) if it.get("routed_cx_count") is not None else float(it.get("cx_count", 0.0))
                for it in items
            ]
            logical_cx_vals = [
                float(it["logical_cx_count"])
                if it.get("logical_cx_count") is not None
                else float(it.get("logical_cx", it.get("cx_count", 0.0)))
                for it in items
            ]
            entry: dict[str, Any] = {
                "num_qubits": nq,
                "target": target,
                "topology_family": topo_fam,
                "routed_cx_count": float(np.median(routed_cx_vals)),
                "logical_cx_count": float(np.median(logical_cx_vals)),
            }
            for m_key in ("ideal_fidelity", "logical_depth", "physical_depth", "swap_count", "noisy_fidelity", "tvd", "tvd_exact"):
                vals = [float(it[m_key]) for it in items if it.get(m_key) is not None]
                if vals:
                    entry[m_key] = float(np.median(vals))
            if items[0].get("support_k") is not None:
                entry["support_k"] = int(items[0]["support_k"])
            if items[0].get("full_support_k") is not None:
                entry["full_support_k"] = int(items[0]["full_support_k"])
            out[(target, topo_fam)] = entry
        return out

    canon_map = _agg_det(canon_records, method_filter=None)
    qiskit_map = _agg_det(qiskit_records, method_filter=None)
    sparse_gh_map = _agg_det(sparse_records, method_filter="Sparse_GleinigHoefler")
    approx_map = _agg_det(sparse_records, method_filter="Approx_SparseQSP")

    structured_targets = sorted(
        {t for (t, _) in canon_map},
        key=lambda t: (int(next(v["num_qubits"] for (tg, _), v in canon_map.items() if tg == t)), t),
    )
    all_targets = sorted(
        {t for (t, _) in qiskit_map} | {t for (t, _) in sparse_gh_map} | set(structured_targets),
        key=lambda t: (
            int(
                next(
                    (
                        m[(t, tf)]["num_qubits"]
                        for m in (qiskit_map, sparse_gh_map, canon_map)
                        for tf in ("line_n", "ring_n")
                        if (t, tf) in m
                    ),
                    4,
                )
            ),
            t,
        ),
    )

    def _dominance_block(
        map_a: dict[tuple[str, str], dict[str, Any]],
        map_b: dict[tuple[str, str], dict[str, Any]],
        targets_seq: Sequence[str],
        topologies_seq: Sequence[str],
        label_a: str,
        label_b: str,
    ) -> dict[str, Any]:
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for t in targets_seq:
            for tf in topologies_seq:
                if (t, tf) in map_a and (t, tf) in map_b:
                    pairs.append((map_a[(t, tf)], map_b[(t, tf)]))
        n_p = len(pairs)
        if n_p == 0:
            return {"method_a": label_a, "method_b": label_b, "n_targets": 0, "n_circuit_pairs": 0}

        d_nfid = [float(a["noisy_fidelity"] - b["noisy_fidelity"]) for a, b in pairs if "noisy_fidelity" in a and "noisy_fidelity" in b]
        d_tvd = [float(a["tvd"] - b["tvd"]) for a, b in pairs if "tvd" in a and "tvd" in b]
        d_tvd_ex = [float(a["tvd_exact"] - b["tvd_exact"]) for a, b in pairs if "tvd_exact" in a and "tvd_exact" in b]
        d_cx = [float(a["routed_cx_count"] - b["routed_cx_count"]) for a, b in pairs]

        n_t = len({a["target"] for a, _ in pairs})
        return {
            "method_a": label_a,
            "method_b": label_b,
            "n_targets": n_t,
            "n_circuit_pairs": n_p,
            "noisy_fidelity_wins": sum(1 for v in d_nfid if v > 1e-12),
            "noisy_fidelity_ties": sum(1 for v in d_nfid if abs(v) <= 1e-12),
            "tvd_wins": sum(1 for v in d_tvd if v < -1e-12),
            "tvd_exact_wins": sum(1 for v in d_tvd_ex if v < -1e-12),
            "routed_cx_strict_wins": sum(1 for v in d_cx if v < -1e-12),
            "routed_cx_noninferior_count": sum(1 for v in d_cx if v <= 1e-12),
            "median_delta_noisy_fidelity": float(np.median(d_nfid)) if d_nfid else 0.0,
            "iqr_delta_noisy_fidelity": float(np.percentile(d_nfid, 75) - np.percentile(d_nfid, 25)) if d_nfid else 0.0,
            "min_delta_noisy_fidelity": float(np.min(d_nfid)) if d_nfid else 0.0,
            "max_delta_noisy_fidelity": float(np.max(d_nfid)) if d_nfid else 0.0,
            "median_delta_tvd": float(np.median(d_tvd)) if d_tvd else 0.0,
            "iqr_delta_tvd": float(np.percentile(d_tvd, 75) - np.percentile(d_tvd, 25)) if d_tvd else 0.0,
            "median_delta_tvd_exact": float(np.median(d_tvd_ex)) if d_tvd_ex else 0.0,
            "median_delta_routed_cx": float(np.median(d_cx)) if d_cx else 0.0,
            "iqr_delta_routed_cx": float(np.percentile(d_cx, 75) - np.percentile(d_cx, 25)) if d_cx else 0.0,
        }

    by_topology: dict[str, Any] = {}
    for tf in ("line_n", "ring_n"):
        by_topology[tf] = {
            "n_targets": len(structured_targets),
            "structured_targets": structured_targets,
            "canon_vs_qiskit": _dominance_block(
                canon_map, qiskit_map, structured_targets, (tf,), "Analytic_Canonical", "Qiskit_opt3"
            ),
            "sparse_vs_qiskit_structured": _dominance_block(
                sparse_gh_map, qiskit_map, structured_targets, (tf,), "Sparse_GleinigHoefler", "Qiskit_opt3"
            ),
            "sparse_vs_canon_structured": _dominance_block(
                sparse_gh_map, canon_map, structured_targets, (tf,), "Sparse_GleinigHoefler", "Analytic_Canonical"
            ),
            "sparse_vs_qiskit_all_targets": _dominance_block(
                sparse_gh_map, qiskit_map, all_targets, (tf,), "Sparse_GleinigHoefler", "Qiskit_opt3"
            ),
            "approx_vs_qiskit_all_targets": _dominance_block(
                approx_map, qiskit_map, all_targets, (tf,), "Approx_SparseQSP", "Qiskit_opt3"
            ),
        }

    per_target_rows: list[dict[str, Any]] = []
    for t in all_targets:
        for tf in ("line_n", "ring_n"):
            row: dict[str, Any] = {"target": t, "topology_family": tf}
            for label, mp in (
                ("Analytic_Canonical", canon_map),
                ("Sparse_GleinigHoefler", sparse_gh_map),
                ("Approx_SparseQSP", approx_map),
                ("Qiskit_opt3", qiskit_map),
            ):
                if (t, tf) in mp:
                    row["num_qubits"] = mp[(t, tf)]["num_qubits"]
                    row[label] = mp[(t, tf)]
            if len(row) > 2:
                per_target_rows.append(row)

    return {
        "methodology_note": (
            "De-replicated to 1 deterministic point estimate (SABRE/shot seed median) per (target, topology) "
            "at optimization_level=3; zero seed-pooled pseudo-replicated Wilcoxon p-values are emitted."
        ),
        "n_structured_targets": len(structured_targets),
        "n_structured_circuit_pairs": len(structured_targets) * 2,
        "n_all_targets": len(all_targets),
        "structured_targets": structured_targets,
        "all_targets": all_targets,
        "pooled_14_pairs_canon_vs_qiskit": _dominance_block(
            canon_map, qiskit_map, structured_targets, ("line_n", "ring_n"), "Analytic_Canonical", "Qiskit_opt3"
        ),
        "pooled_14_pairs_sparse_vs_qiskit_structured": _dominance_block(
            sparse_gh_map, qiskit_map, structured_targets, ("line_n", "ring_n"), "Sparse_GleinigHoefler", "Qiskit_opt3"
        ),
        "pooled_20_pairs_sparse_vs_qiskit_all": _dominance_block(
            sparse_gh_map, qiskit_map, all_targets, ("line_n", "ring_n"), "Sparse_GleinigHoefler", "Qiskit_opt3"
        ),
        "pooled_20_pairs_approx_vs_qiskit_all": _dominance_block(
            approx_map, qiskit_map, all_targets, ("line_n", "ring_n"), "Approx_SparseQSP", "Qiskit_opt3"
        ),
        "by_topology": by_topology,
        "per_target_topology_table": per_target_rows,
    }


def _spearman_with_boot_ci(
    x: Sequence[float],
    y: Sequence[float],
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, float]:
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    n = int(arr_x.size)
    if n < 3 or np.allclose(arr_x, arr_x[0]) or np.allclose(arr_y, arr_y[0]):
        return {"n": float(n), "rho": 0.0, "p_value": 1.0, "ci95_low": 0.0, "ci95_high": 0.0}

    sp = stats.spearmanr(arr_x, arr_y)
    rho = float(sp.statistic)
    p_val = float(sp.pvalue)

    rng = np.random.default_rng(seed)
    b_count = min(n_boot, 2000)
    idx = rng.integers(0, n, size=(b_count, n))
    rx = stats.rankdata(arr_x[idx], axis=1)
    ry = stats.rankdata(arr_y[idx], axis=1)
    rx_c = rx - np.mean(rx, axis=1, keepdims=True)
    ry_c = ry - np.mean(ry, axis=1, keepdims=True)
    denom = np.sqrt(np.sum(rx_c * rx_c, axis=1) * np.sum(ry_c * ry_c, axis=1))
    valid = denom > 1e-15
    if np.any(valid):
        boot_rhos = np.sum(rx_c[valid] * ry_c[valid], axis=1) / denom[valid]
        ci_lo = float(np.percentile(boot_rhos, 2.5))
        ci_hi = float(np.percentile(boot_rhos, 97.5))
    else:
        ci_lo, ci_hi = rho, rho

    return {
        "n": float(n),
        "rho": rho,
        "p_value": p_val,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
    }


def compute_rq3_compactness_correlations(
    records: Sequence[dict[str, Any]],
    rq3_shared_noise_payload: dict[str, Any],
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute RQ3 compactness-vs.-noisy-performance Spearman correlations & shared-noise ring vs. line controls."""
    def _corr_suite(sub_recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not sub_recs:
            return {}
        rcx = [float(r["routed_cx_count"]) for r in sub_recs if r.get("routed_cx_count") is not None]
        pdepth = [float(r["physical_depth"]) for r in sub_recs if r.get("physical_depth") is not None]
        swaps = [float(r["swap_count"]) for r in sub_recs if r.get("swap_count") is not None]
        nfid = [float(r["noisy_fidelity"]) for r in sub_recs if r.get("noisy_fidelity") is not None]
        tvd = [float(r["tvd"]) for r in sub_recs if r.get("tvd") is not None]
        out_c: dict[str, Any] = {}
        if len(rcx) == len(nfid) and len(rcx) >= 3:
            out_c["routed_cx_vs_noisy_fidelity"] = _spearman_with_boot_ci(rcx, nfid, seed=seed, n_boot=n_boot)
        if len(rcx) == len(tvd) and len(rcx) >= 3:
            out_c["routed_cx_vs_tvd"] = _spearman_with_boot_ci(rcx, tvd, seed=seed, n_boot=n_boot)
        if len(pdepth) == len(nfid) and len(pdepth) >= 3:
            out_c["physical_depth_vs_noisy_fidelity"] = _spearman_with_boot_ci(pdepth, nfid, seed=seed, n_boot=n_boot)
        if len(swaps) == len(nfid) and len(swaps) >= 3:
            out_c["swap_count_vs_noisy_fidelity"] = _spearman_with_boot_ci(swaps, nfid, seed=seed, n_boot=n_boot)
        if all(r.get("ideal_fidelity") is not None and r.get("noisy_fidelity") is not None and r.get("routed_cx_count") is not None for r in sub_recs):
            fid_drop = [float(r["ideal_fidelity"]) - float(r["noisy_fidelity"]) for r in sub_recs]
            out_c["routed_cx_vs_fidelity_loss"] = _spearman_with_boot_ci(rcx, fid_drop, seed=seed, n_boot=n_boot)
        if all(r.get("tvd_exact") is not None and r.get("routed_cx_count") is not None for r in sub_recs):
            tvd_ex = [float(r["tvd_exact"]) for r in sub_recs]
            out_c["routed_cx_vs_tvd_exact"] = _spearman_with_boot_ci(rcx, tvd_ex, seed=seed, n_boot=n_boot)
        return out_c

    solved_95 = [r for r in records if float(r.get("ideal_fidelity", 0.0)) >= 0.95]
    solved_99 = [r for r in records if float(r.get("ideal_fidelity", 0.0)) >= 0.99]
    rq3_recs = list(rq3_shared_noise_payload.get("records", []))
    rq3_solved_95 = [r for r in rq3_recs if float(r.get("ideal_fidelity", 0.0)) >= 0.95]

    spearman_correlations: dict[str, Any] = {
        "all_records": _corr_suite(records),
        "high_ideal_fidelity_ge_0_95": _corr_suite(solved_95),
        "near_optimal_ideal_fidelity_ge_0_99": _corr_suite(solved_99),
        "shared_noise_panel_all": _corr_suite(rq3_recs),
        "shared_noise_panel_ideal_ge_0_95": _corr_suite(rq3_solved_95),
        "by_scale": {
            str(nq): _corr_suite([r for r in records if int(r.get("num_qubits", 0)) == nq])
            for nq in sorted({int(r["num_qubits"]) for r in records if "num_qubits" in r})
        },
    }

    # Exact vs 32,768-shot TVD agreement (#7 m12)
    tvd_shot_vs_exact: dict[str, Any] = {}
    both_tvd = [r for r in records if r.get("tvd") is not None and r.get("tvd_exact") is not None]
    if both_tvd:
        shot_arr = np.array([float(r["tvd"]) for r in both_tvd], dtype=np.float64)
        ex_arr = np.array([float(r["tvd_exact"]) for r in both_tvd], dtype=np.float64)
        abs_err = np.abs(shot_arr - ex_arr)
        signed_err = shot_arr - ex_arr
        tvd_shot_vs_exact = {
            "n": len(both_tvd),
            "median_abs_diff": float(np.median(abs_err)),
            "iqr_abs_diff": float(np.percentile(abs_err, 75) - np.percentile(abs_err, 25)),
            "p95_abs_diff": float(np.percentile(abs_err, 95)),
            "max_abs_diff": float(np.max(abs_err)),
            "median_signed_diff_shot_minus_exact": float(np.median(signed_err)),
            "spearman_rho": float(stats.spearmanr(shot_arr, ex_arr).statistic) if len(both_tvd) >= 3 else 1.0,
        }

    # De-replicate 5-seed shared-noise paired_deltas by (method, target, circuit_seed)
    paired_deltas = list(rq3_shared_noise_payload.get("paired_deltas", []))
    by_method_circuit: dict[str, dict[tuple[str, int], list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for pd_rec in paired_deltas:
        m_name = str(pd_rec["method"])
        ckey = (str(pd_rec["target"]), int(pd_rec["circuit_seed"]))
        by_method_circuit[m_name][ckey].append(pd_rec)

    shared_noise_by_method: dict[str, Any] = {}
    holm_nfid_rows: list[dict[str, Any]] = []
    holm_tvd_rows: list[dict[str, Any]] = []

    for m_name in sorted(by_method_circuit.keys(), key=_method_sort_key):
        circuit_map = by_method_circuit[m_name]
        ckeys = sorted(circuit_map.keys())
        d_nfid_vec = [
            float(np.mean([float(it["delta_noisy_fidelity_ring_minus_line"]) for it in circuit_map[ck]]))
            for ck in ckeys
        ]
        d_tvd_vec = [
            float(np.mean([float(it["delta_tvd_ring_minus_line"]) for it in circuit_map[ck]]))
            for ck in ckeys
        ]
        d_swap_vec = [
            float(np.mean([float(it["delta_swap_ring_minus_line"]) for it in circuit_map[ck]]))
            for ck in ckeys
        ]
        d_cx_vec = [
            float(np.mean([float(it["delta_routed_cx_ring_minus_line"]) for it in circuit_map[ck]]))
            for ck in ckeys
        ]
        zeros = [0.0] * len(ckeys)
        comp_nf = compare_paired_methods(d_nfid_vec, zeros)
        comp_tv = compare_paired_methods(d_tvd_vec, zeros)
        tost_nf = tost_paired_wilcoxon(d_nfid_vec, zeros, margin=0.02, seed=seed, n_boot=n_boot)
        tost_tv = tost_paired_wilcoxon(d_tvd_vec, zeros, margin=0.02, seed=seed, n_boot=n_boot)

        entry = {
            "method": m_name,
            "n_unique_circuits": len(ckeys),
            "n_raw_calibration_pairs": sum(len(circuit_map[ck]) for ck in ckeys),
            "delta_noisy_fidelity_ring_minus_line": {
                "stats": compute_descriptive_stats(d_nfid_vec, seed=seed, n_boot=n_boot),
                "hodges_lehmann": comp_nf["hodges_lehmann"],
                "n_zero": comp_nf["n_zero"],
                "n_nonzero": comp_nf["n_nonzero"],
                "p_raw": comp_nf["wilcoxon_p_value"],
                "rank_biserial_r": comp_nf["rank_biserial_r"],
                "tost_margin_0_02": tost_nf,
            },
            "delta_tvd_ring_minus_line": {
                "stats": compute_descriptive_stats(d_tvd_vec, seed=seed, n_boot=n_boot),
                "hodges_lehmann": comp_tv["hodges_lehmann"],
                "n_zero": comp_tv["n_zero"],
                "n_nonzero": comp_tv["n_nonzero"],
                "p_raw": comp_tv["wilcoxon_p_value"],
                "rank_biserial_r": comp_tv["rank_biserial_r"],
                "tost_margin_0_02": tost_tv,
            },
            "median_delta_swap_ring_minus_line": float(np.median(d_swap_vec)),
            "mean_delta_swap_ring_minus_line": float(np.mean(d_swap_vec)),
            "median_delta_routed_cx_ring_minus_line": float(np.median(d_cx_vec)),
        }
        shared_noise_by_method[m_name] = entry
        holm_nfid_rows.append({"method": m_name, "metric": "noisy_fidelity", "p_raw": comp_nf["wilcoxon_p_value"]})
        holm_tvd_rows.append({"method": m_name, "metric": "tvd", "p_raw": comp_tv["wilcoxon_p_value"]})

    if holm_nfid_rows:
        _apply_holm_to_rows(holm_nfid_rows, group_keys=("metric",))
        for r in holm_nfid_rows:
            shared_noise_by_method[r["method"]]["delta_noisy_fidelity_ring_minus_line"]["p_holm"] = r["p_holm"]
            shared_noise_by_method[r["method"]]["delta_noisy_fidelity_ring_minus_line"]["p_fdr_bh"] = r["p_fdr_bh"]
    if holm_tvd_rows:
        _apply_holm_to_rows(holm_tvd_rows, group_keys=("metric",))
        for r in holm_tvd_rows:
            shared_noise_by_method[r["method"]]["delta_tvd_ring_minus_line"]["p_holm"] = r["p_holm"]
            shared_noise_by_method[r["method"]]["delta_tvd_ring_minus_line"]["p_fdr_bh"] = r["p_fdr_bh"]

    # Also compute unpaired/paired Cliff's delta between ring_n and line_n per method on rq3_recs
    if rq3_recs:
        by_m_topo: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in rq3_recs:
            by_m_topo[(str(r["method"]), _topology_family(str(r["topology"])))].append(r)
        for m_name, entry in shared_noise_by_method.items():
            line_r = by_m_topo.get((m_name, "line_n"), [])
            ring_r = by_m_topo.get((m_name, "ring_n"), [])
            if line_r and ring_r:
                cd_nf = cliffs_delta([float(x["noisy_fidelity"]) for x in ring_r], [float(x["noisy_fidelity"]) for x in line_r])
                cd_tv = cliffs_delta([float(x["tvd"]) for x in ring_r], [float(x["tvd"]) for x in line_r])
                entry["delta_noisy_fidelity_ring_minus_line"]["cliffs_delta"] = cd_nf
                entry["delta_noisy_fidelity_ring_minus_line"]["cliffs_magnitude"] = cliffs_delta_magnitude(cd_nf)
                entry["delta_tvd_ring_minus_line"]["cliffs_delta"] = cd_tv
                entry["delta_tvd_ring_minus_line"]["cliffs_magnitude"] = cliffs_delta_magnitude(cd_tv)

    return {
        "metadata": rq3_shared_noise_payload.get("metadata", {}),
        "spearman_correlations": spearman_correlations,
        "tvd_shot_vs_exact_agreement": tvd_shot_vs_exact,
        "shared_noise_by_method": shared_noise_by_method,
    }


def _resolve_config_paths_without_statevector(raw: dict[str, Any]) -> list[Path]:
    """Resolve phase _config.json paths deterministically without simulating target statevectors."""
    if "explicit_config_paths" in raw and isinstance(raw["explicit_config_paths"], list):
        return [Path(str(p)) for p in raw["explicit_config_paths"]]

    phases_raw = raw.get("phases", [])
    if phases_raw and all(isinstance(p, dict) and p.get("result_filepath") for p in phases_raw):
        resolved: list[Path] = []
        for p in phases_raw:
            rf = Path(str(p["result_filepath"]))
            full_rf = rf if rf.is_absolute() else PROJECT_ROOT / rf
            resolved.append(Path(str(full_rf).replace("_results.json", "_config.json")))
        if all(Path(str(cp).replace("_config.json", "_results.json")).exists() for cp in resolved):
            return resolved

    from experiment.config import ExperimentConfig
    from experiment.test_loader import PROJECT_PATH, TARGET_DIR, TestConfigLoader

    phases = [TestConfigLoader._build_phase(p, parent_cfg=raw) for p in phases_raw]
    if "seed_target" not in raw and "filename_target_circuit" in raw:
        target_filepath = str((PROJECT_PATH / str(raw["filename_target_circuit"])).with_suffix(""))
    else:
        target_filepath = str(TARGET_DIR / f"target_seed_{raw.get('seed_target', 0)}")

    kwargs: dict[str, Any] = {
        "seed": raw.get("seed", 42),
        "max_depth": raw["max_depth"],
        "min_depth": raw["min_depth"],
        "target_depth": raw.get("target_depth", 20),
        "target_statevector_data": [],
        "filename_target_circuit": target_filepath,
        "phases": phases,
        "resume_from_checkpoint": bool(raw.get("resume_from_checkpoint", True)),
    }
    for opt_key in (
        "allowed_gates",
        "num_qubits",
        "elitism_size",
        "population_size",
        "tournament_size",
        "sharing_radius",
        "alpha",
        "c_factor",
        "optimizer_type",
        "max_evaluations",
        "coupling_map_type",
        "backend_seed",
        "results_subdir",
        "max_allowed_cx",
        "fixed_angle_sigma",
        "memetic_phase_a_fraction",
        "cobyla_rhobeg",
        "hea_layers",
    ):
        if opt_key in raw:
            kwargs[opt_key] = raw[opt_key]

    exp_cfg = ExperimentConfig(**kwargs)
    return [Path(p) for p in exp_cfg.config_file_path]


def compute_runtime_table_all_methods(suite_dirs: Sequence[Path]) -> list[dict[str, Any]]:
    """Aggregate wall-clock phase_duration_seconds (median [IQR] s, by-scale medians, and CPU-h) across all suites."""
    grouped_runs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for suite_dir in suite_dirs:
        if not suite_dir.exists():
            continue
        for json_path in sorted(suite_dir.rglob("*.json")):
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            meta = raw.get("metadata", {})
            raw_method = str(meta.get("method", raw.get("optimizer_type", "unknown")))
            nq = int(meta.get("num_qubits", raw.get("num_qubits", 4)))
            budget = int(meta.get("budget", raw.get("max_evaluations", 0) or 0))

            rel_parent = (
                json_path.parent.relative_to(suite_dir).as_posix()
                if json_path.parent != suite_dir
                else ""
            )
            suite_label = f"{suite_dir.name}/{rel_parent}" if rel_parent else suite_dir.name
            method_key = "HeldOut_Tuning_Grid" if json_path.parent.name == "tuning" else raw_method

            try:
                cfg_paths = _resolve_config_paths_without_statevector(raw)
            except (KeyError, ValueError, TypeError) as exc:
                LOGGER.debug("Skipping non-experiment JSON %s: %s", json_path, exc)
                continue
            if not cfg_paths:
                continue

            total_dur = 0.0
            total_evals = 0
            phase_durs: list[float] = []
            complete = True
            for cp in cfg_paths:
                res_p = Path(str(cp).replace("_config.json", "_results.json"))
                if not res_p.exists():
                    complete = False
                    break
                res_data = json.loads(res_p.read_text(encoding="utf-8"))
                summ = res_data.get("summary", {})
                dur = float(summ.get("phase_duration_seconds", 0.0) or 0.0)
                evs = int(summ.get("total_fitness_evaluations", 0) or 0)
                total_dur += dur
                total_evals += evs
                phase_durs.append(dur)

            if not complete:
                continue

            grouped_runs[(suite_label, method_key)].append({
                "num_qubits": nq,
                "budget": budget,
                "duration_seconds": total_dur,
                "total_evaluations": total_evals,
                "num_phases": len(phase_durs),
                "phase_durations": phase_durs,
            })

    suite_order = {
        "Etapa7_QSP_Benchmark": 0,
        "Etapa7_RQ2_Controls": 1,
        "Etapa7_RQ2_Factorial": 2,
        "Etapa7_Regime_Sweep/small_p_and_tuned": 3,
        "Etapa7_Regime_Sweep/budget_horizon": 4,
        "Etapa7_Regime_Sweep/tuning": 5,
        "Etapa7_P1_Memetic": 6,
        "Etapa7_Operator_Diagnostics": 7,
        "Etapa7_P1_Haar": 8,
    }

    rows: list[dict[str, Any]] = []
    for (suite_label, method_name), items in sorted(
        grouped_runs.items(),
        key=lambda kv: (suite_order.get(kv[0][0], 99), kv[0][0], _method_sort_key(kv[0][1])),
    ):
        durs = np.array([float(it["duration_seconds"]) for it in items], dtype=np.float64)
        evals = np.array([float(it["total_evaluations"]) for it in items], dtype=np.float64)
        q25 = float(np.percentile(durs, 25))
        q75 = float(np.percentile(durs, 75))
        total_cpu_s = float(np.sum(durs))
        ms_per_eval = [
            1000.0 * float(it["duration_seconds"]) / float(it["total_evaluations"])
            for it in items
            if float(it["total_evaluations"]) > 0
        ]

        by_scale: dict[str, dict[str, float]] = {}
        for nq in sorted({int(it["num_qubits"]) for it in items}):
            sub_d = np.array([float(it["duration_seconds"]) for it in items if int(it["num_qubits"]) == nq], dtype=np.float64)
            sq25 = float(np.percentile(sub_d, 25))
            sq75 = float(np.percentile(sub_d, 75))
            by_scale[f"{nq}q"] = {
                "n_runs": float(sub_d.size),
                "median_seconds": float(np.median(sub_d)),
                "iqr_seconds": float(sq75 - sq25),
                "cpu_hours": float(np.sum(sub_d) / 3600.0),
            }

        rows.append({
            "suite": suite_label,
            "method": method_name,
            "display_name": METHOD_LATEX_LABELS.get(method_name, method_name),
            "n_runs": len(items),
            "num_phases": int(items[0]["num_phases"]),
            "median_seconds": float(np.median(durs)),
            "iqr_seconds": float(q75 - q25),
            "q25_seconds": q25,
            "q75_seconds": q75,
            "mean_seconds": float(np.mean(durs)),
            "std_seconds": float(np.std(durs, ddof=1)) if durs.size > 1 else 0.0,
            "median_evaluations": float(np.median(evals)),
            "median_ms_per_eval": float(np.median(ms_per_eval)) if ms_per_eval else 0.0,
            "total_cpu_seconds": total_cpu_s,
            "total_cpu_hours": float(total_cpu_s / 3600.0),
            "by_scale": by_scale,
        })

    return rows


def _build_stages_1_to_6_summary(
    stages_audit: dict[str, Any],
    seed: int,
    n_boot: int,
) -> list[dict[str, Any]]:
    stages_dict = stages_audit.get("stages", {})
    summary: list[dict[str, Any]] = []
    for stage_name, stage_data in stages_dict.items():
        runs = stage_data.get("runs", [])
        fids = [float(r["final_best_fidelity"]) for r in runs if "final_best_fidelity" in r]
        depths = [float(r["final_best_depth"]) for r in runs if "final_best_depth" in r]
        evals = [float(r["total_evaluations"]) for r in runs if "total_evaluations" in r]
        targets = list(stage_data.get("targets", []))
        summary.append(
            {
                "stage": stage_name,
                "num_configs": int(stage_data.get("num_configs", len(runs))),
                "num_runs": len(runs),
                "num_targets": len(targets),
                "targets": targets,
                "min_evaluations": int(min(evals)) if evals else 0,
                "median_evaluations": float(np.median(evals)) if evals else 0.0,
                "max_evaluations": int(max(evals)) if evals else 0,
                "stopping_reasons": stage_data.get("stopping_reasons", {}),
                "fidelity": compute_descriptive_stats(fids, seed=seed, n_boot=n_boot) if fids else {},
                "depth": compute_descriptive_stats(depths, seed=seed, n_boot=n_boot) if depths else {},
                "total_evaluations": compute_descriptive_stats(evals, seed=seed, n_boot=n_boot) if evals else {},
            }
        )
    return summary


def _compare_unpaired_mannwhitney(
    x: Sequence[float],
    y: Sequence[float],
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Run two-sided Mann-Whitney U test and Cliff's delta for independent (unpaired) samples."""
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must be non-empty")
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    mw_method = "exact" if (arr_x.size + arr_y.size) <= 16 else "auto"
    mw_res = stats.mannwhitneyu(arr_x, arr_y, alternative=alternative, method=mw_method)
    delta = cliffs_delta(x, y)
    med_x = float(np.median(arr_x))
    med_y = float(np.median(arr_y))
    return {
        "n_a": int(arr_x.size),
        "n_b": int(arr_y.size),
        "median_a": med_x,
        "median_b": med_y,
        "median_diff": float(med_x - med_y),
        "mannwhitney_u": float(mw_res.statistic),
        "p_raw": float(mw_res.pvalue),
        "p_holm": float(mw_res.pvalue),
        "cliffs_delta": delta,
        "cliffs_magnitude": cliffs_delta_magnitude(delta),
    }


def _extract_stage1_survivor_selection(run: dict[str, Any]) -> str | None:
    """Resolve Stage 1 survivor selection from explicit P0.4 audit fields or legacy path tokens."""
    direct = run.get("first_phase_survivor_selection")
    if direct:
        return str(direct).strip().upper()
    phases = run.get("phase_summaries") or []
    if phases:
        p0 = phases[0]
        if p0.get("survivor_selection"):
            return str(p0["survivor_selection"]).strip().upper()
        fp = str(p0.get("result_filepath", ""))
        for part in fp.split("/"):
            if part.startswith("pha=0_"):
                tokens = part.split("_")
                if len(tokens) >= 5:
                    code = tokens[4].lower()
                    code_map = {"ns": "NSGA2", "to": "TOURNAMENT", "ro": "ROULETTE"}
                    if code in code_map:
                        return code_map[code]
    return None


def _extract_stage2_fitness_evaluator(run: dict[str, Any]) -> str | None:
    """Resolve Stage 2 fitness evaluator from explicit P0.4 audit fields or phase_summaries."""
    direct = run.get("final_phase_fitness_evaluator")
    if direct:
        return str(direct).strip().upper()
    phases = run.get("phase_summaries") or []
    if phases and phases[-1].get("fitness_evaluator"):
        return str(phases[-1]["fitness_evaluator"]).strip().upper()
    return None


def _build_stages_1_to_6_mannwhitney(stages_audit: dict[str, Any]) -> dict[str, Any]:
    """Compute exploratory Stage 1-6 Mann-Whitney U tests with Holm-Bonferroni correction & Cliff's delta."""
    stages_dict: dict[str, Any] = stages_audit.get("stages", {})
    stage_items = list(stages_dict.items())
    stage_metrics = ("final_best_fidelity", "final_best_depth")

    sequential_rows: list[dict[str, Any]] = []
    for idx in range(len(stage_items) - 1):
        name_a, data_a = stage_items[idx]
        name_b, data_b = stage_items[idx + 1]
        runs_a = data_a.get("runs", [])
        runs_b = data_b.get("runs", [])
        for metric in stage_metrics:
            vals_a = [float(r[metric]) for r in runs_a if metric in r]
            vals_b = [float(r[metric]) for r in runs_b if metric in r]
            if not vals_a or not vals_b:
                continue
            comp = _compare_unpaired_mannwhitney(vals_a, vals_b)
            sequential_rows.append(
                {
                    "transition": f"Stage {idx + 1} vs Stage {idx + 2}",
                    "stage_a": name_a,
                    "stage_b": name_b,
                    "metric": metric,
                    **comp,
                }
            )
    _apply_holm_to_rows(sequential_rows, group_keys=("metric",))

    s3_s4_sensitivity: list[dict[str, Any]] = []
    shared_targets_s3_s4: list[str] = []
    if len(stage_items) >= 4:
        name_s3, data_s3 = stage_items[2]
        name_s4, data_s4 = stage_items[3]
        runs_s3 = data_s3.get("runs", [])
        runs_s4 = data_s4.get("runs", [])
        targets_s3 = {str(r["target"]) for r in runs_s3 if "target" in r}
        targets_s4 = {str(r["target"]) for r in runs_s4 if "target" in r}
        shared_targets_s3_s4 = sorted(targets_s3 & targets_s4)
        if shared_targets_s3_s4:
            filt_s3 = [r for r in runs_s3 if str(r.get("target", "")) in shared_targets_s3_s4]
            filt_s4 = [r for r in runs_s4 if str(r.get("target", "")) in shared_targets_s3_s4]
            for metric in stage_metrics:
                vals_a = [float(r[metric]) for r in filt_s3 if metric in r]
                vals_b = [float(r[metric]) for r in filt_s4 if metric in r]
                if not vals_a or not vals_b:
                    continue
                comp = _compare_unpaired_mannwhitney(vals_a, vals_b)
                s3_s4_sensitivity.append(
                    {
                        "transition": "Stage 3 vs Stage 4 (shared targets)",
                        "stage_a": name_s3,
                        "stage_b": name_s4,
                        "shared_targets": shared_targets_s3_s4,
                        "metric": metric,
                        **comp,
                    }
                )
            _apply_holm_to_rows(s3_s4_sensitivity, group_keys=("metric",))

    stage1_rows: list[dict[str, Any]] = []
    if len(stage_items) >= 1:
        s1_runs = stage_items[0][1].get("runs", [])
        by_surv: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in s1_runs:
            surv = _extract_stage1_survivor_selection(r)
            if surv is not None:
                by_surv[surv].append(r)
        s1_pairs = (
            ("NSGA2", "TOURNAMENT"),
            ("NSGA2", "ROULETTE"),
            ("TOURNAMENT", "ROULETTE"),
        )
        for grp_a, grp_b in s1_pairs:
            if grp_a not in by_surv or grp_b not in by_surv:
                continue
            for metric in stage_metrics:
                vals_a = [float(r[metric]) for r in by_surv[grp_a] if metric in r]
                vals_b = [float(r[metric]) for r in by_surv[grp_b] if metric in r]
                if not vals_a or not vals_b:
                    continue
                comp = _compare_unpaired_mannwhitney(vals_a, vals_b)
                stage1_rows.append(
                    {
                        "group_a": grp_a,
                        "group_b": grp_b,
                        "metric": metric,
                        **comp,
                    }
                )
        _apply_holm_to_rows(stage1_rows, group_keys=("metric",))

    stage2_rows: list[dict[str, Any]] = []
    stage2_power_floor: dict[str, Any] = {}
    if len(stage_items) >= 2:
        s2_runs = stage_items[1][1].get("runs", [])
        by_eval: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in s2_runs:
            ev = _extract_stage2_fitness_evaluator(r)
            if ev is not None:
                by_eval[ev].append(r)
        s2_pairs = (
            ("DEFAULT", "WEIGHTED"),
            ("DEFAULT", "CNOT_PENALTY"),
            ("WEIGHTED", "CNOT_PENALTY"),
        )
        for grp_a, grp_b in s2_pairs:
            if grp_a not in by_eval or grp_b not in by_eval:
                continue
            for metric in stage_metrics:
                vals_a = [float(r[metric]) for r in by_eval[grp_a] if metric in r]
                vals_b = [float(r[metric]) for r in by_eval[grp_b] if metric in r]
                if not vals_a or not vals_b:
                    continue
                comp = _compare_unpaired_mannwhitney(vals_a, vals_b)
                stage2_rows.append(
                    {
                        "group_a": grp_a,
                        "group_b": grp_b,
                        "metric": metric,
                        **comp,
                    }
                )
        _apply_holm_to_rows(stage2_rows, group_keys=("metric",))

        group_sizes = [len(by_eval[k]) for k in ("DEFAULT", "WEIGHTED", "CNOT_PENALTY") if k in by_eval]
        if len(group_sizes) >= 2:
            n1 = group_sizes[0]
            n2 = group_sizes[1]
            m_s2 = len({(r["group_a"], r["group_b"]) for r in stage2_rows}) or 3
            min_p_raw = 2.0 / math.comb(n1 + n2, n1)
            min_p_holm = min(1.0, m_s2 * min_p_raw)
            stage2_power_floor = {
                "n_per_group": group_sizes,
                "num_comparisons": m_s2,
                "min_attainable_p_raw": float(min_p_raw),
                "min_attainable_p_holm": float(min_p_holm),
                "cannot_reach_alpha_005_after_holm": bool(min_p_holm >= 0.05),
                "power_note": (
                    f"At n1={n1}, n2={n2}, the minimum mathematically attainable two-sided "
                    f"Mann-Whitney p_raw is 2/C({n1 + n2},{n1}) = {min_p_raw:.4f}, imposing "
                    f"a structural Holm floor p_holm >= {m_s2} * {min_p_raw:.4f} = {min_p_holm:.4f} "
                    f"even under complete separation (|delta| = 1.0)."
                ),
            }

    return {
        "sequential_transitions": sequential_rows,
        "stage3_to_stage4_shared_targets_sensitivity": s3_s4_sensitivity,
        "stage3_to_stage4_shared_targets": shared_targets_s3_s4,
        "within_stage1_survivor_selection": stage1_rows,
        "within_stage2_fitness_evaluators": stage2_rows,
        "stage2_power_floor": stage2_power_floor,
    }


def _write_csv_summary(
    descriptive_by_stratum: list[dict[str, Any]],
    csv_path: Path,
) -> None:
    fieldnames = [
        "num_qubits",
        "target",
        "method",
        "topology",
        "metric",
        "n",
        "mean",
        "std",
        "median",
        "iqr",
        "q25",
        "q75",
        "min",
        "max",
        "ci95_low",
        "ci95_high",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for stratum in descriptive_by_stratum:
            for metric in METRICS:
                if metric not in stratum["metrics"]:
                    continue
                stats_row = stratum["metrics"][metric]
                writer.writerow(
                    {
                        "num_qubits": stratum["num_qubits"],
                        "target": stratum["target"],
                        "method": stratum["method"],
                        "topology": stratum["topology"],
                        "metric": metric,
                        **stats_row,
                    }
                )


def _escape_latex(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _fmt_unsigned(val: float, decimals: int = 3) -> str:
    threshold = 0.5 * (10.0 ** (-decimals))
    clean = 0.0 if abs(val) < threshold else val
    return f"{clean:.{decimals}f}"


def _fmt_signed(val: float, decimals: int = 4) -> str:
    """Format signed deltas while ensuring |val| < 0.5 * 10^(-decimals) renders as unsigned 0.0000."""
    threshold = 0.5 * (10.0 ** (-decimals))
    if abs(val) < threshold:
        return f"{0.0:.{decimals}f}"
    return f"{val:+.{decimals}f}"


def _fmt_med_iqr(stats_dict: dict[str, float], decimals: int = 3) -> str:
    med = _fmt_unsigned(float(stats_dict["median"]), decimals)
    iqr = _fmt_unsigned(float(stats_dict["iqr"]), decimals)
    return f"{med} [{iqr}]"


def _fmt_p(p_val: float) -> str:
    if p_val < 1e-4:
        return "$<10^{-4}$"
    if p_val < 0.001:
        return f"{p_val:.4f}"
    return f"{p_val:.3f}"


def _fmt_method(method: str) -> str:
    return METHOD_LATEX_LABELS.get(method, _escape_latex(method))


def _generate_latex_tables(summary: dict[str, Any]) -> str:
    """Render Springer Nature (sn-jnl.cls) LaTeX tables using exclusively \\toprule, \\midrule, \\botrule."""
    lines: list[str] = [
        "% Auto-generated by src/gaes4qco/statistical_analysis.py",
        "% Springer Nature sn-jnl.cls table conventions: \\toprule, \\midrule, \\botrule only.",
        "",
    ]

    # Table 1: Stages 1-6 Ablation Audit
    lines.extend(
        [
            "% =============================================================================",
            "% Table 1: Stages 1-6 Historical Ablation Audit (4-qubit benchmark suite)",
            "% =============================================================================",
            "\\begin{table}[h]",
            "\\caption{Summary of the six-stage ablation audit (Stages 1--6) on 4-qubit target circuits, reporting run counts, target counts, evaluation ranges, and median [IQR] final ideal fidelity and logical depth.}\\label{tab:stages_1_to_6}",
            "\\footnotesize",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lccccc}",
            "\\toprule",
            "Stage & Runs ($n$) & Targets & Evaluations (Min--Max) & Ideal Fidelity $\\uparrow$ & Logical Depth $\\downarrow$ \\\\",
            "\\midrule",
        ]
    )
    for idx, st in enumerate(summary["stages_1_to_6_summary"], start=1):
        stage_label = f"Stage {idx}"
        fid_str = _fmt_med_iqr(st["fidelity"], 4) if st["fidelity"] else "--"
        depth_str = _fmt_med_iqr(st["depth"], 1) if st["depth"] else "--"
        ev_min = int(st.get("min_evaluations", 0))
        ev_max = int(st.get("max_evaluations", 0))
        if ev_max > 0:
            eval_str = f"{ev_min:,}--{ev_max:,}" if ev_min != ev_max else f"{ev_min:,}"
        else:
            eval_str = "--"
        n_runs = int(st.get("num_runs", st.get("num_configs", 0)))
        lines.append(
            f"{stage_label} & {n_runs} & {st['num_targets']} & {eval_str} & {fid_str} & {depth_str} \\\\"
        )
    lines.extend(["\\botrule", "\\end{tabular*}", "\\end{table}", ""])

    # Table 2: Multi-Scale Descriptive Summary (4, 5, 6 qubits)
    scale_rows = summary["descriptive_by_scale"]
    has_noisy_fid = bool(scale_rows) and all("noisy_fidelity" in r["metrics"] for r in scale_rows)
    if has_noisy_fid:
        col_spec = "clcccccc"
        header_cols = (
            "Qubits & Method & Ideal Fid.\\ $\\uparrow$ & Noisy Fid.\\ $\\uparrow$ & Noisy TVD $\\downarrow$ & "
            "Log.\\ Depth $\\downarrow$ & Routed CX $\\downarrow$ & SWAPs $\\downarrow$ \\\\"
        )
    else:
        col_spec = "clccccc"
        header_cols = (
            "Qubits & Method & Ideal Fid.\\ $\\uparrow$ & Noisy TVD $\\downarrow$ & "
            "Log.\\ Depth $\\downarrow$ & Routed CX $\\downarrow$ & SWAPs $\\downarrow$ \\\\"
        )

    lines.extend(
        [
            "% =============================================================================",
            "% Table 2: Multi-Scale Performance Across 4, 5, and 6 Qubits",
            "% =============================================================================",
            "\\begin{table}[h]",
            "\\caption{Multi-scale descriptive performance across 4-, 5-, and 6-qubit benchmarks (median [IQR]). Topology-invariant noiseless metrics are computed over $n = 132$ unique runs per method ($60/36/36$ at $4/5/6$ qubits); topology-dependent noisy metrics are pooled across $\\mathrm{line}_n$ and $\\mathrm{ring}_n$ ($n = 264$ evaluations per method).}\\label{tab:multiscale_summary}",
            "\\footnotesize",
            f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep\\fill}}{col_spec}}}",
            "\\toprule",
            header_cols,
            "\\midrule",
        ]
    )
    prev_q: int | None = None
    for row in scale_rows:
        nq = int(row["num_qubits"])
        if prev_q is not None and nq != prev_q:
            lines.append("\\midrule")
        prev_q = nq
        m = row["metrics"]
        if has_noisy_fid:
            lines.append(
                f"{nq} & {_fmt_method(str(row['method']))} & "
                f"{_fmt_med_iqr(m['ideal_fidelity'], 3)} & "
                f"{_fmt_med_iqr(m['noisy_fidelity'], 3)} & "
                f"{_fmt_med_iqr(m['tvd'], 3)} & "
                f"{_fmt_med_iqr(m['logical_depth'], 1)} & "
                f"{_fmt_med_iqr(m['routed_cx_count'], 1)} & "
                f"{_fmt_med_iqr(m['swap_count'], 1)} \\\\"
            )
        else:
            lines.append(
                f"{nq} & {_fmt_method(str(row['method']))} & "
                f"{_fmt_med_iqr(m['ideal_fidelity'], 3)} & "
                f"{_fmt_med_iqr(m['tvd'], 3)} & "
                f"{_fmt_med_iqr(m['logical_depth'], 1)} & "
                f"{_fmt_med_iqr(m['routed_cx_count'], 1)} & "
                f"{_fmt_med_iqr(m['swap_count'], 1)} \\\\"
            )
    lines.extend(["\\botrule", "\\end{tabular*}", "\\end{table}", ""])

    # Table 3: Per-Target Median Noisy TVD on Ring Topology vs Seed-Matched Qiskit-L3
    lines.extend(
        [
            "% =============================================================================",
            "% Table 3: Per-Target Median Noisy TVD on Ring Topology vs Qiskit-L3",
            "% =============================================================================",
            "\\begin{table}[h]",
            "\\caption{Median noisy TVD ($\\downarrow$) on ring topologies ($\\mathrm{ring}_n$, 32,768 shots) across all ten multi-scale targets alongside seed-matched Qiskit-L3 medians.}\\label{tab:per_target_tvd}",
            "\\scriptsize",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccccc}",
            "\\toprule",
            "Target & Adapt-GA & Static-GA & Coupl-GA & (1+1)-ES & Rand-Search & Qiskit-L3 \\\\",
            "\\midrule",
        ]
    )
    tvd_lookup: dict[tuple[str, str], float] = {}
    targets_ordered: list[tuple[int, str]] = []
    seen_targets: set[str] = set()
    for stratum in summary["descriptive_by_stratum"]:
        if str(stratum["topology"]).startswith("ring_"):
            t = str(stratum["target"])
            tvd_lookup[(t, str(stratum["method"]))] = float(stratum["metrics"]["tvd"]["median"])
            if t not in seen_targets:
                seen_targets.add(t)
                targets_ordered.append((int(stratum["num_qubits"]), t))
    targets_ordered.sort()

    qiskit_medians = aggregate_qiskit_medians(summary["qiskit_baselines"], metric="tvd")
    qiskit_ring_opt3: dict[str, float] = {}
    for (target, topo, opt_level), med_val in qiskit_medians.items():
        if opt_level == 3 and topo.startswith("ring_"):
            qiskit_ring_opt3[target] = med_val

    for _, target in targets_ordered:
        vals = [
            _fmt_unsigned(tvd_lookup[(target, m)], 3) if (target, m) in tvd_lookup else "--"
            for m in METHOD_ORDER
        ]
        q_val = _fmt_unsigned(qiskit_ring_opt3[target], 3) if target in qiskit_ring_opt3 else "--"
        lines.append(f"{_escape_latex(target)} & {' & '.join(vals)} & {q_val} \\\\")
    lines.extend(["\\botrule", "\\end{tabular*}", "\\end{table}", ""])

    # Table 4: Global Paired Non-Parametric Hypothesis Tests (strictly separate p_raw, p_Holm, p_perm)
    perm_lookup: dict[tuple[str, str, str], float] = {}
    for prow in summary.get("stratified_permutation_global", {}).get("rows", []):
        perm_lookup[(str(prow["method_a"]), str(prow["method_b"]), str(prow["metric"]))] = float(prow["p_perm"])

    lines.extend(
        [
            "% =============================================================================",
            "% Table 4: Global Paired Wilcoxon & Target-Stratified Permutation Tests",
            "% =============================================================================",
            "\\begin{table}[h]",
            "\\caption{Global seed-paired Wilcoxon signed-rank and target-stratified sign-flip permutation tests across all 4--6 qubit targets ($n = 132$ paired runs), reporting $\\Delta\\mathrm{Med}(A, B) := \\mathrm{median}_i(A_i - B_i)$, raw Wilcoxon $p_{\\mathrm{raw}}$, Holm--Bonferroni adjusted $p_{\\mathrm{Holm}}$, target-stratified $p_{\\mathrm{perm}}$, rank-biserial $r_{\\mathrm{rb}}$, and Cliff's $\\delta$.}\\label{tab:paired_tests}",
            "\\scriptsize",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llcccccc}",
            "\\toprule",
            "Comparison ($A$ vs.\\ $B$) & Metric & $\\Delta\\mathrm{Med}$ & $p_{\\mathrm{raw}}$ & $p_{\\mathrm{Holm}}$ & $p_{\\mathrm{perm}}$ & $r_{\\mathrm{rb}}$ & Cliff's $\\delta$ \\\\",
            "\\midrule",
        ]
    )
    metric_display = {
        "ideal_fidelity": "Ideal Fidelity",
        "noisy_fidelity": "Noisy Fidelity",
        "tvd": "Noisy TVD",
    }
    key_metrics = ("ideal_fidelity", "noisy_fidelity", "tvd")
    for row in summary["paired_comparisons_global"]:
        if row["metric"] not in key_metrics:
            continue
        ma = str(row["method_a"])
        mb = str(row["method_b"])
        met = str(row["metric"])
        comp_label = f"{_fmt_method(ma)} vs.\\ {_fmt_method(mb)}"
        p_perm_str = _fmt_p(perm_lookup[(ma, mb, met)]) if (ma, mb, met) in perm_lookup else "--"
        lines.append(
            f"{comp_label} & {metric_display[met]} & "
            f"{_fmt_signed(float(row['median_diff']), 4)} & "
            f"{_fmt_p(float(row['p_raw']))} & "
            f"{_fmt_p(float(row['p_holm']))} & "
            f"{p_perm_str} & "
            f"{_fmt_signed(float(row['rank_biserial_r']), 3)} & "
            f"{_fmt_signed(float(row['cliffs_delta']), 3)} ({row['cliffs_magnitude']}) \\\\"
        )
    lines.append("\\midrule")
    for row in summary["qiskit_opt3_comparisons_global"]:
        if row["metric"] not in ("noisy_fidelity", "tvd"):
            continue
        ma = str(row["method_a"])
        met = str(row["metric"])
        comp_label = f"{_fmt_method(ma)} vs.\\ {_fmt_method('Qiskit_opt3')}"
        p_perm_str = _fmt_p(perm_lookup[(ma, "Qiskit_opt3", met)]) if (ma, "Qiskit_opt3", met) in perm_lookup else "--"
        lines.append(
            f"{comp_label} & {metric_display[met]} & "
            f"{_fmt_signed(float(row['median_diff']), 4)} & "
            f"{_fmt_p(float(row['p_raw']))} & "
            f"{_fmt_p(float(row['p_holm']))} & "
            f"{p_perm_str} & "
            f"{_fmt_signed(float(row['rank_biserial_r']), 3)} & "
            f"{_fmt_signed(float(row['cliffs_delta']), 3)} ({row['cliffs_magnitude']}) \\\\"
        )
    lines.extend(["\\botrule", "\\end{tabular*}", "\\end{table}", ""])

    # Table 5: 2x2 Factorial Effect Decomposition (when present)
    fact_ideal = summary.get("factorial_2x2_summary", {}).get("by_metric", {}).get("ideal_fidelity", {})
    if fact_ideal and fact_ideal.get("contrasts"):
        lines.extend(
            [
                "% =============================================================================",
                "% Table 5: Paired 2x2 Factorial Contrasts (P in {10, 100} x Crossover in {On, Off})",
                "% =============================================================================",
                "\\begin{table}[h]",
                "\\caption{Paired $2\\times 2$ factorial effect decomposition on ideal statevector fidelity ($n = 132$ target-seed blocks), reporting median [IQR], 95\\% bootstrap CI, Holm-adjusted Wilcoxon $p_{\\mathrm{Holm}}$ ($m = 5$), target-stratified $p_{\\mathrm{perm}}$, and rank-biserial $r_{\\mathrm{rb}}$.}\\label{tab:rq2_factorial}",
                "\\scriptsize",
                "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lccccc}",
                "\\toprule",
                "Factorial Contrast & $\\Delta\\mathrm{Med}$ [IQR] & 95\\% Boot.\\ CI & $p_{\\mathrm{Holm}}$ & $p_{\\mathrm{perm}}$ & $r_{\\mathrm{rb}}$ \\\\",
                "\\midrule",
            ]
        )
        contrast_labels = {
            "simple_xover_at_P100": "Disabling Crossover at $P=100$",
            "simple_xover_at_P10": "Disabling Crossover at $P=10$",
            "main_effect_disabling_xover": "Main Effect: Disabling Crossover ($\\Delta_{\\mathrm{xover}}$)",
            "main_effect_pop_100_to_10": "Main Effect: Population $100\\to 10$ ($\\Delta_P$)",
            "interaction_xover_by_pop": "Interaction Contrast ($\\Delta_{\\mathrm{int}}$)",
        }
        for crow in fact_ideal["contrasts"]:
            clab = contrast_labels.get(str(crow["contrast"]), _escape_latex(str(crow["contrast"])))
            med_s = _fmt_signed(float(crow["median"]), 4)
            iqr_s = _fmt_unsigned(float(crow["iqr"]), 4)
            ci_s = f"[{_fmt_signed(float(crow['ci95_low']), 4)}, {_fmt_signed(float(crow['ci95_high']), 4)}]"
            lines.append(
                f"{clab} & {med_s} [{iqr_s}] & {ci_s} & "
                f"{_fmt_p(float(crow['p_holm']))} & {_fmt_p(float(crow['p_perm']))} & "
                f"{_fmt_signed(float(crow['rank_biserial_r']), 3)} \\\\"
            )
        lines.extend(["\\botrule", "\\end{tabular*}", "\\end{table}", ""])

    # Table 6: TOST Equivalence Summary (when present)
    tost_rows = summary.get("tost_equivalence_summary", {}).get("contrasts", [])
    if tost_rows:
        lines.extend(
            [
                "% =============================================================================",
                "% Table 6: Non-Parametric Paired Wilcoxon TOST Equivalence Summary (margin = 0.02)",
                "% =============================================================================",
                "\\begin{table}[h]",
                "\\caption{Non-parametric paired Wilcoxon TOST equivalence tests against symmetric equivalence margin $\\epsilon = 0.02$, reporting $\\Delta\\mathrm{Med}$, 90\\% paired bootstrap CI $[L_{90}, U_{90}]$, $p_{\\mathrm{TOST}} = \\max(p_{\\mathrm{lower}}, p_{\\mathrm{upper}})$, and equivalence decision.}\\label{tab:tost_equivalence}",
                "\\scriptsize",
                "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llcccc}",
                "\\toprule",
                "Comparison ($A$ vs.\\ $B$) & Metric & $\\Delta\\mathrm{Med}$ & 90\\% CI $[L_{90}, U_{90}]$ & $p_{\\mathrm{TOST}}$ & Equivalent \\\\",
                "\\midrule",
            ]
        )
        for trow in tost_rows:
            clab = f"{_fmt_method(str(trow['method_a']))} vs.\\ {_fmt_method(str(trow['method_b']))}"
            mlab = _escape_latex(str(trow["metric"]))
            ci90 = f"[{_fmt_signed(float(trow['ci90_low']), 4)}, {_fmt_signed(float(trow['ci90_high']), 4)}]"
            eq_str = "Yes" if bool(trow["equivalent"]) else "No"
            lines.append(
                f"{clab} & {mlab} & {_fmt_signed(float(trow['median_diff']), 4)} & "
                f"{ci90} & {_fmt_p(float(trow['p_tost']))} & {eq_str} \\\\"
            )
        lines.extend(["\\botrule", "\\end{tabular*}", "\\end{table}", ""])

    # Table 7: Complete Wall-Clock Runtime Summary (when present)
    rt_rows = summary.get("runtime_all_methods_summary", {}).get("rows", [])
    if rt_rows:
        lines.extend(
            [
                "% =============================================================================",
                "% Table 7: Wall-Clock Runtime Summary Across All Experimental Suites",
                "% =============================================================================",
                "\\begin{table}[h]",
                "\\caption{Wall-clock execution runtime per evolutionary run (median [IQR] in seconds) and cumulative single-core equivalent CPU-hours across all benchmark, ablation, factorial, regime-sweep, and memetic suites.}\\label{tab:runtime_cost}",
                "\\scriptsize",
                "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llcccc}",
                "\\toprule",
                "Suite & Method & Runs ($n$) & Runtime (s, Med [IQR]) & ms / Eval & Total CPU-h \\\\",
                "\\midrule",
            ]
        )
        for rrow in rt_rows:
            med_iqr_s = f"{_fmt_unsigned(float(rrow['median_seconds']), 2)} [{_fmt_unsigned(float(rrow['iqr_seconds']), 2)}]"
            lines.append(
                f"{_escape_latex(str(rrow['suite']))} & {_fmt_method(str(rrow['method']))} & "
                f"{int(rrow['n_runs'])} & {med_iqr_s} & "
                f"{_fmt_unsigned(float(rrow['median_ms_per_eval']), 3)} & "
                f"{_fmt_unsigned(float(rrow['total_cpu_hours']), 2)} \\\\"
            )
        lines.extend(["\\botrule", "\\end{tabular*}", "\\end{table}", ""])

    return "\n".join(lines)


def summarize_analytic_canonical_baselines(
    records: Sequence[dict[str, Any]],
    seed: int = 42,
    n_boot: int = 2000,
) -> list[dict[str, Any]]:
    """Aggregate P1.1a analytic canonical baseline records by (num_qubits, target, topology, optimization_level)."""
    grouped: dict[tuple[int, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (
            int(rec["num_qubits"]),
            str(rec["target"]),
            str(rec["topology"]),
            int(rec.get("optimization_level", 3)),
        )
        grouped[key].append(rec)

    rows: list[dict[str, Any]] = []
    metric_names = (
        "ideal_fidelity",
        "logical_depth",
        "logical_cx_count",
        "physical_depth",
        "routed_cx_count",
        "swap_count",
        "tvd",
        "tvd_exact",
        "noisy_fidelity",
    )
    for (nq, target, topology, opt_level), items in sorted(grouped.items()):
        metrics_out: dict[str, Any] = {}
        for m in metric_names:
            vals = [float(it[m]) for it in items if it.get(m) is not None]
            if vals:
                metrics_out[m] = compute_descriptive_stats(vals, seed=seed, n_boot=n_boot)
        rows.append({
            "num_qubits": nq,
            "target": target,
            "method": "Analytic_Canonical",
            "topology": topology,
            "optimization_level": opt_level,
            "n_seeds": len(items),
            "metrics": metrics_out,
        })
    return rows


def summarize_haar_generalization_panel(
    panel_payload: dict[str, Any],
) -> dict[str, Any]:
    """Summarize 5-seed Haar generalization panel hierarchically with cross-state Friedman & Wilcoxon inference."""
    ea_records = list(panel_payload.get("ea_records", panel_payload.get("records", [])))
    qiskit_records = list(panel_payload.get("qiskit_records", []))
    combined = ea_records + qiskit_records

    state_grouped: dict[tuple[int, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in combined:
        state_seed = rec.get("state_seed")
        if state_seed is None:
            continue
        key = (
            int(rec["num_qubits"]),
            str(rec["method"]),
            str(rec["topology"]),
            int(state_seed),
        )
        state_grouped[key].append(rec)

    panel_metrics = (
        "ideal_fidelity",
        "noisy_fidelity",
        "tvd",
        "tvd_exact",
        "routed_cx_count",
        "swap_count",
        "noisy_fidelity_opt0",
        "tvd_opt0",
        "tvd_exact_opt0",
    )
    per_state_medians: list[dict[str, Any]] = []
    cross_grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)

    for (nq, method, topology, state_seed), items in sorted(state_grouped.items()):
        med_metrics: dict[str, float] = {}
        for m in panel_metrics:
            vals = [float(it[m]) for it in items if it.get(m) is not None]
            if vals:
                med_metrics[m] = float(np.median(vals))
        row = {
            "num_qubits": nq,
            "method": method,
            "topology": topology,
            "state_seed": state_seed,
            "n_optimizer_seeds": len(items),
            "medians": med_metrics,
        }
        per_state_medians.append(row)
        cross_grouped[(nq, method, topology)].append(row)

    cross_state_summary: list[dict[str, Any]] = []
    for (nq, method, topology), state_rows in sorted(cross_grouped.items()):
        summary_metrics: dict[str, dict[str, float]] = {}
        for m in panel_metrics:
            vals = [float(sr["medians"][m]) for sr in state_rows if m in sr["medians"]]
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            q25 = float(np.percentile(arr, 25))
            q75 = float(np.percentile(arr, 75))
            summary_metrics[m] = {
                "n_states": float(arr.size),
                "median": float(np.median(arr)),
                "iqr": float(q75 - q25),
                "q25": q25,
                "q75": q75,
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }
        cross_state_summary.append({
            "num_qubits": nq,
            "method": method,
            "topology": topology,
            "n_haar_states": len(state_rows),
            "metrics": summary_metrics,
        })

    # Topology-averaged per-(num_qubits, state_seed, method) medians for cross-state Friedman & Wilcoxon (#8 m4)
    state_method_avg: dict[tuple[int, int, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for srow in per_state_medians:
        skey = (int(srow["num_qubits"]), int(srow["state_seed"]), str(srow["method"]))
        for m, mv in srow["medians"].items():
            state_method_avg[skey][m].append(float(mv))

    by_scale_state_method: dict[int, dict[str, dict[int, dict[str, float]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for (nq, s_seed, m_name), mdict in state_method_avg.items():
        by_scale_state_method[nq][m_name][s_seed] = {mk: float(np.mean(vs)) for mk, vs in mdict.items()}

    cross_state_friedman: list[dict[str, Any]] = []
    cross_state_pairwise_wilcoxon: list[dict[str, Any]] = []
    infer_metrics = ("ideal_fidelity", "noisy_fidelity", "tvd", "tvd_exact")

    for nq in sorted(by_scale_state_method.keys()):
        mmap = by_scale_state_method[nq]
        for met in infer_metrics:
            eligible_methods = sorted(
                [m for m, sm in mmap.items() if sm and all(met in sv for sv in sm.values())],
                key=_method_sort_key,
            )
            if len(eligible_methods) < 2:
                continue
            shared_seeds = sorted(
                set.intersection(*(set(mmap[m].keys()) for m in eligible_methods))
            )
            k_states = len(shared_seeds)
            if k_states < 3:
                continue

            if len(eligible_methods) >= 3:
                arrays = [[mmap[m][s][met] for s in shared_seeds] for m in eligible_methods]
                try:
                    fr = stats.friedmanchisquare(*arrays)
                    chi2_val = float(fr.statistic)
                    p_fr = float(fr.pvalue)
                except ValueError:
                    chi2_val = 0.0
                    p_fr = 1.0
                kendalls_w = float(chi2_val / (k_states * (len(eligible_methods) - 1))) if chi2_val > 0 else 0.0
                higher_better = met in ("ideal_fidelity", "noisy_fidelity")
                rank_order = sorted(
                    eligible_methods,
                    key=lambda m: float(np.median([mmap[m][s][met] for s in shared_seeds])),
                    reverse=higher_better,
                )
                cross_state_friedman.append({
                    "num_qubits": nq,
                    "metric": met,
                    "n_states": k_states,
                    "methods": eligible_methods,
                    "friedman_chi2": chi2_val,
                    "p_value": p_fr,
                    "kendalls_w": kendalls_w,
                    "median_rank_order": rank_order,
                })

            key_haar_pairs = (
                ("OnePlusOneES_COBYLA", "OnePlusOneES"),
                ("HEA_COBYLA", "OnePlusOneES"),
                ("HEA_COBYLA", "OnePlusOneES_COBYLA"),
                ("OnePlusOneES", "MultiPhase_AdaptiveGA"),
                ("OnePlusOneES_COBYLA", "Qiskit_opt3"),
                ("HEA_COBYLA", "Qiskit_opt3"),
                ("OnePlusOneES", "Qiskit_opt3"),
            )
            scale_pw_rows: list[dict[str, Any]] = []
            for ma, mb in key_haar_pairs:
                if ma not in eligible_methods or mb not in eligible_methods:
                    continue
                xa = [mmap[ma][s][met] for s in shared_seeds]
                xb = [mmap[mb][s][met] for s in shared_seeds]
                comp = compare_paired_methods(xa, xb)
                scale_pw_rows.append({
                    "num_qubits": nq,
                    "metric": met,
                    "method_a": ma,
                    "method_b": mb,
                    "n_states": k_states,
                    "min_attainable_two_sided_wilcoxon_p": float(min(1.0, 2.0 / (2**k_states))),
                    "median_a": comp["median_x"],
                    "median_b": comp["median_y"],
                    "median_diff": comp["median_diff"],
                    "p_raw": comp["wilcoxon_p_value"],
                    "rank_biserial_r": comp["rank_biserial_r"],
                })
            if scale_pw_rows:
                _apply_holm_to_rows(scale_pw_rows, group_keys=("num_qubits", "metric"))
                cross_state_pairwise_wilcoxon.extend(scale_pw_rows)

    return {
        "tier": panel_payload.get("metadata", {}).get("tier"),
        "per_state_medians": per_state_medians,
        "cross_state_summary": cross_state_summary,
        "cross_state_friedman": cross_state_friedman,
        "cross_state_pairwise_wilcoxon": cross_state_pairwise_wilcoxon,
    }


def _pair_method_vectors(
    recs_a: Sequence[dict[str, Any]],
    recs_b: Sequence[dict[str, Any]],
    metric: str,
    qiskit_b: bool = False,
) -> tuple[list[float], list[float], list[str]]:
    """Align paired run outcomes across (num_qubits, target, seed), averaging noisy metrics across topologies."""
    is_noiseless = metric in NOISELESS_METRICS
    b_metric = QISKIT_METRIC_MAP.get(metric, metric) if qiskit_b else metric

    map_a: dict[tuple[int, str, int], list[float]] = defaultdict(list)
    for r in recs_a:
        if metric in r and r[metric] is not None:
            map_a[(int(r["num_qubits"]), str(r["target"]), int(r["seed"]))].append(float(r[metric]))

    map_b: dict[tuple[int, str, int], list[float]] = defaultdict(list)
    for r in recs_b:
        if qiskit_b and int(r.get("optimization_level", 3)) != 3:
            continue
        if b_metric in r and r[b_metric] is not None and r.get("seed") is not None:
            map_b[(int(r["num_qubits"]), str(r["target"]), int(r["seed"]))].append(float(r[b_metric]))

    shared = sorted(set(map_a.keys()) & set(map_b.keys()))
    if is_noiseless:
        xa = [float(map_a[k][0]) for k in shared]
        xb = [float(map_b[k][0]) for k in shared]
    else:
        xa = [float(np.mean(map_a[k])) for k in shared]
        xb = [float(np.mean(map_b[k])) for k in shared]
    strata = [k[1] for k in shared]
    return (xa, xb, strata)


def _build_rq2_single_factor_summary(
    rq2_records: list[dict[str, Any]],
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    if not rq2_records:
        return {}
    u_rq2 = _deduplicate_noiseless_records(rq2_records)
    desc_global = _build_descriptive_by_group(rq2_records, ("method",), seed=seed, n_boot=n_boot, unique_records=u_rq2)
    failure = _build_failure_modes(u_rq2)

    by_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rq2_records:
        by_m[str(r["method"])].append(r)

    contrasts_vs_matched: list[dict[str, Any]] = []
    if "StaticGA_Matched" in by_m:
        base_recs = by_m["StaticGA_Matched"]
        for m_other in sorted(by_m.keys()):
            if m_other == "StaticGA_Matched":
                continue
            for met in ("ideal_fidelity", "noisy_fidelity", "tvd", "tvd_exact", "logical_depth", "cx_count"):
                xa, xb, strata = _pair_method_vectors(by_m[m_other], base_recs, met)
                if not xa:
                    continue
                comp = compare_paired_methods(xa, xb)
                perm = stratified_paired_permutation_test(xa, xb, strata=strata, n_perm=10000, seed=seed)
                contrasts_vs_matched.append({
                    "method_a": m_other,
                    "method_b": "StaticGA_Matched",
                    "metric": met,
                    "n_pairs": comp["n"],
                    "n_zero": comp["n_zero"],
                    "n_nonzero": comp["n_nonzero"],
                    "median_a": comp["median_x"],
                    "median_b": comp["median_y"],
                    "median_diff": comp["median_diff"],
                    "hodges_lehmann": comp["hodges_lehmann"],
                    "p_raw": comp["wilcoxon_p_value"],
                    "p_perm": perm["p_perm"],
                    "rank_biserial_r": comp["rank_biserial_r"],
                    "cliffs_delta": comp["cliffs_delta"],
                    "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
                })
        if contrasts_vs_matched:
            _apply_holm_to_rows(contrasts_vs_matched, group_keys=("metric",))

    return {
        "descriptive_global": desc_global,
        "failure_modes": failure,
        "paired_vs_static_matched": contrasts_vs_matched,
    }


def _build_regime_sweep_summary(
    sweep_payload: dict[str, Any],
    stage7_records: list[dict[str, Any]],
    factorial_records: list[dict[str, Any]],
    qiskit_records: list[dict[str, Any]],
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    if not sweep_payload:
        return {}
    spt_records = list(sweep_payload.get("small_p_and_tuned_records", []))
    bh_noisy = list(sweep_payload.get("budget_horizon_final_noisy_records", []))
    bh_ckpts = list(sweep_payload.get("budget_horizon_checkpoints", []))

    u_spt = _deduplicate_noiseless_records(spt_records) if spt_records else []
    desc_spt_global = (
        _build_descriptive_by_group(spt_records, ("method",), seed=seed, n_boot=n_boot, unique_records=u_spt)
        if spt_records
        else []
    )
    tuned_ga_recs = [r for r in spt_records if str(r["method"]) == "Tuned_CrossoverGA"]
    u_tuned_ga = [r for r in u_spt if str(r["method"]) == "Tuned_CrossoverGA"]
    desc_tuned_by_scale = (
        _build_descriptive_by_group(
            tuned_ga_recs, ("num_qubits", "method"), seed=seed, n_boot=n_boot, unique_records=u_tuned_ga
        )
        if tuned_ga_recs
        else []
    )
    spt_failure = _build_failure_modes(u_spt) if u_spt else {}

    # Paired comparisons for Tuned_CrossoverGA (n=132) and small-P crossover GAs (n=50 on seeds 100..104)
    pool_by_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in spt_records + stage7_records + factorial_records:
        pool_by_m[str(r["method"])].append(r)

    key_contrasts: list[dict[str, Any]] = []
    contrast_pairs = (
        ("Tuned_CrossoverGA", "OnePlusOneES"),
        ("Tuned_CrossoverGA", "MultiPhase_AdaptiveGA"),
        ("Tuned_CrossoverGA", "MultiPhase_StaticGA"),
        ("Tuned_CrossoverGA", "Fact_P100_XoverOn"),
        ("Tuned_OnePlusOneES", "OnePlusOneES"),
        ("SmallGA_P20_XoverOn", "Fact_P100_XoverOn"),
        ("SmallGA_P50_XoverOn", "Fact_P100_XoverOn"),
        ("SmallGA_P20_XoverOn", "OnePlusOneES"),
        ("SmallGA_P50_XoverOn", "OnePlusOneES"),
    )
    for ma, mb in contrast_pairs:
        if ma not in pool_by_m or mb not in pool_by_m:
            continue
        for met in ("ideal_fidelity", "noisy_fidelity", "tvd", "tvd_exact"):
            xa, xb, strata = _pair_method_vectors(pool_by_m[ma], pool_by_m[mb], met)
            if not xa:
                continue
            comp = compare_paired_methods(xa, xb)
            perm = stratified_paired_permutation_test(xa, xb, strata=strata, n_perm=10000, seed=seed)
            key_contrasts.append({
                "method_a": ma,
                "method_b": mb,
                "metric": met,
                "n_pairs": comp["n"],
                "median_a": comp["median_x"],
                "median_b": comp["median_y"],
                "median_diff": comp["median_diff"],
                "hodges_lehmann": comp["hodges_lehmann"],
                "p_raw": comp["wilcoxon_p_value"],
                "p_perm": perm["p_perm"],
                "rank_biserial_r": comp["rank_biserial_r"],
                "cliffs_delta": comp["cliffs_delta"],
                "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
            })
    if tuned_ga_recs and qiskit_records:
        for met in ("noisy_fidelity", "tvd", "tvd_exact"):
            xa, xb, strata = _pair_method_vectors(tuned_ga_recs, qiskit_records, met, qiskit_b=True)
            if not xa:
                continue
            comp = compare_paired_methods(xa, xb)
            perm = stratified_paired_permutation_test(xa, xb, strata=strata, n_perm=10000, seed=seed)
            key_contrasts.append({
                "method_a": "Tuned_CrossoverGA",
                "method_b": "Qiskit_opt3",
                "metric": met,
                "n_pairs": comp["n"],
                "median_a": comp["median_x"],
                "median_b": comp["median_y"],
                "median_diff": comp["median_diff"],
                "hodges_lehmann": comp["hodges_lehmann"],
                "p_raw": comp["wilcoxon_p_value"],
                "p_perm": perm["p_perm"],
                "rank_biserial_r": comp["rank_biserial_r"],
                "cliffs_delta": comp["cliffs_delta"],
                "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
            })
    if key_contrasts:
        _apply_holm_to_rows(key_contrasts, group_keys=("metric",))

    # Budget-horizon checkpoint trajectories (20k -> 250k)
    ckpt_grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for ck in bh_ckpts:
        ckpt_grouped[(str(ck["target"]), str(ck["method"]), int(ck["checkpoint_budget"]))].append(ck)

    checkpoint_summary: list[dict[str, Any]] = []
    for (target, method, b_ckpt), items in sorted(ckpt_grouped.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        fids = [float(it["best_fidelity"]) for it in items]
        depths = [float(it["best_depth"]) for it in items]
        n_s = len(fids)
        sol = sum(1 for f in fids if f >= 0.99)
        sol_lo, sol_hi = wilson_score_interval(sol, n_s)
        trap = sum(1 for f in fids if abs(f - 0.5) <= 0.01)
        tr_lo, tr_hi = wilson_score_interval(trap, n_s)
        checkpoint_summary.append({
            "target": target,
            "method": method,
            "checkpoint_budget": b_ckpt,
            "n_seeds": n_s,
            "best_fidelity": compute_descriptive_stats(fids, seed=seed, n_boot=n_boot),
            "best_depth": compute_descriptive_stats(depths, seed=seed, n_boot=n_boot),
            "solve_ge_0_99_rate": float(sol / n_s),
            "solve_ge_0_99_wilson_ci95": [sol_lo, sol_hi],
            "trapped_at_0_5_rate": float(trap / n_s),
            "trapped_at_0_5_wilson_ci95": [tr_lo, tr_hi],
        })

    u_bh = _deduplicate_noiseless_records(bh_noisy) if bh_noisy else []
    bh_final_descriptive = (
        _build_descriptive_by_group(bh_noisy, ("target", "method"), seed=seed, n_boot=n_boot, unique_records=u_bh)
        if bh_noisy
        else []
    )
    bh_final_global = (
        _build_descriptive_by_group(bh_noisy, ("method",), seed=seed, n_boot=n_boot, unique_records=u_bh)
        if bh_noisy
        else []
    )

    return {
        "metadata": sweep_payload.get("metadata", {}),
        "tuning_protocol": {
            "tuning_seeds": sweep_payload.get("tuning_protocol", {}).get("tuning_seeds", []),
            "tuning_targets": sweep_payload.get("tuning_protocol", {}).get("tuning_targets", []),
            "tuning_budget": sweep_payload.get("tuning_protocol", {}).get("tuning_budget"),
            "winning_ga": sweep_payload.get("tuning_protocol", {}).get("winning_ga"),
            "winning_es": sweep_payload.get("tuning_protocol", {}).get("winning_es"),
            "es_differs_from_default": sweep_payload.get("tuning_protocol", {}).get("es_differs_from_default"),
        },
        "small_p_and_tuned_descriptive_global": desc_spt_global,
        "tuned_ga_descriptive_by_scale": desc_tuned_by_scale,
        "small_p_and_tuned_failure_modes": spt_failure,
        "paired_contrasts": key_contrasts,
        "budget_horizon_checkpoint_summary": checkpoint_summary,
        "budget_horizon_final_global": bh_final_global,
        "budget_horizon_final_by_target": bh_final_descriptive,
    }


def _build_p1_memetic_summary(
    memetic_records: list[dict[str, Any]],
    stage7_records: list[dict[str, Any]],
    qiskit_records: list[dict[str, Any]],
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    if not memetic_records:
        return {}
    u_mem = _deduplicate_noiseless_records(memetic_records)
    desc_global = _build_descriptive_by_group(memetic_records, ("method",), seed=seed, n_boot=n_boot, unique_records=u_mem)
    desc_by_scale = _build_descriptive_by_group(
        memetic_records, ("num_qubits", "method"), seed=seed, n_boot=n_boot, unique_records=u_mem
    )
    desc_by_stratum = _build_descriptive_by_stratum(memetic_records, seed=seed, n_boot=n_boot)
    desc_by_target = _build_descriptive_by_group(
        memetic_records, ("num_qubits", "target", "method"), seed=seed, n_boot=n_boot, unique_records=u_mem
    )
    failure = _build_failure_modes(u_mem)

    pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in memetic_records + stage7_records:
        pool[str(r["method"])].append(r)

    contrasts: list[dict[str, Any]] = []
    for ma, mb in (
        ("OnePlusOneES_COBYLA", "OnePlusOneES"),
        ("OnePlusOneES_COBYLA", "MultiPhase_AdaptiveGA"),
        ("HEA_COBYLA", "OnePlusOneES"),
        ("HEA_COBYLA", "OnePlusOneES_COBYLA"),
        ("HEA_COBYLA", "MultiPhase_AdaptiveGA"),
    ):
        if ma not in pool or mb not in pool:
            continue
        for met in ("ideal_fidelity", "noisy_fidelity", "tvd", "tvd_exact", "routed_cx_count"):
            xa, xb, strata = _pair_method_vectors(pool[ma], pool[mb], met)
            if not xa:
                continue
            comp = compare_paired_methods(xa, xb)
            perm = stratified_paired_permutation_test(xa, xb, strata=strata, n_perm=10000, seed=seed)
            contrasts.append({
                "method_a": ma,
                "method_b": mb,
                "metric": met,
                "n_pairs": comp["n"],
                "median_a": comp["median_x"],
                "median_b": comp["median_y"],
                "median_diff": comp["median_diff"],
                "hodges_lehmann": comp["hodges_lehmann"],
                "p_raw": comp["wilcoxon_p_value"],
                "p_perm": perm["p_perm"],
                "rank_biserial_r": comp["rank_biserial_r"],
                "cliffs_delta": comp["cliffs_delta"],
                "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
            })

    for ma in ("OnePlusOneES_COBYLA", "HEA_COBYLA"):
        if ma not in pool or not qiskit_records:
            continue
        for met in ("noisy_fidelity", "tvd", "tvd_exact", "routed_cx_count"):
            xa, xb, strata = _pair_method_vectors(pool[ma], qiskit_records, met, qiskit_b=True)
            if not xa:
                continue
            comp = compare_paired_methods(xa, xb)
            perm = stratified_paired_permutation_test(xa, xb, strata=strata, n_perm=10000, seed=seed)
            contrasts.append({
                "method_a": ma,
                "method_b": "Qiskit_opt3",
                "metric": met,
                "n_pairs": comp["n"],
                "median_a": comp["median_x"],
                "median_b": comp["median_y"],
                "median_diff": comp["median_diff"],
                "hodges_lehmann": comp["hodges_lehmann"],
                "p_raw": comp["wilcoxon_p_value"],
                "p_perm": perm["p_perm"],
                "rank_biserial_r": comp["rank_biserial_r"],
                "cliffs_delta": comp["cliffs_delta"],
                "cliffs_magnitude": cliffs_delta_magnitude(comp["cliffs_delta"]),
            })
    if contrasts:
        _apply_holm_to_rows(contrasts, group_keys=("metric",))

    return {
        "descriptive_global": desc_global,
        "descriptive_by_scale": desc_by_scale,
        "descriptive_by_target": desc_by_target,
        "descriptive_by_stratum": desc_by_stratum,
        "failure_modes": failure,
        "paired_contrasts": contrasts,
    }


def _build_operator_diagnostics_summary(
    op_payload: dict[str, Any],
    stage7_records: list[dict[str, Any]],
    rq2_records: list[dict[str, Any]],
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    if not op_payload:
        return {}
    ab_records = list(op_payload.get("ablation_records", []))
    u_ab = _deduplicate_noiseless_records(ab_records) if ab_records else []
    desc_ab = (
        _build_descriptive_by_group(ab_records, ("method",), seed=seed, n_boot=n_boot, unique_records=u_ab)
        if ab_records
        else []
    )

    pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ab_records + stage7_records + rq2_records:
        pool[str(r["method"])].append(r)

    paired_rows: list[dict[str, Any]] = []
    pairs = (
        ("StaticGA_PlusArity", "MultiPhase_StaticGA"),
        ("StaticGA_PlusSlidingRankUCB1", "MultiPhase_StaticGA"),
        ("StaticGA_PlusSlidingRankUCB1", "StaticGA_PlusUCB1"),
        ("StaticGA_PlusArityAndSlidingRankUCB1", "MultiPhase_StaticGA"),
        ("StaticGA_PlusArityAndSlidingRankUCB1", "MultiPhase_AdaptiveGA"),
        ("OnePlusOneES_PlusArity", "OnePlusOneES"),
    )
    for ma, mb in pairs:
        if ma not in pool or mb not in pool:
            continue
        for met in ("ideal_fidelity", "noisy_fidelity", "tvd", "tvd_exact", "cx_count"):
            xa, xb, strata = _pair_method_vectors(pool[ma], pool[mb], met)
            if not xa:
                continue
            comp = compare_paired_methods(xa, xb)
            perm = stratified_paired_permutation_test(xa, xb, strata=strata, n_perm=10000, seed=seed)
            paired_rows.append({
                "method_a": ma,
                "method_b": mb,
                "metric": met,
                "n_pairs": comp["n"],
                "median_a": comp["median_x"],
                "median_b": comp["median_y"],
                "median_diff": comp["median_diff"],
                "p_raw": comp["wilcoxon_p_value"],
                "p_perm": perm["p_perm"],
                "rank_biserial_r": comp["rank_biserial_r"],
                "cliffs_delta": comp["cliffs_delta"],
            })
    if paired_rows:
        _apply_holm_to_rows(paired_rows, group_keys=("metric",))

    return {
        "metadata": op_payload.get("metadata", {}),
        "active_depth_summary": op_payload.get("active_depth_summary", {}),
        "blockwise_cx_severance": op_payload.get("blockwise_cx_severance", {}),
        "ablation_summary_by_method": op_payload.get("ablation_summary_by_method", {}),
        "ablation_descriptive_global": desc_ab,
        "paired_contrasts": paired_rows,
    }


def _build_stratified_permutation_global(
    stage7_records: list[dict[str, Any]],
    qiskit_records: list[dict[str, Any]],
    memetic_records: list[dict[str, Any]],
    sweep_records: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in stage7_records + memetic_records + sweep_records:
        pool[str(r["method"])].append(r)

    perm_metrics = ("ideal_fidelity", "noisy_fidelity", "tvd", "tvd_exact", "logical_depth", "routed_cx_count")
    rows: list[dict[str, Any]] = []

    all_ea_pairs: list[tuple[str, str]] = list(PAIRED_METHOD_COMPARISONS)
    for extra_pair in (
        ("OnePlusOneES_COBYLA", "OnePlusOneES"),
        ("HEA_COBYLA", "OnePlusOneES"),
        ("HEA_COBYLA", "OnePlusOneES_COBYLA"),
        ("Tuned_CrossoverGA", "OnePlusOneES"),
        ("Tuned_CrossoverGA", "MultiPhase_AdaptiveGA"),
    ):
        if extra_pair[0] in pool and extra_pair[1] in pool:
            all_ea_pairs.append(extra_pair)

    for ma, mb in all_ea_pairs:
        if ma not in pool or mb not in pool:
            continue
        for met in perm_metrics:
            xa, xb, strata = _pair_method_vectors(pool[ma], pool[mb], met)
            if not xa:
                continue
            perm = stratified_paired_permutation_test(xa, xb, strata=strata, n_perm=10000, seed=seed)
            rows.append({
                "family": "ea_vs_ea",
                "method_a": ma,
                "method_b": mb,
                "metric": met,
                "p_raw": perm["p_perm"],
                **perm,
            })

    if qiskit_records:
        for ma in (*METHOD_ORDER, "OnePlusOneES_COBYLA", "HEA_COBYLA", "Tuned_CrossoverGA"):
            if ma not in pool:
                continue
            for met in ("noisy_fidelity", "tvd", "tvd_exact", "routed_cx_count"):
                xa, xb, strata = _pair_method_vectors(pool[ma], qiskit_records, met, qiskit_b=True)
                if not xa:
                    continue
                perm = stratified_paired_permutation_test(xa, xb, strata=strata, n_perm=10000, seed=seed)
                rows.append({
                    "family": "vs_qiskit_opt3",
                    "method_a": ma,
                    "method_b": "Qiskit_opt3",
                    "metric": met,
                    "p_raw": perm["p_perm"],
                    **perm,
                })

    if rows:
        _apply_holm_to_rows(rows, group_keys=("metric",))
        # Unified cross-family Holm + BH-FDR adjustment pooling all primary fidelity/TVD tests (#8 M4, #7 m9)
        primary_indices = [
            i for i, r in enumerate(rows) if r["metric"] in ("ideal_fidelity", "noisy_fidelity", "tvd", "tvd_exact")
        ]
        if primary_indices:
            unified_holm = holm_bonferroni([float(rows[i]["p_perm"]) for i in primary_indices])
            unified_fdr = benjamini_hochberg([float(rows[i]["p_perm"]) for i in primary_indices])
            for idx, uh, uf in zip(primary_indices, unified_holm, unified_fdr):
                rows[idx]["p_perm_cross_family_holm"] = uh
                rows[idx]["p_perm_cross_family_fdr_bh"] = uf
                rows[idx]["cross_family_size"] = len(primary_indices)

    return {
        "n_perm": 10000,
        "seed": seed,
        "total_contrasts": len(rows),
        "rows": rows,
    }


def _build_tost_equivalence_summary(
    stage7_records: list[dict[str, Any]],
    qiskit_records: list[dict[str, Any]],
    factorial_records: list[dict[str, Any]],
    rq2_records: list[dict[str, Any]],
    sweep_payload: dict[str, Any],
    memetic_records: list[dict[str, Any]],
    margin: float,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    spt_records = list(sweep_payload.get("small_p_and_tuned_records", []))
    bh_noisy = list(sweep_payload.get("budget_horizon_final_noisy_records", []))

    pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in stage7_records + factorial_records + rq2_records + spt_records + memetic_records:
        pool[str(r["method"])].append(r)

    parity_specs: list[tuple[str, str, str, bool]] = [
        ("matched_budget_132", "Fact_P10_XoverOff", "OnePlusOneES", False),
        ("matched_budget_132", "MuPlusLambdaES_P10", "OnePlusOneES", False),
        ("matched_budget_132", "Tuned_CrossoverGA", "OnePlusOneES", False),
        ("matched_budget_50", "Tuned_OnePlusOneES", "OnePlusOneES", False),
        ("matched_budget_132", "OnePlusOneES_COBYLA", "Qiskit_opt3", True),
        ("matched_budget_132", "OnePlusOneES_COBYLA", "OnePlusOneES", False),
        ("matched_budget_132", "HEA_COBYLA", "Qiskit_opt3", True),
        ("matched_budget_132", "MultiPhase_AdaptiveGA", "MultiPhase_StaticGA", False),
    ]

    contrasts: list[dict[str, Any]] = []
    for regime, ma, mb, is_qk in parity_specs:
        if ma not in pool:
            continue
        if is_qk and not qiskit_records:
            continue
        if not is_qk and mb not in pool:
            continue
        recs_b = qiskit_records if is_qk else pool[mb]
        metrics_to_test = ("noisy_fidelity", "tvd", "tvd_exact") if is_qk else ("ideal_fidelity", "noisy_fidelity", "tvd", "tvd_exact")
        for met in metrics_to_test:
            xa, xb, _ = _pair_method_vectors(pool[ma], recs_b, met, qiskit_b=is_qk)
            if not xa:
                continue
            tost = tost_paired_wilcoxon(xa, xb, margin=margin, seed=seed, n_boot=n_boot)
            contrasts.append({
                "regime": regime,
                "method_a": ma,
                "method_b": mb,
                "metric": met,
                **tost,
            })

    if bh_noisy:
        bh_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in bh_noisy:
            bh_pool[str(r["method"])].append(r)
        for ma, mb in (("Tuned_CrossoverGA", "OnePlusOneES"), ("P100_XoverOn", "OnePlusOneES")):
            if ma in bh_pool and mb in bh_pool:
                for met in ("ideal_fidelity", "noisy_fidelity", "tvd", "tvd_exact"):
                    xa, xb, _ = _pair_method_vectors(bh_pool[ma], bh_pool[mb], met)
                    if not xa:
                        continue
                    tost = tost_paired_wilcoxon(xa, xb, margin=margin, seed=seed, n_boot=n_boot)
                    contrasts.append({
                        "regime": "budget_horizon_150k_250k",
                        "method_a": ma,
                        "method_b": mb,
                        "metric": met,
                        **tost,
                    })

    return {
        "equivalence_margin_fidelity": margin,
        "equivalence_margin_tvd": margin,
        "alpha": 0.05,
        "confidence_level_ci": 0.90,
        "contrasts": contrasts,
    }


def _build_qiskit_descriptive_summaries(
    qiskit_records: list[dict[str, Any]],
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    if not qiskit_records:
        return {}
    out: dict[str, Any] = {}
    q_metrics = ("noisy_fidelity", "tvd", "tvd_exact", "physical_depth", "cx_count", "swap_count")
    for opt_lvl in sorted({int(r["optimization_level"]) for r in qiskit_records if "optimization_level" in r}):
        sub = [r for r in qiskit_records if int(r["optimization_level"]) == opt_lvl]
        glob_m: dict[str, Any] = {}
        for m in q_metrics:
            vals = [float(r[m]) for r in sub if r.get(m) is not None]
            if vals:
                glob_m[m] = compute_descriptive_stats(vals, seed=seed, n_boot=n_boot)
        by_scale: dict[str, Any] = {}
        for nq in sorted({int(r["num_qubits"]) for r in sub}):
            s_sub = [r for r in sub if int(r["num_qubits"]) == nq]
            by_scale[f"{nq}q"] = {
                m: compute_descriptive_stats([float(r[m]) for r in s_sub if r.get(m) is not None], seed=seed, n_boot=n_boot)
                for m in q_metrics
                if any(r.get(m) is not None for r in s_sub)
            }
        out[f"opt_level_{opt_lvl}"] = {"n_evaluations": len(sub), "global": glob_m, "by_scale": by_scale}
    return out


def run_statistical_analysis(
    stage7_path: Path,
    qiskit_path: Path,
    stages_audit_path: Path,
    output_dir: Path,
    seed: int = 42,
    n_boot: int = 2000,
    analytic_canonical_path: Path | None = None,
    haar_panel_path: Path | None = None,
    rq2_ablation_path: Path | None = None,
    rq2_factorial_path: Path | None = None,
    ga_regime_sweep_path: Path | None = None,
    p1_memetic_path: Path | None = None,
    sparse_approx_path: Path | None = None,
    rq3_shared_noise_path: Path | None = None,
    operator_diagnostics_path: Path | None = None,
    runtime_suite_dirs: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Execute full hierarchical/non-parametric statistical analysis and write JSON, CSV, and LaTeX outputs."""
    with stage7_path.open("r", encoding="utf-8") as f:
        stage7_data = json.load(f)
    with qiskit_path.open("r", encoding="utf-8") as f:
        qiskit_data = json.load(f)
    with stages_audit_path.open("r", encoding="utf-8") as f:
        stages_audit_data = json.load(f)

    records: list[dict[str, Any]] = list(stage7_data["records"])
    unique_records: list[dict[str, Any]] = _deduplicate_noiseless_records(records)
    qiskit_records: list[dict[str, Any]] = list(qiskit_data["records"])
    available_metrics = _available_metrics(records, METRICS)

    descriptive_by_stratum = _build_descriptive_by_stratum(records, seed=seed, n_boot=n_boot)
    descriptive_by_target = _build_descriptive_by_group(
        records,
        group_fields=("num_qubits", "target", "method"),
        seed=seed,
        n_boot=n_boot,
        unique_records=unique_records,
    )
    descriptive_by_scale = _build_descriptive_by_group(
        records,
        group_fields=("num_qubits", "method"),
        seed=seed,
        n_boot=n_boot,
        unique_records=unique_records,
    )
    descriptive_by_scale_topology = _build_descriptive_by_group(
        records,
        group_fields=("num_qubits", "method", "topology"),
        seed=seed,
        n_boot=n_boot,
        unique_records=unique_records,
    )
    descriptive_global = _build_descriptive_by_group(
        records,
        group_fields=("method",),
        seed=seed,
        n_boot=n_boot,
        unique_records=unique_records,
    )

    # Shared-family {GHZ, W, Haar} scale trends excluding 4q-only Dicke-4-2 (#8 M8)
    shared_family_recs = [r for r in records if not str(r["target"]).startswith("Dicke")]
    shared_family_unique = [r for r in unique_records if not str(r["target"]).startswith("Dicke")]
    shared_family_scale_trends = (
        _build_descriptive_by_group(
            shared_family_recs,
            group_fields=("num_qubits", "method"),
            seed=seed,
            n_boot=n_boot,
            unique_records=shared_family_unique,
        )
        if shared_family_recs
        else []
    )

    # EA paired comparisons & Qiskit_opt3 comparisons with joint Holm + BH-FDR pooling
    paired_by_stratum = _build_paired_comparisons(
        records,
        group_fields=("num_qubits", "target", "topology"),
        align_fields=("seed",),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_by_stratum = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=("num_qubits", "target", "topology"),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_by_stratum + qiskit_opt3_by_stratum,
        group_keys=("num_qubits", "target", "topology", "metric"),
    )

    paired_by_target = _build_paired_comparisons(
        records,
        group_fields=("num_qubits", "target"),
        align_fields=("seed",),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_by_target = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=("num_qubits", "target"),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_by_target + qiskit_opt3_by_target,
        group_keys=("num_qubits", "target", "metric"),
    )

    paired_by_scale = _build_paired_comparisons(
        records,
        group_fields=("num_qubits",),
        align_fields=("target", "seed"),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_by_scale = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=("num_qubits",),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_by_scale + qiskit_opt3_by_scale,
        group_keys=("num_qubits", "metric"),
    )

    paired_by_scale_topology = _build_paired_comparisons(
        records,
        group_fields=("num_qubits", "topology"),
        align_fields=("target", "seed"),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_by_scale_topology = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=("num_qubits", "topology"),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_by_scale_topology + qiskit_opt3_by_scale_topology,
        group_keys=("num_qubits", "topology", "metric"),
    )

    paired_by_topology = _build_paired_comparisons(
        records,
        group_fields=("topology_family",),
        align_fields=("num_qubits", "target", "seed"),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_by_topology = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=("topology_family",),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_by_topology + qiskit_opt3_by_topology,
        group_keys=("topology_family", "metric"),
    )

    paired_global = _build_paired_comparisons(
        records,
        group_fields=(),
        align_fields=("num_qubits", "target", "seed"),
        unique_records=unique_records,
        apply_holm=False,
    )
    qiskit_opt3_global = _build_qiskit_opt3_comparisons(
        records,
        qiskit_records,
        group_fields=(),
        apply_holm=False,
    )
    _apply_holm_to_rows(
        paired_global + qiskit_opt3_global,
        group_keys=("metric",),
    )

    topology_comparisons = _build_topology_comparisons(records)
    failure_modes = _build_failure_modes(unique_records)
    stages_1_to_6_summary = _build_stages_1_to_6_summary(stages_audit_data, seed=seed, n_boot=n_boot)
    stages_1_to_6_mannwhitney = _build_stages_1_to_6_mannwhitney(stages_audit_data)

    # Auto-discover optional companion datasets in stage7_path.parent
    base_dir = stage7_path.parent

    def _opt_path(explicit: Path | None, filename: str) -> Path | None:
        if explicit is not None:
            return explicit if explicit.exists() else None
        cand = base_dir / filename
        return cand if cand.exists() else None

    canon_p = _opt_path(analytic_canonical_path, "analytic_canonical_baselines.json")
    haar_p = _opt_path(haar_panel_path, "haar_generalization_panel.json")
    rq2_ab_p = _opt_path(rq2_ablation_path, "rq2_ablation_evaluation.json")
    rq2_fact_p = _opt_path(rq2_factorial_path, "rq2_factorial_evaluation.json")
    sweep_p = _opt_path(ga_regime_sweep_path, "ga_regime_sweep_evaluation.json")
    memetic_p = _opt_path(p1_memetic_path, "p1_memetic_evaluation.json")
    sparse_p = _opt_path(sparse_approx_path, "sparse_and_approx_baselines.json")
    rq3_sn_p = _opt_path(rq3_shared_noise_path, "rq3_shared_noise_control.json")
    op_diag_p = _opt_path(operator_diagnostics_path, "operator_diagnostics_evaluation.json")

    canon_records: list[dict[str, Any]] = (
        list(json.loads(canon_p.read_text(encoding="utf-8")).get("records", [])) if canon_p else []
    )
    haar_payload: dict[str, Any] = json.loads(haar_p.read_text(encoding="utf-8")) if haar_p else {}
    rq2_ab_records: list[dict[str, Any]] = (
        list(json.loads(rq2_ab_p.read_text(encoding="utf-8")).get("records", [])) if rq2_ab_p else []
    )
    rq2_fact_records: list[dict[str, Any]] = (
        list(json.loads(rq2_fact_p.read_text(encoding="utf-8")).get("records", [])) if rq2_fact_p else []
    )
    sweep_payload: dict[str, Any] = json.loads(sweep_p.read_text(encoding="utf-8")) if sweep_p else {}
    memetic_records: list[dict[str, Any]] = (
        list(json.loads(memetic_p.read_text(encoding="utf-8")).get("records", [])) if memetic_p else []
    )
    sparse_records: list[dict[str, Any]] = (
        list(json.loads(sparse_p.read_text(encoding="utf-8")).get("records", [])) if sparse_p else []
    )
    rq3_sn_payload: dict[str, Any] = json.loads(rq3_sn_p.read_text(encoding="utf-8")) if rq3_sn_p else {}
    op_diag_payload: dict[str, Any] = json.loads(op_diag_p.read_text(encoding="utf-8")) if op_diag_p else {}

    factorial_by_metric: dict[str, Any] = {}
    if rq2_fact_records:
        for f_met in ("ideal_fidelity", "noisy_fidelity", "tvd", "tvd_exact", "logical_depth", "cx_count", "routed_cx_count"):
            if any(f_met in r and r[f_met] is not None for r in rq2_fact_records):
                factorial_by_metric[f_met] = compute_factorial_2x2_effects(
                    rq2_fact_records, metric=f_met, seed=seed, n_boot=n_boot
                )
    factorial_by_scale: dict[str, Any] = {}
    if rq2_fact_records:
        for nq in sorted({int(r["num_qubits"]) for r in rq2_fact_records}):
            sub_f = [r for r in rq2_fact_records if int(r["num_qubits"]) == nq]
            factorial_by_scale[f"{nq}q"] = compute_factorial_2x2_effects(
                sub_f, metric="ideal_fidelity", seed=seed, n_boot=n_boot
            )

    factorial_2x2_summary: dict[str, Any] = {
        "by_metric": factorial_by_metric,
        "by_scale_ideal_fidelity": factorial_by_scale,
        "rq2_single_factor_controls": _build_rq2_single_factor_summary(rq2_ab_records, seed=seed, n_boot=n_boot),
    }

    regime_sweep_summary = _build_regime_sweep_summary(
        sweep_payload, records, rq2_fact_records, qiskit_records, seed=seed, n_boot=n_boot
    )
    p1_memetic_summary = _build_p1_memetic_summary(memetic_records, records, qiskit_records, seed=seed, n_boot=n_boot)

    spt_tuned_only = [
        r
        for r in sweep_payload.get("small_p_and_tuned_records", [])
        if str(r.get("method")) == "Tuned_CrossoverGA"
    ]
    stratified_permutation_global = _build_stratified_permutation_global(
        records, qiskit_records, memetic_records, spt_tuned_only, seed=seed
    )
    tost_equivalence_summary = _build_tost_equivalence_summary(
        records,
        qiskit_records,
        rq2_fact_records,
        rq2_ab_records,
        sweep_payload,
        memetic_records,
        margin=0.02,
        seed=seed,
        n_boot=n_boot,
    )
    dereplicated_deterministic_summary = summarize_dereplicated_deterministic_baselines(
        canon_records, qiskit_records, sparse_records
    )
    rq3_shared_noise_summary = compute_rq3_compactness_correlations(
        records, rq3_sn_payload, seed=seed, n_boot=n_boot
    )
    operator_diagnostics_summary = _build_operator_diagnostics_summary(
        op_diag_payload, records, rq2_ab_records, seed=seed, n_boot=n_boot
    )

    if runtime_suite_dirs is not None:
        active_suite_dirs: Sequence[Path] = runtime_suite_dirs
    elif base_dir.resolve() == (PROJECT_ROOT / "results" / "paper_natcomp").resolve():
        active_suite_dirs = DEFAULT_RUNTIME_SUITE_DIRS
    else:
        active_suite_dirs = ()

    runtime_rows = compute_runtime_table_all_methods(active_suite_dirs) if active_suite_dirs else []
    core_rt_by_m = {
        str(r["method"]): float(r["median_seconds"])
        for r in runtime_rows
        if str(r["suite"]) == "Etapa7_QSP_Benchmark"
    }
    core_ratios: dict[str, float] = {}
    if "OnePlusOneES" in core_rt_by_m and core_rt_by_m["OnePlusOneES"] > 0:
        for m_k, med_s in core_rt_by_m.items():
            core_ratios[f"{m_k}_vs_OnePlusOneES"] = float(med_s / core_rt_by_m["OnePlusOneES"])
    if "RandomSearch" in core_rt_by_m and core_rt_by_m["RandomSearch"] > 0:
        for m_k, med_s in core_rt_by_m.items():
            core_ratios[f"{m_k}_vs_RandomSearch"] = float(med_s / core_rt_by_m["RandomSearch"])

    runtime_all_methods_summary: dict[str, Any] = {
        "rows": runtime_rows,
        "total_runs": sum(int(r["n_runs"]) for r in runtime_rows),
        "total_cpu_seconds": float(sum(float(r["total_cpu_seconds"]) for r in runtime_rows)),
        "total_cpu_hours": float(sum(float(r["total_cpu_hours"]) for r in runtime_rows)),
        "core_median_runtime_ratios": core_ratios,
    }

    qiskit_pairing_mode = (
        str(qiskit_opt3_global[0]["qiskit_pairing_mode"])
        if qiskit_opt3_global
        else "none"
    )

    summary: dict[str, Any] = {
        "metadata": {
            "stage7_unique_runs": len(unique_records),
            "stage7_records": len(records),
            "qiskit_records": len(qiskit_records),
            "qiskit_pairing_mode": qiskit_pairing_mode,
            "stages_1_to_6_count": len(stages_1_to_6_summary),
            "metrics": list(METRICS),
            "available_metrics": list(available_metrics),
            "noiseless_metrics": list(NOISELESS_METRICS),
            "topology_metrics": list(TOPOLOGY_METRICS),
            "paired_method_comparison_count": len(PAIRED_METHOD_COMPARISONS),
            "median_diff_definition": "Delta Med(A, B) := median_i(A_i - B_i)",
            "bootstrap_seed": seed,
            "bootstrap_resamples": n_boot,
            "permutation_resamples": 10000,
            "tost_equivalence_margin": 0.02,
            "num_strata": len(descriptive_by_stratum),
        },
        "descriptive_by_stratum": descriptive_by_stratum,
        "descriptive_by_target": descriptive_by_target,
        "descriptive_by_scale": descriptive_by_scale,
        "descriptive_by_scale_topology": descriptive_by_scale_topology,
        "descriptive_global": descriptive_global,
        "shared_family_scale_trends": shared_family_scale_trends,
        "qiskit_baselines": qiskit_records,
        "qiskit_descriptive_summary": _build_qiskit_descriptive_summaries(qiskit_records, seed=seed, n_boot=n_boot),
        "paired_comparisons_by_stratum": paired_by_stratum,
        "paired_comparisons_by_target": paired_by_target,
        "paired_comparisons_by_scale": paired_by_scale,
        "paired_comparisons_by_scale_topology": paired_by_scale_topology,
        "paired_comparisons_by_topology": paired_by_topology,
        "paired_comparisons_global": paired_global,
        "qiskit_opt3_comparisons_by_stratum": qiskit_opt3_by_stratum,
        "qiskit_opt3_comparisons_by_target": qiskit_opt3_by_target,
        "qiskit_opt3_comparisons_by_scale": qiskit_opt3_by_scale,
        "qiskit_opt3_comparisons_by_scale_topology": qiskit_opt3_by_scale_topology,
        "qiskit_opt3_comparisons_by_topology": qiskit_opt3_by_topology,
        "qiskit_opt3_comparisons_global": qiskit_opt3_global,
        "topology_comparisons": topology_comparisons,
        "failure_modes": failure_modes,
        "stages_1_to_6_summary": stages_1_to_6_summary,
        "stages_1_to_6_mannwhitney": stages_1_to_6_mannwhitney,
        "stratified_permutation_global": stratified_permutation_global,
        "factorial_2x2_summary": factorial_2x2_summary,
        "regime_sweep_summary": regime_sweep_summary,
        "p1_memetic_summary": p1_memetic_summary,
        "tost_equivalence_summary": tost_equivalence_summary,
        "dereplicated_deterministic_summary": dereplicated_deterministic_summary,
        "rq3_shared_noise_summary": rq3_shared_noise_summary,
        "operator_diagnostics_summary": operator_diagnostics_summary,
        "runtime_all_methods_summary": runtime_all_methods_summary,
        "haar_generalization_summary": summarize_haar_generalization_panel(haar_payload) if haar_payload else {},
    }

    if canon_records:
        summary["analytic_canonical_summary"] = summarize_analytic_canonical_baselines(
            canon_records,
            seed=seed,
            n_boot=n_boot,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "statistical_summary.json"
    csv_path = output_dir / "statistical_summary.csv"
    latex_path = output_dir / "latex_tables.tex"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_csv_summary(descriptive_by_stratum, csv_path)
    latex_path.write_text(_generate_latex_tables(summary), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-scale non-parametric statistical analysis for GAES4QCO."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/paper_natcomp"),
        help="Directory containing benchmark JSONs and where consolidated statistical outputs will be written.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap & permutation RNG seed.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Number of bootstrap resamples.")
    args = parser.parse_args()

    results_dir: Path = args.results_dir
    run_statistical_analysis(
        stage7_path=results_dir / "stage7_noisy_evaluation.json",
        qiskit_path=results_dir / "qiskit_deterministic_baselines.json",
        stages_audit_path=results_dir / "stages_1_to_6_audit.json",
        output_dir=results_dir,
        seed=args.seed,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
