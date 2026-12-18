"""Part 3: Multi-name credit derivative pricing via an empirical Gaussian copula.

Prices a 5-year first-to-default zero-recovery survival claim on five European
issuers using rank-based Gaussian copula estimation, credit-triangle marginals,
chunked Monte Carlo simulation (10^7 paths), and semi-analytical Genz validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm

RECOVERY = 0.40
P05_DEFAULT = 0.95
MATURITY = 5.0
N_SIM_DEFAULT = 10_000_000
BATCH_SIZE = 1_000_000
SEED_DEFAULT = 2026


@dataclass(frozen=True)
class BasketPricingResult:
    """Outputs of Gaussian copula estimation, Monte Carlo pricing, and exact checks."""

    names: list[str]
    spreads_df: pd.DataFrame
    correlation_matrix: np.ndarray
    eigenvalues: np.ndarray
    lambdas: np.ndarray
    survival_5y: np.ndarray
    default_5y: np.ndarray
    mc_default_freq: np.ndarray
    mc_pool_survival: float
    mc_fv: float
    mc_se: float
    mc_ci95: tuple[float, float]
    exact_pool_survival: float
    exact_fv: float
    indep_pool_survival: float
    indep_fv: float
    comon_pool_survival: float
    comon_fv: float
    dist_copula: np.ndarray
    dist_indep: np.ndarray
    pool_curve: pd.DataFrame
    conv_scenarios: np.ndarray
    conv_means: np.ndarray
    conv_bands: np.ndarray
    sensitivity: pd.DataFrame


def load_cds_time_series(filepath: str | Path) -> tuple[list[str], pd.DataFrame]:
    """Read daily 5Y CDS spread time series from Excel and sort chronologically."""
    raw = pd.read_excel(filepath, header=None)
    names = [str(x).strip() for x in raw.iloc[0, 1:].tolist()]
    spreads = raw.iloc[8:, 1:].astype(float).copy()
    spreads.columns = names
    spreads.index = pd.DatetimeIndex(pd.to_datetime(raw.iloc[8:, 0]), name="Date")
    spreads = spreads.sort_index()
    return names, spreads


def estimate_gaussian_copula(spreads_bp: pd.DataFrame, recovery: float = RECOVERY, horizon: float = MATURITY) -> np.ndarray:
    """Estimate the Gaussian copula correlation matrix in three rank-invariant steps."""
    pd_series = 1.0 - np.exp(-horizon * spreads_bp / 1e4 / (1.0 - recovery))
    pseudo_u = pd_series.rank() / (len(pd_series) + 1.0)
    normal_scores = norm.ppf(pseudo_u.to_numpy(dtype=float))
    return np.corrcoef(normal_scores, rowvar=False)


def calibrate_constant_marginals(
    latest_spreads_bp: np.ndarray,
    recovery: float = RECOVERY,
    maturity: float = MATURITY,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrate constant hazard rates via the credit triangle and compute 5Y marginals."""
    lambdas = np.asarray(latest_spreads_bp, dtype=float) / 1e4 / (1.0 - recovery)
    survival = np.exp(-lambdas * maturity)
    default = 1.0 - survival
    return lambdas, survival, default


def exact_gaussian_survival(survival: np.ndarray, corr: np.ndarray, seed: int = SEED_DEFAULT) -> float:
    """Semi-analytical survival probability C_R(S_1, ..., S_n) via Genz integration."""
    multivariate_normal.random_state = np.random.default_rng(seed)
    return float(
        multivariate_normal.cdf(
            norm.ppf(survival),
            mean=np.zeros(len(survival)),
            cov=corr,
            maxpts=10_000_000,
            abseps=1e-10,
            releps=1e-10,
        )
    )


def independent_default_count_dist(default_probs: np.ndarray) -> np.ndarray:
    """Exact Poisson-binomial distribution of N_5 under independence via convolution."""
    dist = np.array([1.0], dtype=float)
    for q in default_probs:
        dist = np.convolve(dist, [1.0 - float(q), float(q)])
    return dist


def run_basket_pricing(
    filepath: str | Path,
    recovery: float = RECOVERY,
    p05: float = P05_DEFAULT,
    maturity: float = MATURITY,
    n_sim: int = N_SIM_DEFAULT,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED_DEFAULT,
    p05_bootstrapped: float | None = None,
) -> BasketPricingResult:
    """Execute Part 3 end to end: copula estimation, 10^7 MC, Genz check, and sensitivity."""
    names, spreads_df = load_cds_time_series(filepath)
    n_names = len(names)

    corr = estimate_gaussian_copula(spreads_df, recovery=recovery, horizon=maturity)
    eigvals = np.sort(np.linalg.eigvalsh(corr))

    latest_spreads = spreads_df.iloc[-1].to_numpy(dtype=float)
    lambdas, survival, default = calibrate_constant_marginals(latest_spreads, recovery=recovery, maturity=maturity)

    # Chunked Cholesky Monte Carlo
    chol = np.linalg.cholesky(corr)
    rng = np.random.default_rng(seed)
    tau1 = np.empty(n_sim, dtype=float)
    n_def = np.empty(n_sim, dtype=np.int8)
    def_counts = np.zeros(n_names, dtype=np.int64)

    for start in range(0, n_sim, batch_size):
        m = min(batch_size, n_sim - start)
        z = rng.standard_normal((m, n_names))
        u = norm.cdf(z @ chol.T)
        tau = -np.log(1.0 - u) / lambdas
        is_def = tau <= maturity
        tau1[start : start + m] = tau.min(axis=1)
        n_def[start : start + m] = is_def.sum(axis=1)
        def_counts += is_def.sum(axis=0)

    mc_default_freq = def_counts / n_sim
    surv_indicators = tau1 > maturity
    mc_p = float(np.mean(surv_indicators))
    mc_fv = p05 * mc_p
    mc_se = p05 * float(np.sqrt(mc_p * (1.0 - mc_p) / n_sim))
    mc_ci95 = (mc_fv - 1.96 * mc_se, mc_fv + 1.96 * mc_se)

    # Semi-analytical exact check & Frechet-Hoeffding benchmarks
    exact_p = exact_gaussian_survival(survival, corr, seed=seed)
    exact_fv = p05 * exact_p
    indep_p = float(np.prod(survival))
    indep_fv = p05 * indep_p
    comon_p = float(np.min(survival))
    comon_fv = p05 * comon_p

    # Default-count distributions
    dist_copula = np.bincount(n_def, minlength=n_names + 1) / n_sim
    dist_indep = independent_default_count_dist(default)

    # Pool survival curve over [0, 10Y]
    t_grid = np.linspace(0.0, 2.0 * maturity, 201)
    tau1_sorted = np.sort(tau1)
    pool_mc = 1.0 - np.searchsorted(tau1_sorted, t_grid, side="right") / n_sim
    pool_curve = pd.DataFrame(
        {
            "t_years": t_grid,
            "Comonotonic_C_plus": np.exp(-lambdas.max() * t_grid),
            "Gaussian_copula_MC": pool_mc,
            "Independence_Pi": np.exp(-lambdas.sum() * t_grid),
        }
    )

    # Convergence trace across log-spaced scenario counts
    conv_n = np.unique(np.geomspace(min(1_000, n_sim), n_sim, 300).astype(int))
    cum_surv = np.cumsum(surv_indicators)
    conv_p = cum_surv[conv_n - 1] / conv_n
    conv_means = p05 * conv_p
    conv_bands = 1.96 * p05 * np.sqrt(conv_p * (1.0 - conv_p) / conv_n)

    # Sensitivity table (exact semi-analytical)
    sens_rows = [{"Scenario": "Base case (REC=40%, P(0,5)=0.95)", "FV_EUR": exact_fv, "Change_pct": 0.0}]
    for rec_alt in (0.30, 0.50):
        _, s_alt, _ = calibrate_constant_marginals(latest_spreads, recovery=rec_alt, maturity=maturity)
        fv_alt = p05 * exact_gaussian_survival(s_alt, corr, seed=seed)
        sens_rows.append(
            {
                "Scenario": f"REC = {int(rec_alt * 100)}%",
                "FV_EUR": fv_alt,
                "Change_pct": (fv_alt / exact_fv - 1.0) * 100.0,
            }
        )
    if p05_bootstrapped is not None:
        fv_disc = p05_bootstrapped * exact_p
        sens_rows.append(
            {
                "Scenario": f"Bootstrapped P(0,5) = {p05_bootstrapped:.4f}",
                "FV_EUR": fv_disc,
                "Change_pct": (fv_disc / exact_fv - 1.0) * 100.0,
            }
        )
    sensitivity_df = pd.DataFrame(sens_rows)

    return BasketPricingResult(
        names=names,
        spreads_df=spreads_df,
        correlation_matrix=corr,
        eigenvalues=eigvals,
        lambdas=lambdas,
        survival_5y=survival,
        default_5y=default,
        mc_default_freq=mc_default_freq,
        mc_pool_survival=mc_p,
        mc_fv=mc_fv,
        mc_se=mc_se,
        mc_ci95=mc_ci95,
        exact_pool_survival=exact_p,
        exact_fv=exact_fv,
        indep_pool_survival=indep_p,
        indep_fv=indep_fv,
        comon_pool_survival=comon_p,
        comon_fv=comon_fv,
        dist_copula=dist_copula,
        dist_indep=dist_indep,
        pool_curve=pool_curve,
        conv_scenarios=conv_n,
        conv_means=conv_means,
        conv_bands=conv_bands,
        sensitivity=sensitivity_df,
    )


def plot_basket_diagnostics(result: BasketPricingResult, output_dir: str | Path) -> list[Path]:
    """Save publication-grade Part 3 figures into output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 160,
        }
    )

    # Figure 5: Correlation heatmap & Monte Carlo convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.0, 1.25]})
    im = ax1.imshow(result.correlation_matrix, cmap="Blues", vmin=0.35, vmax=1.0)
    ax1.set_xticks(range(len(result.names)))
    ax1.set_yticks(range(len(result.names)))
    ax1.set_xticklabels(result.names, rotation=32, ha="right", fontsize=8.5)
    ax1.set_yticklabels(result.names, fontsize=8.5)
    ax1.grid(False)
    for i in range(len(result.names)):
        for j in range(len(result.names)):
            val = result.correlation_matrix[i, j]
            ax1.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color="white" if val > 0.72 else "#111111",
                fontsize=8.5,
                fontweight="bold" if i == j else "normal",
            )
    ax1.set_title("Empirical Gaussian Copula Matrix R", fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    ax2.fill_between(
        result.conv_scenarios,
        result.conv_means - result.conv_bands,
        result.conv_means + result.conv_bands,
        color="#9ecae1",
        alpha=0.55,
        label="95% confidence band",
    )
    ax2.plot(result.conv_scenarios, result.conv_means, color="#1f5a99", lw=1.7, label="Monte Carlo estimate")
    ax2.axhline(result.exact_fv, color="#222222", lw=1.2, ls="--", label=f"Semi-analytical ({result.exact_fv:.4f} EUR)")
    ax2.set_xscale("log")
    ax2.set_ylim(0.80, 0.85)
    ax2.set_xlabel("Number of Monte Carlo scenarios N")
    ax2.set_ylabel("Fair Value (EUR)")
    ax2.set_title("Monte Carlo Convergence vs Genz Exact Value", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    p1 = out / "fig5_copula_matrix_and_convergence.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # Figure 6: Pool survival curve & Default count distribution (log scale)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    pc = result.pool_curve
    ax1.plot(pc["t_years"], pc["Comonotonic_C_plus"], color="#2ca02c", lw=1.8, label="Comonotonic C⁺ (upper bound)")
    ax1.plot(pc["t_years"], pc["Gaussian_copula_MC"], color="#1f5a99", lw=2.0, label="Gaussian copula (MC)")
    ax1.plot(pc["t_years"], pc["Independence_Pi"], color="#d95f02", lw=1.8, label="Independence Π")
    ax1.scatter([5.0], [result.mc_pool_survival], color="#1f5a99", s=40, zorder=5)
    ax1.annotate(
        f"Q(τ¹ > 5) = {result.mc_pool_survival:.4f}",
        xy=(5.0, result.mc_pool_survival),
        xytext=(5.7, 0.94),
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.9},
        fontsize=8.5,
    )
    ax1.set_title("Basket Zero-Default Survival Q(τ¹ > t)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("t (years)")
    ax1.set_ylabel("Q(τ¹ > t)")
    ax1.set_ylim(0.55, 1.03)
    ax1.legend(frameon=False, fontsize=8.5)

    k_vals = np.arange(len(result.dist_copula))
    width = 0.36
    ax2.bar(k_vals - width / 2, result.dist_copula * 100.0, width=width, color="#1f5a99", label="Gaussian copula (MC)")
    ax2.bar(k_vals + width / 2, result.dist_indep * 100.0, width=width, color="#d95f02", label="Independence Π")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-5, 250.0)
    ax2.set_xticks(k_vals)
    ax2.set_xlabel("Number of defaults within 5 years (N₅)")
    ax2.set_ylabel("Probability (%, log scale)")
    ax2.set_title("Default-Count Distribution (E[N₅] = 0.2538)", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    p2 = out / "fig6_pool_survival_and_default_counts.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    return saved
