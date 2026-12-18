"""Part 2: CDS-implied piecewise-constant hazard-rate stripping.

Extracts risk-neutral default intensities lambda_k, survival probabilities Q(tau > t),
and default probabilities Q(tau <= t) for six European corporate issuers using an
inhomogeneous Poisson process with piecewise-constant hazard rates and Brent's method.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

RECOVERY = 0.40
PREMIUM_FREQ = 4
PROTECTION_DT = 1.0 / 365.0


@dataclass(frozen=True)
class CDSStrippingResult:
    """Stripped hazard rates, survival/default curves, and exact repricing diagnostics."""

    valuation_date: pd.Timestamp
    names: list[str]
    maturities: np.ndarray
    spreads_dec: np.ndarray
    intensities: dict[str, np.ndarray]
    grid: np.ndarray
    survival: dict[str, np.ndarray]
    repricing: pd.DataFrame
    max_repricing_error_bp: float


def make_loglinear_discount(T_zc: np.ndarray, P_zc: np.ndarray) -> Callable[[np.ndarray | float], np.ndarray]:
    """Return a log-linear interpolator for P(0, t) anchored at P(0, 0) = 1."""
    T_nodes = np.r_[0.0, T_zc]
    lnP_nodes = np.r_[0.0, np.log(P_zc)]

    def discount(t: np.ndarray | float) -> np.ndarray:
        return np.exp(np.interp(t, T_nodes, lnP_nodes))

    return discount


def survival_prob(t: np.ndarray | float, lambdas: np.ndarray | list[float], maturities: np.ndarray) -> np.ndarray:
    """Evaluate Q(tau > t) = exp(-Gamma(t)) for piecewise-constant hazard rates.

    lambda_k applies on ]T_{k-1}, T_k], with the last intensity extending to infinity.
    """
    t_arr = np.asarray(t, dtype=float)
    starts = np.r_[0.0, maturities[:-1]]
    gamma = np.zeros_like(t_arr, dtype=float)
    n_lam = len(lambdas)
    for k in range(n_lam):
        end = float(maturities[k]) if k < n_lam - 1 else np.inf
        gamma += lambdas[k] * np.clip(np.minimum(t_arr, end) - starts[k], 0.0, None)
    return np.exp(-gamma)


def cds_legs(
    T: float,
    lambdas: np.ndarray | list[float],
    maturities: np.ndarray,
    discount_fn: Callable[[np.ndarray | float], np.ndarray],
    lgd: float = 1.0 - RECOVERY,
    freq: int = PREMIUM_FREQ,
    dt: float = PROTECTION_DT,
    premium_survival: str = "current",
) -> tuple[float, float]:
    """Compute unit-spread premium leg and protection leg for a CDS maturing at T."""
    t_pay = np.arange(1, int(round(T * freq)) + 1, dtype=float) / freq
    if premium_survival == "prev":
        q_prem = survival_prob(t_pay - 1.0 / freq, lambdas, maturities)
    elif premium_survival == "current":
        q_prem = survival_prob(t_pay, lambdas, maturities)
    else:
        raise ValueError(f"Unsupported premium_survival={premium_survival!r}; use 'current' or 'prev'.")

    premium_leg = float(np.sum(discount_fn(t_pay) / freq * q_prem))

    n_steps = int(np.ceil(T / dt))
    u = np.linspace(0.0, T, n_steps + 1)
    q_grid = survival_prob(u, lambdas, maturities)
    midpoints = 0.5 * (u[:-1] + u[1:])
    protection_leg = float(lgd * np.sum(discount_fn(midpoints) * (q_grid[:-1] - q_grid[1:])))
    return premium_leg, protection_leg


def strip_hazard_rates(
    spread_vec: np.ndarray,
    maturities: np.ndarray,
    discount_fn: Callable[[np.ndarray | float], np.ndarray],
    lgd: float = 1.0 - RECOVERY,
    freq: int = PREMIUM_FREQ,
    dt: float = PROTECTION_DT,
    premium_survival: str = "current",
) -> np.ndarray:
    """Sequentially strip piecewise-constant intensities lambda_1..lambda_K via Brent's method."""
    lambdas: list[float] = []
    for k, T_k in enumerate(maturities):
        s_k = float(spread_vec[k])

        def residual(x: float) -> float:
            prem, prot = cds_legs(
                float(T_k),
                lambdas + [x],
                maturities,
                discount_fn,
                lgd=lgd,
                freq=freq,
                dt=dt,
                premium_survival=premium_survival,
            )
            return s_k * prem - prot

        lam_k = float(brentq(residual, -0.5, 5.0, xtol=1e-14))
        lambdas.append(lam_k)
    return np.array(lambdas, dtype=float)


def load_cds_quotes(filepath: str | Path) -> tuple[pd.Timestamp, list[str], np.ndarray, np.ndarray]:
    """Read quoted CDS spreads (converted from bp to decimals) from 'CDS spread_2026'."""
    sheet = pd.read_excel(filepath, sheet_name="CDS spread_2026", header=None)
    val_date = pd.Timestamp(sheet.iloc[0, 1])
    names = [str(n).strip() for n in sheet.iloc[1, 2:]]
    maturities = sheet.iloc[2:12, 1].to_numpy(dtype=float)
    spreads_dec = sheet.iloc[2:12, 2:].to_numpy(dtype=float) / 1e4
    return val_date, names, maturities, spreads_dec


def run_cds_stripping(
    filepath: str | Path,
    T_zc: np.ndarray,
    P_zc: np.ndarray,
    recovery: float = RECOVERY,
    premium_survival: str = "current",
) -> CDSStrippingResult:
    """Execute Part 2 end to end for all quoted issuers."""
    lgd = 1.0 - recovery
    val_date, names, maturities, spreads_dec = load_cds_quotes(filepath)
    discount_fn = make_loglinear_discount(T_zc, P_zc)

    grid = np.r_[0.5, np.arange(1, 31, dtype=float)]
    intensities: dict[str, np.ndarray] = {}
    survival: dict[str, np.ndarray] = {}
    rows: list[dict[str, float | str]] = []

    for j, name in enumerate(names):
        lam = strip_hazard_rates(
            spreads_dec[:, j],
            maturities,
            discount_fn,
            lgd=lgd,
            premium_survival=premium_survival,
        )
        intensities[name] = lam
        survival[name] = survival_prob(grid, lam, maturities)

        for k, T_k in enumerate(maturities):
            prem, prot = cds_legs(
                float(T_k),
                lam,
                maturities,
                discount_fn,
                lgd=lgd,
                premium_survival=premium_survival,
            )
            model_spread = prot / prem
            q_surv = float(survival_prob(float(T_k), lam, maturities))
            rows.append(
                {
                    "Issuer": name,
                    "T_years": float(T_k),
                    "Market_spread_bp": float(spreads_dec[k, j] * 1e4),
                    "Model_spread_bp": float(model_spread * 1e4),
                    "Repricing_error_bp": float((model_spread - spreads_dec[k, j]) * 1e4),
                    "Lambda_bp": float(lam[k] * 1e4),
                    "Credit_triangle_bp": float(spreads_dec[k, j] / lgd * 1e4),
                    "Avg_intensity_bp": float(-np.log(q_surv) / float(T_k) * 1e4),
                    "Survival_prob": q_surv,
                    "Default_prob": 1.0 - q_surv,
                }
            )

    repricing_df = pd.DataFrame(rows)
    max_err = float(repricing_df["Repricing_error_bp"].abs().max())
    return CDSStrippingResult(
        valuation_date=val_date,
        names=names,
        maturities=maturities,
        spreads_dec=spreads_dec,
        intensities=intensities,
        grid=grid,
        survival=survival,
        repricing=repricing_df,
        max_repricing_error_bp=max_err,
    )


def plot_cds_diagnostics(result: CDSStrippingResult, output_dir: str | Path) -> list[Path]:
    """Save publication-grade Part 2 figures into output_dir."""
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

    colors = ["#1f77b4", "#ff7f0e", "#17becf", "#e6ab02", "#e377c2", "#2ca02c"]

    # Figure 3: Market CDS spreads & stripped piecewise-constant intensities
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    t_step = np.r_[0.0, result.maturities]
    for j, name in enumerate(result.names):
        c = colors[j % len(colors)]
        ax1.plot(result.maturities, result.spreads_dec[:, j] * 1e4, "-o", ms=3.5, lw=1.7, color=c, label=name)
        lam_bp = result.intensities[name] * 1e4
        ax2.step(t_step, np.r_[lam_bp[0], lam_bp], where="pre", lw=1.7, color=c, label=name)

    ax1.set_title("Market CDS Spreads", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Maturity T (years)")
    ax1.set_ylabel("CDS spread (bp)")

    ax2.set_title("Stripped Piecewise-Constant Hazard Rates", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("t (years)")
    ax2.set_ylabel("Hazard rate λ(t) (bp/year)")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    p1 = out / "fig3_cds_spreads_and_hazard_rates.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # Figure 4: Risk-neutral survival and default probabilities
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    t_fine = np.linspace(0.0, 30.0, 301)
    for j, name in enumerate(result.names):
        c = colors[j % len(colors)]
        q_s = survival_prob(t_fine, result.intensities[name], result.maturities)
        ax1.plot(t_fine, q_s, lw=1.8, color=c, label=name)
        ax2.plot(t_fine, 1.0 - q_s, lw=1.8, color=c, label=name)

    ax1.set_title("Risk-Neutral Survival Probability Q(τ > t)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("t (years)")
    ax1.set_ylabel("Q(τ > t)")
    ax1.set_ylim(0.1, 1.03)

    ax2.set_title("Risk-Neutral Default Probability Q(τ ≤ t)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("t (years)")
    ax2.set_ylabel("Q(τ ≤ t)")
    ax2.set_ylim(-0.02, 0.90)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    p2 = out / "fig4_survival_and_default_probs.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    return saved
