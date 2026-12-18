"""Part 1: Risk-free EUR zero-coupon curve construction.

Calibrates a six-parameter Nelson-Siegel-Svensson (NSS) model to money-market
Euribor and annual par swap quotes via multi-start SLSQP, then bootstraps the
34-node discount factor curve P(0, T) and implied zero rates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

EPS = 1e-6
START_TAUS = (1.0 / 12.0, 0.25, 1.0, 3.0, 10.0, 30.0)


@dataclass(frozen=True)
class CurveResult:
    """Calibrated NSS parameters and bootstrapped EUR zero-coupon curve."""

    valuation_date: pd.Timestamp
    tenors_mkt: np.ndarray
    rates_mkt: np.ndarray
    params: np.ndarray
    residuals_bp: np.ndarray
    rmse_bp: float
    T_nodes: np.ndarray
    P_nodes: np.ndarray
    swap_rates_nss: np.ndarray
    par_check_error: float
    table: pd.DataFrame


def tenor_to_years(label: str) -> float:
    """Convert tenor strings such as '3M' or '10Y' into year fractions."""
    clean = str(label).strip().upper()
    if clean.endswith("M"):
        return int(clean[:-1]) / 12.0
    if clean.endswith("Y"):
        return float(clean[:-1])
    raise ValueError(f"Unsupported tenor format: {label!r}")


def load_swap_curve(filepath: str | Path, column: str = "D") -> tuple[list[str], np.ndarray, np.ndarray, pd.Timestamp]:
    """Read money-market and par swap quotes from the 'swap curve' Excel sheet."""
    sheet = pd.read_excel(filepath, sheet_name="swap curve", header=None)
    col_idx = ord(column.upper()) - ord("A")
    labels = sheet.iloc[3:, 0].tolist()
    tenors = np.array([tenor_to_years(lbl) for lbl in labels], dtype=float)
    rates = sheet.iloc[3:, col_idx].to_numpy(dtype=float)
    valuation_date = pd.Timestamp(sheet.iloc[0, col_idx])
    return labels, tenors, rates, valuation_date


def nss(T: np.ndarray | float, b0: float, b1: float, b2: float, b3: float, tau1: float, tau2: float) -> np.ndarray:
    """Evaluate the Nelson-Siegel-Svensson parametric rate curve (in %)."""
    T_arr = np.asarray(T, dtype=float)
    x1 = T_arr / tau1
    x2 = T_arr / tau2
    f1 = (1.0 - np.exp(-x1)) / x1
    f2 = (1.0 - np.exp(-x2)) / x2
    return b0 + b1 * f1 + b2 * (f1 - np.exp(-x1)) + b3 * (f2 - np.exp(-x2))


def calibrate_nss(T: np.ndarray, rates: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Fit NSS parameters by constrained nonlinear least squares (36-start SLSQP).

    Enforces b0 >= eps, b0 + b1 >= eps, and tau1, tau2 in [T[0], T[-1]].
    """
    objective = lambda p: float(np.sum((nss(T, *p) - rates) ** 2))
    bounds = [
        (eps, None),
        (None, None),
        (None, None),
        (None, None),
        (float(T[0]), float(T[-1])),
        (float(T[0]), float(T[-1])),
    ]
    constraint = {"type": "ineq", "fun": lambda p: p[0] + p[1] - eps}

    best = None
    for t1 in START_TAUS:
        for t2 in START_TAUS:
            x0 = [float(rates[-1]), float(rates[0] - rates[-1]), 0.0, 0.0, t1, t2]
            res = minimize(
                objective,
                x0,
                method="SLSQP",
                bounds=bounds,
                constraints=[constraint],
                options={"ftol": 1e-14, "maxiter": 10_000},
            )
            if res.success and (best is None or res.fun < best.fun):
                best = res

    if best is None:
        raise RuntimeError("NSS calibration failed to converge from all 36 starting points.")
    return best.x


def bootstrap_discount_curve(
    T_mkt: np.ndarray,
    rates: np.ndarray,
    params: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the 34-node discount curve P(0, T) from money-market quotes and NSS swaps.

    Sub-annual maturities (< 1Y) invert simple money-market compounding directly:
        P(0, T) = 1 / (1 + L(0, T) * T)
    Annual maturities (1Y..30Y) apply the exact recursive par-swap bootstrap:
        P(0, T_n) = (1 - S_n * sum_{i=1}^{n-1} P(0, T_i)) / (1 + S_n)
    """
    short_mask = T_mkt < 1.0
    P_short = 1.0 / (1.0 + (rates[short_mask] / 100.0) * T_mkt[short_mask])

    T_swap = np.arange(1, 31, dtype=float)
    S = nss(T_swap, *params) / 100.0
    P_swap = np.zeros(len(T_swap), dtype=float)
    for n in range(len(T_swap)):
        P_swap[n] = (1.0 - S[n] * P_swap[:n].sum()) / (1.0 + S[n])

    return np.r_[T_mkt[short_mask], T_swap], np.r_[P_short, P_swap], S


def build_curve_table(T: np.ndarray, P: np.ndarray, S: np.ndarray) -> pd.DataFrame:
    """Compute implied simple (< 1Y), annual (>= 1Y), and continuous zero rates."""
    zero_market = np.where(T < 1.0, (1.0 / P - 1.0) / T, P ** (-1.0 / T) - 1.0)
    swap_col = np.r_[np.full(int((T < 1.0).sum()), np.nan), S * 100.0]
    return pd.DataFrame(
        {
            "T_years": T,
            "NSS_swap_rate_pct": swap_col,
            "P_0_T": P,
            "Zero_rate_market_pct": zero_market * 100.0,
            "Zero_rate_cont_pct": -np.log(P) / T * 100.0,
        }
    )


def run_curve_bootstrap(filepath: str | Path, column: str = "D") -> CurveResult:
    """Execute Part 1 end to end and return all calibrated objects and diagnostics."""
    _, T_mkt, rates, val_date = load_swap_curve(filepath, column=column)
    params = calibrate_nss(T_mkt, rates)
    residuals_bp = (nss(T_mkt, *params) - rates) * 100.0
    rmse_bp = float(np.sqrt(np.mean(residuals_bp**2)))
    T_nodes, P_nodes, S = bootstrap_discount_curve(T_mkt, rates, params)
    P_swap = P_nodes[T_nodes >= 1.0]
    par_check = float(np.max(np.abs(S * np.cumsum(P_swap) + P_swap - 1.0)))
    table = build_curve_table(T_nodes, P_nodes, S)
    return CurveResult(
        valuation_date=val_date,
        tenors_mkt=T_mkt,
        rates_mkt=rates,
        params=params,
        residuals_bp=residuals_bp,
        rmse_bp=rmse_bp,
        T_nodes=T_nodes,
        P_nodes=P_nodes,
        swap_rates_nss=S,
        par_check_error=par_check,
        table=table,
    )


def plot_curve_diagnostics(result: CurveResult, output_dir: str | Path) -> list[Path]:
    """Save publication-grade Part 1 figures into output_dir."""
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

    # Figure 1: NSS calibration & residuals
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.3, 1.0]}
    )
    t_grid = np.linspace(result.tenors_mkt[0], 30.0, 400)
    ax1.plot(t_grid, nss(t_grid, *result.params), color="#1f5a99", lw=2.0, label="Calibrated NSS curve")
    ax1.scatter(result.tenors_mkt, result.rates_mkt, color="#d95f02", s=34, zorder=4, label="Market quotes (18)")
    ax1.set_ylabel("Rate (%)")
    ax1.set_title(
        f"EUR Euribor-Swap Term Structure — NSS Calibration ({result.valuation_date.strftime('%d %b %Y')})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.legend(frameon=False)

    ax2.bar(result.tenors_mkt, result.residuals_bp, width=0.42, color="#d95f02", alpha=0.85)
    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.set_ylabel("Residual (bp)")
    ax2.set_xlabel("Maturity T (years)")
    fig.tight_layout()
    p1 = out / "fig1_nss_calibration.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # Figure 2: Zero-coupon discount factors & Par vs Zero rates
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(np.r_[0.0, result.T_nodes], np.r_[1.0, result.P_nodes], "-o", ms=3.5, lw=1.8, color="#1f5a99")
    ax1.set_title("Bootstrapped Zero-Coupon Curve P(0, T)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Maturity T (years)")
    ax1.set_ylabel("Discount factor P(0, T)")

    ax2.plot(
        result.table["T_years"],
        result.table["Zero_rate_market_pct"],
        "-o",
        ms=3.2,
        lw=1.7,
        color="#1f5a99",
        label="Implied zero rate (L < 1Y, R ≥ 1Y)",
    )
    swap_rows = result.table.dropna(subset=["NSS_swap_rate_pct"])
    ax2.plot(
        swap_rows["T_years"],
        swap_rows["NSS_swap_rate_pct"],
        "-s",
        ms=3.0,
        lw=1.4,
        color="#d95f02",
        label="Par swap rate sw(0, T)",
    )
    ax2.set_title("Implied Zero Rates vs Par Swap Rates", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Maturity T (years)")
    ax2.set_ylabel("Rate (%)")
    ax2.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    p2 = out / "fig2_discount_and_zero_rates.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    return saved
