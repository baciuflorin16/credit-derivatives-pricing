"""Run the full 3-part credit derivatives pricing pipeline.

Usage:
    python run_all.py --market-data data/market_data.xlsx --cds-series data/CDS_time_series.xlsx
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.basket_copula_mc import plot_basket_diagnostics, run_basket_pricing
from src.cds_stripping import plot_cds_diagnostics, run_cds_stripping
from src.curve_bootstrap import plot_curve_diagnostics, run_curve_bootstrap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EUR curve bootstrap, CDS stripping, and Gaussian copula MC.")
    parser.add_argument("--market-data", type=Path, default=Path("data/market_data.xlsx"))
    parser.add_argument("--cds-series", type=Path, default=Path("data/CDS_time_series.xlsx"))
    parser.add_argument("--column", type=str, default="D", help="Column in 'swap curve' sheet (default: D).")
    parser.add_argument("--n-sim", type=int, default=10_000_000, help="Number of Monte Carlo paths.")
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Part 1: EUR Zero-Coupon Curve
    curve = run_curve_bootstrap(args.market_data, column=args.column)
    p05_boot = float(curve.P_nodes[curve.T_nodes == 5.0][0])
    p30_boot = float(curve.P_nodes[curve.T_nodes == 30.0][0])
    print("=== PART 1: EUR Zero-Coupon Term Structure ===")
    print(f"Valuation date : {curve.valuation_date.strftime('%Y-%m-%d')}")
    print(f"NSS parameters : {curve.params.round(6).tolist()}")
    print(f"NSS fit RMSE   : {curve.rmse_bp:.2f} bp (max abs residual: {abs(curve.residuals_bp).max():.2f} bp)")
    print(f"Par swap check : {curve.par_check_error:.2e}")
    print(f"P(0, 5)        : {p05_boot:.6f} | P(0, 30) : {p30_boot:.6f}\n")

    # Part 2: CDS Hazard-Rate Stripping
    cds = run_cds_stripping(args.market_data, curve.T_nodes, curve.P_nodes)
    pd5 = cds.repricing[cds.repricing["T_years"] == 5.0].set_index("Issuer")["Default_prob"] * 100.0
    print("=== PART 2: CDS-Implied Default Probabilities ===")
    print(f"Max repricing error : {cds.max_repricing_error_bp:.2e} bp (60 quotes)")
    print(f"5Y PD range         : {pd5.min():.2f}% ({pd5.idxmin()}) to {pd5.max():.2f}% ({pd5.idxmax()})\n")

    # Part 3: Multi-Name Gaussian Copula Pricing
    basket = run_basket_pricing(args.cds_series, n_sim=args.n_sim, p05_bootstrapped=p05_boot)
    lift_pct = (basket.exact_fv / basket.indep_fv - 1.0) * 100.0
    print("=== PART 3: Multi-Name Basket Survival Claim ===")
    print(f"Copula corr range   : [{basket.correlation_matrix.min():.2f}, {basket.correlation_matrix[basket.correlation_matrix < 0.9999].max():.2f}]")
    print(f"1st eigenvalue share: {basket.eigenvalues[-1] / len(basket.names) * 100.0:.1f}%")
    print(f"MC Fair Value       : {basket.mc_fv:.6f} EUR (SE = {basket.mc_se:.6f}, 95% CI = [{basket.mc_ci95[0]:.6f}, {basket.mc_ci95[1]:.6f}])")
    print(f"Exact Genz Value    : {basket.exact_fv:.6f} EUR (diff = {abs(basket.exact_fv - basket.mc_fv) / basket.mc_se:.2f} SE)")
    print(f"Benchmarks          : Independence = {basket.indep_fv:.6f} EUR | Comonotonic = {basket.comon_fv:.6f} EUR | Lift = +{lift_pct:.1f}%\n")

    if not args.no_plots:
        plot_curve_diagnostics(curve, args.figures_dir)
        plot_cds_diagnostics(cds, args.figures_dir)
        plot_basket_diagnostics(basket, args.figures_dir)
        print(f"Saved 6 publication-grade figures to {args.figures_dir}/")


if __name__ == "__main__":
    main()
