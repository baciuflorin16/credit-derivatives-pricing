# EUR Credit Term Structure, CDS Hazard-Rate Stripping & Multi-Name Gaussian Copula Pricing

End-to-end quantitative fixed-income and credit derivatives framework in Python covering:
1. **Risk-free EUR zero-coupon curve construction** via multi-start constrained Nelson–Siegel–Svensson (NSS) calibration and exact par-swap bootstrapping.
2. **Single-name CDS hazard-rate stripping** under an inhomogeneous Poisson process with piecewise-constant intensities and daily Riemann–Stieltjes protection leg integration.
3. **Multi-name credit basket pricing** of a 5-year first-to-default zero-recovery survival claim via an empirical rank-based Gaussian copula, chunked $10^7$-path Cholesky Monte Carlo, and semi-analytical Genz validation.

Valuation date: **19 November 2026** | Full technical write-up: [`report/credit_derivatives_report.pdf`](report/credit_derivatives_report.pdf)

---

## Key Quantitative Results

| Module | Headline Metric | Value | Validation / Benchmark |
| :--- | :--- | :--- | :--- |
| **1. EUR Zero-Coupon Curve** | NSS fit RMSE (18 quotes, 1M–30Y) | **2.64 bp** (`0.87 bp` on 2Y–30Y) | Exact par-swap check: `2.2e-16` |
| **1. EUR Zero-Coupon Curve** | Bootstrapped discount factors | $P(0,5) = 0.845895$, $P(0,30) = 0.391558$ | 34 nodes (`4` Euribor + `30` annual swaps) |
| **2. CDS Stripping (6 issuers)** | 5Y risk-neutral PD ($\mathrm{REC}=40\%$) | **3.87%** (Santander) – **15.91%** (Schaeffler) | Max repricing error: `3.3e-12 bp` (60 quotes) |
| **2. CDS Stripping (6 issuers)** | Credit triangle bias ($\Gamma(T)/T$ vs $s/\mathrm{LGD}$) | **+2–5%** at 5Y, **+11–19%** at 30Y | Explains flat-intensity bias on steep curves |
| **3. Multi-Name Basket (5 issuers)** | Fair Value ($P(0,5)=0.95$, $T=5\text{Y}$) | **0.817898 EUR** ($\mathrm{SE} = 1.04\times 10^{-4}$) | Genz exact: `0.817918 EUR` (`0.19 SE` diff) |
| **3. Multi-Name Basket (5 issuers)** | Dependence impact vs Independence $\Pi$ | **+11.9%** (`67%` of $[\Pi, C^+]$ range) | $\mathrm{FV}^\Pi = 0.7312$, $\mathrm{FV}^+ = 0.8609$ EUR |

---

## Methodology & Visual Diagnostics

### Part 1 — Risk-Free EUR Zero-Coupon Curve (`src/curve_bootstrap.py`)
- Calibrates the 6-parameter **Nelson–Siegel–Svensson** model to 18 EUR market quotes (4 Euribor money-market rates `1M–9M` + 14 annual par swap rates `1Y–30Y`) using **36-start SLSQP** subject to $\beta_0 > 0$, $\beta_0 + \beta_1 > 0$, and $\tau_1, \tau_2 \in [1/12, 30]$.
- Uses market Euribor quotes directly below 1Y ($P(0,T) = 1/(1 + L(0,T)T)$) and recursively bootstraps annual discount factors $P(0,1),\dots,P(0,30)$ from the smooth NSS par swap curve to machine precision (`2.2e-16`).

![NSS Calibration](figures/fig1_nss_calibration.png)
![Discount Curve and Zero Rates](figures/fig2_discount_and_zero_rates.png)

---

### Part 2 — CDS-Implied Default Probabilities (`src/cds_stripping.py`)
- Models default as the first jump of an inhomogeneous Poisson process with piecewise-constant intensity $\lambda_k$ across 10 quoted tenors (`0.5Y–30Y`) for 6 European corporate names (*Banco Santander, Eni, Lufthansa, Renault, Allianz, Schaeffler*).
- Interpolates the Part 1 discount curve log-linearly (piecewise-constant forward rates), prices quarterly premium legs and daily-grid Riemann–Stieltjes protection legs, and strips $\lambda_1,\dots,\lambda_{10}$ sequentially via **Brent's method** (`xtol = 1e-14`), achieving `3.3e-12 bp` max repricing error across all 60 quotes with strictly positive intensities (no arbitrage).

![CDS Spreads and Stripped Hazard Rates](figures/fig3_cds_spreads_and_hazard_rates.png)
![Risk-Neutral Survival and Default Probabilities](figures/fig4_survival_and_default_probs.png)

---

### Part 3 — Multi-Name Basket Pricing via Gaussian Copula (`src/basket_copula_mc.py`)
- Prices the 5-year survival payoff $\mathbf{1}_{\{\tau^1 > 5\}} = \prod_{i=1}^5 \mathbf{1}_{\{\tau_i > 5\}}$ on *Eni, Unicredit, Volkswagen, Allianz, Iberdrola* using 1,305 daily 5Y CDS observations (`2021–2026`).
- Estimates the 5×5 Gaussian copula correlation matrix $\hat{\mathbf{R}} \in [0.42, 0.90]$ (first eigenvalue explains `76.4%` of variance) via empirical rank pseudo-uniforms (`rank / (N + 1)` → $\Phi^{-1}$ → sample correlation), strictly invariant to recovery rate assumptions.
- Simulates $N = 10^7$ correlated default scenarios in memory-bounded batches via **Cholesky decomposition**, validated against **Genz's semi-analytical multivariate normal integration** (`0.817918 EUR`, within `0.19 SE`).
- Demonstrates mean-preserving tail fattening ($\mathbb{E}[N_5] = 0.2538$ under both independence and Gaussian copula): positive correlation lifts 0-default survival from `76.96%` to `86.09%` (making the contract *long default correlation*) while raising simultaneous 5-name default from `0.00002%` to `0.51%`.

![Copula Correlation Matrix and MC Convergence](figures/fig5_copula_matrix_and_convergence.png)
![Basket Survival and Default Counts](figures/fig6_pool_survival_and_default_counts.png)

---

## Repository Structure

```text
credit-derivatives-pricing/
├── README.md
├── LICENSE
├── requirements.txt
├── run_all.py                         # End-to-end CLI pipeline
├── src/
│   ├── curve_bootstrap.py             # Part 1: NSS calibration + swap bootstrap
│   ├── cds_stripping.py               # Part 2: Piecewise-constant CDS stripping
│   └── basket_copula_mc.py            # Part 3: Gaussian copula + 10M MC + Genz check
├── tests/
│   └── test_models.py                 # Self-contained pytest suite (no proprietary data required)
├── data/
│   └── README.md                      # Note on omitted market-data inputs
├── figures/                           # High-resolution diagnostic charts
└── report/
    └── credit_derivatives_report.pdf  # Complete quantitative report
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Run unit tests verifying all pricing invariants on synthetic data
pytest -v
```

To rerun the full pipeline and regenerate figures from local Excel inputs:

```bash
python run_all.py --market-data path/to/market_data.xlsx --cds-series path/to/cds_series.xlsx
```

---

## References

- Svensson, L. E. O. (1994). *Estimating and Interpreting Forward Interest Rates: Sweden 1992–1994*. NBER Working Paper No. 4871.
- Brigo, D., & Mercurio, F. (2006). *Interest Rate Models — Theory and Practice* (2nd ed.). Springer.
- O'Kane, D. (2008). *Modelling Single-name and Multi-name Credit Derivatives*. Wiley Finance.
- Li, D. X. (2000). *On Default Correlation: A Copula Function Approach*. Journal of Fixed Income, 9(4), 43–54.
- Genz, A. (1992). *Numerical Computation of Multivariate Normal Probabilities*. Journal of Computational and Graphical Statistics, 1(2), 141–149.

---

## Author

**Catalin Florin Baciu** — M.Sc. Quantitative Finance
