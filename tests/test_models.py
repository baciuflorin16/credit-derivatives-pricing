"""Unit tests verifying core quantitative invariants without proprietary market data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.basket_copula_mc import (
    calibrate_constant_marginals,
    estimate_gaussian_copula,
    exact_gaussian_survival,
    independent_default_count_dist,
)
from src.cds_stripping import cds_legs, make_loglinear_discount, strip_hazard_rates, survival_prob
from src.curve_bootstrap import bootstrap_discount_curve, calibrate_nss, nss


def test_nss_and_par_swap_bootstrap_exact() -> None:
    T_mkt = np.array([1 / 12, 0.25, 0.5, 0.75, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30], dtype=float)
    true_params = (2.8, -0.3, 1.4, 0.6, 5.0, 1.5)
    rates = nss(T_mkt, *true_params)

    fitted = calibrate_nss(T_mkt, rates)
    assert fitted[0] > 0.0
    assert fitted[0] + fitted[1] > 0.0
    assert np.max(np.abs(nss(T_mkt, *fitted) - rates)) < 1e-4

    T_nodes, P_nodes, S = bootstrap_discount_curve(T_mkt, rates, fitted)
    assert len(T_nodes) == 34
    assert np.all(np.diff(P_nodes) < 0.0)

    P_swap = P_nodes[T_nodes >= 1.0]
    par_err = float(np.max(np.abs(S * np.cumsum(P_swap) + P_swap - 1.0)))
    assert par_err < 1e-14


def test_cds_stripping_exact_repricing_and_flat_credit_triangle() -> None:
    T_zc = np.r_[np.array([1 / 12, 0.25, 0.5, 0.75]), np.arange(1, 31, dtype=float)]
    P_zc = np.exp(-0.03 * T_zc)
    discount_fn = make_loglinear_discount(T_zc, P_zc)

    mats = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0], dtype=float)
    spreads_dec = np.array([30.0, 40.0, 55.0, 70.0, 95.0, 115.0, 130.0]) / 1e4
    lgd = 0.60

    lambdas = strip_hazard_rates(spreads_dec, mats, discount_fn, lgd=lgd)
    assert np.all(lambdas > 0.0)

    for k, T_k in enumerate(mats):
        prem, prot = cds_legs(float(T_k), lambdas, mats, discount_fn, lgd=lgd)
        assert abs((prot / prem - spreads_dec[k]) * 1e4) < 1e-10

    # Flat spread curve should closely match the credit triangle s / LGD
    flat_spread = np.full_like(mats, 0.0120)
    flat_lam = strip_hazard_rates(flat_spread, mats, discount_fn, lgd=lgd)
    assert np.max(np.abs(flat_lam - 0.0120 / lgd)) < 5e-4
    assert 0.0 < float(survival_prob(5.0, flat_lam, mats)) < 1.0


def test_gaussian_copula_rank_invariance_to_recovery() -> None:
    rng = np.random.default_rng(42)
    z = rng.standard_normal((400, 5))
    factor = rng.standard_normal((400, 1))
    spreads = pd.DataFrame(60.0 * np.exp(0.25 * (0.7 * factor + 0.7 * z)), columns=list("ABCDE"))

    r30 = estimate_gaussian_copula(spreads, recovery=0.30)
    r40 = estimate_gaussian_copula(spreads, recovery=0.40)
    r50 = estimate_gaussian_copula(spreads, recovery=0.50)

    assert np.allclose(r30, r40, atol=1e-14)
    assert np.allclose(r40, r50, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(r40) > 0.0)


def test_exact_gaussian_survival_within_frechet_bounds_and_mean_defaults() -> None:
    latest_spreads = np.array([54.0, 50.0, 118.0, 49.0, 43.0])
    _, surv, default = calibrate_constant_marginals(latest_spreads, recovery=0.40, maturity=5.0)
    corr = np.full((5, 5), 0.70)
    np.fill_diagonal(corr, 1.0)

    p_indep = float(np.prod(surv))
    p_comon = float(np.min(surv))
    p_exact = exact_gaussian_survival(surv, corr, seed=2026)

    assert p_indep < p_exact < p_comon

    # Exact Poisson-binomial distribution preserves expected default count
    dist_indep = independent_default_count_dist(default)
    assert abs(float(np.sum(dist_indep)) - 1.0) < 1e-14
    expected_n = float(np.sum(np.arange(len(dist_indep)) * dist_indep))
    assert abs(expected_n - float(np.sum(default))) < 1e-12
