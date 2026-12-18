# Market Data Note

Raw market-data spreadsheets (EUR Euribor/swap quotes and corporate CDS spreads) are not redistributed in this public repository for licensing reasons.

- All calibrated parameters, pricing tables, and diagnostic charts are included directly in the top-level [`README.md`](../README.md) and in [`report/credit_derivatives_report.pdf`](../report/credit_derivatives_report.pdf).
- All core numerical routines (NSS calibration, par-swap bootstrap, CDS hazard-rate stripping, Gaussian copula rank invariance, and semi-analytical Genz verification) can be verified out of the box on self-contained synthetic data by running `pytest -v`.
