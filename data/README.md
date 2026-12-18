# Market Data Schema

Raw Bloomberg / course market-data spreadsheets are excluded from this public repository for licensing compliance.

To reproduce all numerical tables and figures locally via `python run_all.py`, place the two Excel files in `data/` with the following layout:

1. **`data/market_data.xlsx`**
   - Sheet `swap curve`: valuation date in row 1 (column `D`), tenor labels (`1M`, `3M`, `6M`, `9M`, `1Y`–`10Y`, `15Y`, `20Y`, `25Y`, `30Y`) in column `A` starting at row 4, and quotes (in `%`) in column `D`.
   - Sheet `CDS spread_2026`: valuation date in cell `B1`, issuer names in row 2 from column `C` onward, maturities (`0.5` to `30` years) in column `B` rows 3–12, and par CDS spreads (in bp) in `C3:H12`.

2. **`data/CDS_time_series.xlsx`**
   - Bloomberg export with issuer names in row 1 from column `B` onward, and daily `PX_LAST` 5Y CDS spreads (in bp) starting at row 9 (dates in column `A`, spreads in columns `B`–`F`).

All mathematical invariants in `tests/test_models.py` run on self-contained synthetic data and require no external files (`pytest`).
