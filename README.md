# Implied Volatility Forecasting

A reproducible machine-learning pipeline that forecasts **next-day implied volatility (VIX)** from market behaviour, the volatility term structure, cross-asset signals and option-expiry timing, using time-aware validation so nothing leaks from the future.

> **Research question:** can market behaviour, volatility term structure and cross-asset signals predict next-day implied volatility, and which engineered variables contribute most to forecast accuracy?

## Highlights

- **80 engineered candidate features**: returns, realized volatility, RSI, MACD, ATR, Bollinger width, volume z-scores, VIX momentum and z-scores, term-structure slopes and ratios (`VIX9D → VIX → VIX3M → VIX6M → VIX1Y`), cross-asset correlations, Treasury-yield changes and calendar/expiry variables (days to the monthly third-Friday expiry, expiry-week flag).
- **Chronological 65 / 17 / 18 split** (train / validation / test). No shuffling, so there is no look-ahead bias.
- **Mutual-information feature selection** fitted on the training split only.
- **Model comparison against a persistence baseline** (tomorrow = today): linear regression, random forest and histogram gradient boosting. The model is chosen by validation MAE and scored once on the held-out test set.
- **Error analysis**: actual vs predicted, residual distribution, residuals over time, error by volatility regime, and permutation importance.
- **Option-level IV solver** (Black–Scholes and Brent's method) for when you have historical option-chain data.
- Runs fully **offline** on a deterministic synthetic dataset, or on **real market data** from Yahoo Finance.

## Results (offline demo dataset)

These numbers come from `outputs/metrics.json`, produced by `make demo`. The demo data is **synthetic**: it is a regime-switching volatility process that lets the pipeline be checked end to end without API access. It is not a real-market backtest.

| Model (test set, 376 days) | MAE | RMSE | R² |
|---|---|---|---|
| Persistence baseline | 1.765 | 2.240 | 0.489 |
| **Linear regression** (selected by validation MAE) | **1.635** | **2.020** | **0.584** |
| Random forest | 1.707 | 2.092 | 0.554 |
| Hist. gradient boosting | 1.900 | 2.310 | 0.456 |

On this data the selected model cuts test MAE by about 7% compared with persistence. The 20 features chosen by mutual information are dominated by the VIX-family levels and the term-structure slopes. Real-data metrics depend on the date range you download.

| Actual vs predicted | Error by volatility regime |
|---|---|
| ![](outputs/figures/actual_vs_predicted.png) | ![](outputs/figures/error_by_volatility_regime.png) |

| Residual distribution | Permutation importance |
|---|---|
| ![](outputs/figures/residual_distribution.png) | ![](outputs/figures/permutation_importance.png) |

### Real-data check (2024–2025)

The same pipeline was run on Yahoo Finance data from 2024-01-01 to 2025-12-31 (500 trading days; the test set is the last 90):

| Model (real data, test set) | MAE | RMSE | R² |
|---|---|---|---|
| **Persistence baseline** | **0.990** | **1.433** | **0.694** |
| Random forest (selected by validation MAE) | 2.177 | 2.431 | 0.119 |
| Hist. gradient boosting | 3.161 | 3.491 | −0.816 |
| Linear regression | 5.544 | 5.828 | −4.062 |

On two years of real data, **none of the learned models beats persistence**. That is the expected outcome for next-day VIX: the series is highly autocorrelated, the training window is short (325 rows), and raw price levels drift outside the range seen in training. The obvious next steps are forecasting the *change* in VIX rather than its level, using only stationary features (returns, ratios, z-scores), training on a longer history, and walk-forward validation.

## Quickstart

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Offline demo

```bash
python scripts/make_demo_data.py
python scripts/run_pipeline.py --input data/processed/demo_features.csv --target target_iv
```

The same steps run with `make demo`, or on Windows by double-clicking `run_project.bat`. The pipeline writes metrics and figures to `outputs/` and the fitted model to `models/best_model.joblib`.

### Real market data

```bash
python scripts/download_data.py --start 2023-01-01 --end 2026-01-01
python scripts/run_pipeline.py --input data/processed/market_features.csv --target target_iv
```

The downloader pulls these series from Yahoo Finance via `yfinance`:

| Series | Role |
|---|---|
| `SPY` (OHLCV), `QQQ` | Equity market and growth/tech proxies |
| `^VIX` | 30-day implied volatility; **the target is the next trading day's VIX** |
| `^VIX9D`, `^VIX3M`, `^VIX6M`, `^VIX1Y` | Volatility term structure (maturity buckets) |
| `^VVIX` | Volatility of volatility |
| `^TNX` | 10-year Treasury yield |
| `GLD`, `USO` | Cross-asset risk proxies |

The target is an index-level IV forecast rather than single-contract IV, because free historical option-chain snapshots are not reliably available. For contract-level work, use `src/iv_forecasting/options.py`:

```bash
python scripts/option_iv_example.py
# Example 30-day ATM call IV: 0.4201 (42.01%)
```

### Tests

```bash
pytest -q
```

The tests cover the feature builder, both input column layouts (`VIX` and `VIX_Close`), the third-Friday expiry calendar, and a Black–Scholes price → IV round trip for calls and puts.

## Project structure

```text
implied-volatality/
├── data/
│   ├── raw/                     # downloaded source data (gitignored)
│   └── processed/               # feature matrix + target (gitignored)
├── models/                      # fitted model artifacts (gitignored)
├── notebooks/
│   └── 01_end_to_end.ipynb      # runs the pipeline and shows metrics + plots
├── outputs/
│   ├── figures/                 # error-analysis plots
│   ├── metrics.json             # baseline + per-model test metrics
│   ├── selected_features.json
│   ├── permutation_importance.json
│   └── test_predictions.csv
├── scripts/
│   ├── download_data.py         # real-data download (yfinance)
│   ├── make_demo_data.py        # deterministic offline dataset
│   ├── option_iv_example.py     # option-level IV solver demo
│   └── run_pipeline.py          # train / select / evaluate / plot
├── src/iv_forecasting/
│   ├── features.py              # feature engineering + expiry calendar
│   ├── models.py                # model zoo + MI feature selection
│   ├── evaluation.py            # metrics and error-analysis plots
│   ├── options.py               # Black–Scholes pricing and IV solver
│   └── pipeline.py              # orchestration
├── tests/
├── PROJECT_REPORT.md            # methodology write-up and limitations
├── Makefile
└── requirements.txt
```

## Limitations

- VIX is an index of implied volatility, not the IV of a specific contract.
- A realistic contract-level study needs point-in-time option-chain snapshots to avoid survivorship and look-ahead bias.
- Raw price levels are among the candidate features. On long real-data windows, consider restricting the model to returns and ratios, which are more stationary.

See [`PROJECT_REPORT.md`](PROJECT_REPORT.md) for the full methodology.

## License

For educational and portfolio use. Market data remains subject to its provider's terms.
