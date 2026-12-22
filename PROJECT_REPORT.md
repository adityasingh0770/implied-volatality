# Project Report — Implied Volatility Forecasting

## Objective

Forecast next-day implied volatility from market behavior, volatility-term-structure information, cross-asset signals, and expiry-proximity proxies.

## Data design

The production path uses daily SPY, QQQ, GLD, USO, Treasury-yield, VIX-family, and VVIX series. The VIX family provides maturity-bucket information while the option utility in `src/iv_forecasting/options.py` supports direct option-level IV calculations when historical option-chain data is available.

## Feature engineering

The pipeline produces 80 candidate predictors in the bundled demo run, including returns, realized volatility, RSI, MACD, ATR, Bollinger width, volume z-score, VIX momentum/z-scores, term-structure slopes and ratios, cross-asset correlations, Treasury-yield changes, and calendar/expiry variables (calendar days to the third-Friday monthly expiry and an expiry-week flag).

## Modeling strategy

Chronological split:

- 65% training
- 17% validation
- 18% test

Models:

- persistence baseline
- linear regression
- random forest
- histogram gradient boosting

Feature selection uses mutual information fitted only on the training partition. Model selection uses validation MAE, and the test set is held out until the final evaluation.

## Bundled demo result

The deterministic demo (`make demo`) writes its output to `outputs/metrics.json`. Current test-set results (376 trading days):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence baseline | 1.765 | 2.240 | 0.489 |
| Linear regression (selected on validation MAE) | 1.635 | 2.020 | 0.584 |
| Random forest | 1.707 | 2.092 | 0.554 |
| Hist. gradient boosting | 1.900 | 2.310 | 0.456 |

The demo checks the whole pipeline offline on synthetic data. It is not a substitute for a real market-data backtest.

## Limitations

1. Yahoo Finance does not provide a clean, long historical option-chain archive through the basic API used here.
2. VIX is an index of implied volatility rather than the IV of one specific option contract.
3. Real forecasting should use point-in-time option-chain snapshots and strict contract-level filtering to eliminate survivorship and look-ahead bias.
4. Transaction costs are not relevant to the forecasting metric itself but should be included in any trading strategy built on top of the forecast.
