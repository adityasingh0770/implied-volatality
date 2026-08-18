# Project Report — Implied Volatility Forecasting

## Objective

Forecast next-day implied volatility from market behavior, volatility-term-structure information, cross-asset signals, and expiry-proximity proxies.

## Data design

The production path uses daily SPY, QQQ, GLD, USO, Treasury-yield, VIX-family, and VVIX series. The VIX family provides maturity-bucket information while the option utility in `src/iv_forecasting/options.py` supports direct option-level IV calculations when historical option-chain data is available.

## Feature engineering

The pipeline produces 80 candidate predictors in the bundled demo run, including returns, realized volatility, RSI, MACD, ATR, Bollinger width, volume z-score, VIX momentum/z-scores, term-structure slopes and ratios, cross-asset correlations, Treasury-yield changes, and calendar/expiry-proximity variables.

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

The included deterministic demo was executed during project creation. Its current output is stored in `outputs/metrics.json`. The demo is intended to verify the entire pipeline offline; it is not a substitute for a real market-data backtest.

## Limitations

1. Yahoo Finance does not provide a clean, long historical option-chain archive through the basic API used here.
2. VIX is an index of implied volatility rather than the IV of one specific option contract.
3. Real forecasting should use point-in-time option-chain snapshots and strict contract-level filtering to eliminate survivorship and look-ahead bias.
4. Transaction costs are not relevant to the forecasting metric itself but should be included in any trading strategy built on top of the forecast.
