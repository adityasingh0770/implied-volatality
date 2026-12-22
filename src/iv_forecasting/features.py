from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = df["SPY_Close"].shift(1)
    tr = pd.concat(
        [
            df["SPY_High"] - df["SPY_Low"],
            (df["SPY_High"] - prev_close).abs(),
            (df["SPY_Low"] - prev_close).abs(),
        ], axis=1,
    ).max(axis=1)
    return tr.rolling(window).mean()


VOL_INDICES = ["VIX", "VIX9D", "VIX3M", "VIX6M", "VIX1Y", "VVIX"]


def normalize_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Accept both ``VIX`` and ``VIX_Close`` style names for volatility indices.

    Volatility indices are levels, not tradable prices, so the feature builder
    works with bare names (``VIX``, ``VIX9D``...). Downloaders often emit
    ``<NAME>_Close``; this maps those back so either layout works.
    """
    rename = {f"{name}_Close": name for name in VOL_INDICES if f"{name}_Close" in raw and name not in raw}
    return raw.rename(columns=rename)


def third_friday(year: int, month: int) -> pd.Timestamp:
    """Standard monthly equity-option expiry: the third Friday of the month."""
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (4 - first.day_of_week) % 7  # Friday is dayofweek 4
    return first + pd.Timedelta(days=offset + 14)


def days_to_monthly_expiry(index: pd.DatetimeIndex) -> np.ndarray:
    """Calendar days from each date to the next (or same-day) monthly expiry."""
    out = np.empty(len(index), dtype=int)
    for i, d in enumerate(index):
        d = d.normalize()
        expiry = third_friday(d.year, d.month)
        if d > expiry:
            nxt = d + pd.offsets.MonthBegin(1)
            expiry = third_friday(nxt.year, nxt.month)
        out[i] = (expiry - d).days
    return out


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Create candidate predictors and next-day VIX target.

    Expected columns include SPY OHLCV and volatility indices. Missing optional
    cross-asset columns are tolerated.
    """
    df = normalize_columns(raw).copy().sort_index()
    if "VIX" not in df:
        raise KeyError("build_features needs a 'VIX' (or 'VIX_Close') column for the target")
    eps = 1e-9

    # Core market returns and momentum.
    for asset in ["SPY", "QQQ", "GLD", "USO"]:
        col = f"{asset}_Close"
        if col in df:
            ret = df[col].pct_change()
            df[f"{asset}_ret_1d"] = ret
            for w in [3, 5, 10, 20]:
                df[f"{asset}_ret_{w}d"] = df[col].pct_change(w)

    spy_ret = df["SPY_Close"].pct_change()
    for w in [5, 10, 20, 30]:
        df[f"SPY_realized_vol_{w}d"] = spy_ret.rolling(w).std() * np.sqrt(252)

    # Technical indicators.
    df["SPY_RSI_14"] = _rsi(df["SPY_Close"], 14)
    ema12 = df["SPY_Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["SPY_Close"].ewm(span=26, adjust=False).mean()
    df["SPY_MACD"] = ema12 - ema26
    df["SPY_MACD_signal"] = df["SPY_MACD"].ewm(span=9, adjust=False).mean()
    sma20 = df["SPY_Close"].rolling(20).mean()
    std20 = df["SPY_Close"].rolling(20).std()
    df["SPY_BB_width"] = (4 * std20) / (sma20.abs() + eps)
    df["SPY_ATR_14"] = _atr(df, 14)

    if "SPY_Volume" in df:
        vol_mean = df["SPY_Volume"].rolling(20).mean()
        vol_std = df["SPY_Volume"].rolling(20).std()
        df["SPY_volume_z20"] = (df["SPY_Volume"] - vol_mean) / (vol_std + eps)

    # Implied-volatility level, momentum and term structure.
    for col in VOL_INDICES:
        if col in df:
            df[f"{col}_chg_1d"] = df[col].pct_change()
            df[f"{col}_chg_5d"] = df[col].pct_change(5)
            df[f"{col}_z20"] = (df[col] - df[col].rolling(20).mean()) / (df[col].rolling(20).std() + eps)

    if {"VIX9D", "VIX"}.issubset(df.columns):
        df["term_9d_30d"] = df["VIX9D"] - df["VIX"]
        df["term_9d_30d_ratio"] = df["VIX9D"] / (df["VIX"] + eps)
    if {"VIX", "VIX3M"}.issubset(df.columns):
        df["term_30d_3m"] = df["VIX3M"] - df["VIX"]
        df["term_30d_3m_ratio"] = df["VIX3M"] / (df["VIX"] + eps)
    if {"VIX3M", "VIX6M"}.issubset(df.columns):
        df["term_3m_6m"] = df["VIX6M"] - df["VIX3M"]
    if {"VIX6M", "VIX1Y"}.issubset(df.columns):
        df["term_6m_1y"] = df["VIX1Y"] - df["VIX6M"]

    # Cross-asset risk relationships.
    if "QQQ_Close" in df:
        df["SPY_QQQ_corr20"] = df["SPY_Close"].pct_change().rolling(20).corr(df["QQQ_Close"].pct_change())
    if "GLD_Close" in df:
        df["SPY_GLD_corr20"] = df["SPY_Close"].pct_change().rolling(20).corr(df["GLD_Close"].pct_change())
    if "USO_Close" in df:
        df["SPY_USO_corr20"] = df["SPY_Close"].pct_change().rolling(20).corr(df["USO_Close"].pct_change())

    if "TNX_Close" in df:
        df["TNX_chg_5d"] = df["TNX_Close"].pct_change(5)
        df["TNX_level_z60"] = (df["TNX_Close"] - df["TNX_Close"].rolling(60).mean()) / (df["TNX_Close"].rolling(60).std() + eps)

    # Calendar/expiry-proxy variables.
    idx = pd.DatetimeIndex(df.index)
    df["day_of_week"] = idx.day_of_week
    df["month"] = idx.month
    df["month_end"] = idx.is_month_end.astype(int)
    # Monthly options expiry (third Friday): distance to it and an expiry-week flag.
    df["days_to_monthly_expiry"] = days_to_monthly_expiry(idx)
    df["expiry_week"] = (df["days_to_monthly_expiry"] <= 4).astype(int)
    df["business_day_of_month"] = df.groupby([idx.year, idx.month]).cumcount() + 1

    # Forecast target: next day's implied volatility level.
    df["target_iv"] = df["VIX"].shift(-1)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["target_iv"])
    return df
