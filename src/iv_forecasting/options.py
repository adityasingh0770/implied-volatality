"""Option-level utilities for an extended implied-volatility dataset.

These helpers let the project consume a historical option CSV when available.
Expected columns: spot, strike, option_price, rate, valuation_date, expiry, and
option_type ('call'/'put').
"""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(spot, strike, rate, time, sigma, option_type="call"):
    if time <= 0 or sigma <= 0 or spot <= 0 or strike <= 0:
        return max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma**2) * time) / (sigma * math.sqrt(time))
    d2 = d1 - sigma * math.sqrt(time)
    if option_type == "call":
        return spot * norm.cdf(d1) - strike * math.exp(-rate * time) * norm.cdf(d2)
    return strike * math.exp(-rate * time) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def implied_volatility(option_price, spot, strike, rate, time, option_type="call"):
    """Solve Black-Scholes IV with a robust bracket; returns NaN when invalid."""
    if min(option_price, spot, strike, time) <= 0:
        return np.nan
    # European no-arbitrage bounds use the discounted strike: a European put can
    # legitimately trade below its undiscounted intrinsic value K - S.
    discounted_strike = strike * math.exp(-rate * time)
    if option_type == "call":
        lower_bound, upper_bound = max(spot - discounted_strike, 0.0), spot
    else:
        lower_bound, upper_bound = max(discounted_strike - spot, 0.0), discounted_strike
    if option_price < lower_bound or option_price > upper_bound:
        return np.nan
    f = lambda sigma: bs_price(spot, strike, rate, time, sigma, option_type) - option_price
    try:
        return brentq(f, 1e-5, 5.0)
    except ValueError:
        return np.nan


def add_option_features(df):
    out = df.copy()
    valuation = pd_to_datetime(out["valuation_date"])
    expiry = pd_to_datetime(out["expiry"])
    out["days_to_expiry"] = (expiry - valuation).dt.days.clip(lower=0)
    out["time_to_expiry_years"] = out["days_to_expiry"] / 365.0
    out["moneyness"] = out["strike"] / out["spot"]
    out["log_moneyness"] = np.log(out["strike"] / out["spot"])
    out["iv"] = [
        implied_volatility(p, s, k, r, t, typ)
        for p, s, k, r, t, typ in zip(
            out["option_price"], out["spot"], out["strike"], out["rate"],
            out["time_to_expiry_years"], out["option_type"]
        )
    ]
    return out


def pd_to_datetime(s):
    import pandas as pd
    return pd.to_datetime(s)
