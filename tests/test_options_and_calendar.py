import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iv_forecasting.features import build_features, days_to_monthly_expiry, normalize_columns, third_friday
from iv_forecasting.options import bs_price, implied_volatility


@pytest.mark.parametrize("year,month,expected", [
    (2024, 1, "2024-01-19"),
    (2024, 3, "2024-03-15"),
    (2025, 8, "2025-08-15"),
    (2026, 5, "2026-05-15"),
])
def test_third_friday(year, month, expected):
    assert third_friday(year, month) == pd.Timestamp(expected)


def test_days_to_monthly_expiry_rolls_to_next_month():
    idx = pd.DatetimeIndex(["2024-01-19", "2024-01-18", "2024-01-22"])
    # On expiry day -> 0; day before -> 1; Monday after Jan expiry -> Feb 16 expiry.
    assert list(days_to_monthly_expiry(idx)) == [0, 1, 25]


def test_downloader_style_columns_are_accepted():
    idx = pd.bdate_range("2024-01-01", periods=60)
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({
        "SPY_Close": 100 + rng.random(60).cumsum(),
        "SPY_Open": 100 + rng.random(60).cumsum(),
        "SPY_High": 102 + rng.random(60).cumsum(),
        "SPY_Low": 98 + rng.random(60).cumsum(),
        "SPY_Volume": 1e6 + rng.random(60),
        "VIX_Close": 15 + rng.random(60),
        "VIX9D_Close": 14 + rng.random(60),
        "VIX3M_Close": 16 + rng.random(60),
    }, index=idx)
    assert "VIX" in normalize_columns(raw)
    out = build_features(raw)
    assert {"target_iv", "term_9d_30d", "term_30d_3m", "VIX_z20"}.issubset(out.columns)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.12, 0.25, 0.6])
def test_implied_volatility_round_trip(option_type, sigma):
    price = bs_price(spot=100, strike=105, rate=0.04, time=45 / 365, sigma=sigma, option_type=option_type)
    iv = implied_volatility(price, spot=100, strike=105, rate=0.04, time=45 / 365, option_type=option_type)
    assert iv == pytest.approx(sigma, abs=1e-6)


def test_implied_volatility_rejects_arbitrage_prices():
    # A call can never be worth less than intrinsic value.
    assert np.isnan(implied_volatility(1.0, spot=120, strike=100, rate=0.0, time=0.1, option_type="call"))
