"""Create deterministic offline market-like data for demos/tests."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iv_forecasting.features import build_features

rng = np.random.default_rng(42)
dates = pd.bdate_range("2018-01-02", "2025-12-31")
n = len(dates)

# Regime-switching latent volatility process.
latent = np.zeros(n)
shock = rng.normal(0, 0.28, n)
for i in range(1, n):
    latent[i] = 0.96 * latent[i-1] + shock[i]
latent = np.clip(latent, -2.8, 3.2)

spy_ret = 0.00035 - 0.0018 * latent + rng.normal(0, 0.009 + 0.003 * np.maximum(latent, 0), n)
spy = 420 * np.exp(np.cumsum(spy_ret))
qqq = 330 * np.exp(np.cumsum(spy_ret * 1.12 + rng.normal(0, 0.004, n)))
gld = 150 * np.exp(np.cumsum(-0.00015 * latent + rng.normal(0, 0.006, n)))
uso = 55 * np.exp(np.cumsum(-0.0002 * latent + rng.normal(0, 0.012, n)))
vix = 16 + 3.2 * latent + 2.5 * np.abs(rng.normal(size=n))
vix = np.clip(vix, 9, 48)
base = pd.DataFrame(index=dates)
base["SPY_Close"] = spy
base["SPY_Open"] = spy * (1 + rng.normal(0, 0.002, n))
base["SPY_High"] = np.maximum(base["SPY_Open"], spy) * (1 + rng.uniform(0.0002, 0.012, n))
base["SPY_Low"] = np.minimum(base["SPY_Open"], spy) * (1 - rng.uniform(0.0002, 0.012, n))
base["SPY_Volume"] = rng.lognormal(17.1 + 0.35 * np.maximum(latent, 0), 0.22, n)
base["QQQ_Close"] = qqq
base["GLD_Close"] = gld
base["USO_Close"] = uso
base["VIX"] = vix
base["VIX9D"] = np.clip(vix * (0.92 + 0.06 * latent) + rng.normal(0, 0.45, n), 8, 60)
base["VIX3M"] = np.clip(vix * (1.02 - 0.025 * latent) + rng.normal(0, 0.35, n), 9, 55)
base["VIX6M"] = np.clip(vix * (1.08 - 0.018 * latent) + rng.normal(0, 0.30, n), 10, 55)
base["VIX1Y"] = np.clip(vix * (1.14 - 0.012 * latent) + rng.normal(0, 0.25, n), 10, 55)
base["VVIX"] = np.clip(82 + 10 * latent + rng.normal(0, 6, n), 55, 160)
base["TNX_Close"] = 3.0 + 0.45 * np.sin(np.arange(n) / 300) + rng.normal(0, 0.04, n)

features = build_features(base)
out = ROOT / "data/processed"
out.mkdir(parents=True, exist_ok=True)
features.to_csv(out / "demo_features.csv")
print(f"Wrote {len(features):,} rows and {features.shape[1]-1} predictors to {out / 'demo_features.csv'}")
