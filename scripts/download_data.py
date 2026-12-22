from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iv_forecasting.features import build_features

TICKERS = {
    "SPY": "SPY", "QQQ": "QQQ", "GLD": "GLD", "USO": "USO", "TNX": "^TNX",
    "VIX": "^VIX", "VIX9D": "^VIX9D", "VIX3M": "^VIX3M", "VIX6M": "^VIX6M",
    "VIX1Y": "^VIX1Y", "VVIX": "^VVIX",
}


def download(start, end):
    frames = []
    for name, ticker in TICKERS.items():
        raw = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
        if raw.empty:
            print(f"Warning: no data for {ticker}")
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        # Volatility indices are kept as bare levels (VIX, VIX9D, ...); prices get a _Close suffix.
        is_vol_index = name.startswith("VIX") or name == "VVIX"
        close = raw["Close"].rename(name if is_vol_index else f"{name}_Close")
        if name == "SPY":
            frames.extend([
                close,
                raw["Open"].rename("SPY_Open"),
                raw["High"].rename("SPY_High"),
                raw["Low"].rename("SPY_Low"),
                raw["Volume"].rename("SPY_Volume"),
            ])
        else:
            frames.append(close)
    base = pd.concat(frames, axis=1).sort_index()
    return build_features(base)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--end", default="2026-01-01")
    args = p.parse_args()
    data = download(args.start, args.end)
    out = ROOT / "data/processed/market_features.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out)
    print(f"Wrote {len(data):,} rows to {out}")
