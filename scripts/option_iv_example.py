"""Small example showing how to calculate option-level implied volatility."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iv_forecasting.options import implied_volatility

if __name__ == "__main__":
    iv = implied_volatility(option_price=5.0, spot=100.0, strike=100.0, rate=0.05, time=30/365, option_type="call")
    print(f"Example 30-day ATM call IV: {iv:.4f} ({iv:.2%})")
