import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iv_forecasting.features import build_features


def test_feature_count_and_target():
    data = pd.DataFrame({
        "SPY_Close": range(100, 180),
        "SPY_Open": range(100, 180),
        "SPY_High": range(101, 181),
        "SPY_Low": range(99, 179),
        "SPY_Volume": range(1000, 1080),
        "QQQ_Close": range(200, 280),
        "GLD_Close": range(150, 230),
        "USO_Close": range(50, 130),
        "VIX": [15 + (i % 7) for i in range(80)],
        "VIX9D": [14 + (i % 7) for i in range(80)],
        "VIX3M": [16 + (i % 7) for i in range(80)],
        "VIX6M": [17 + (i % 7) for i in range(80)],
        "VIX1Y": [18 + (i % 7) for i in range(80)],
        "VVIX": [80 + (i % 7) for i in range(80)],
        "TNX_Close": [3 + i / 100 for i in range(80)],
    }, index=pd.bdate_range("2024-01-01", periods=80))
    out = build_features(data)
    assert "target_iv" in out.columns
    assert len([c for c in out.columns if c != "target_iv"]) >= 20
