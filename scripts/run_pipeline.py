import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iv_forecasting.pipeline import run_pipeline


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--target", default="target_iv")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--model-dir", default="models")
    args = p.parse_args()
    results = run_pipeline(args.input, args.target, args.output_dir, args.model_dir)
    print("Best model:", min(results["validation_mae_by_model"], key=results["validation_mae_by_model"].get))
    print("Test metrics:", {k: v for k, v in results.items() if isinstance(v, dict) and "mae" in v})
