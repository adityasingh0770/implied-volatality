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
    print("Best model (by validation MAE):", results["best_model"])
    print("Persistence baseline (test):", results.get("baseline_persistence"))
    for name, m in results["test_metrics_by_model"].items():
        print(f"  {name:<24} MAE={m['mae']:.4f}  RMSE={m['rmse']:.4f}  R2={m['r2']:.4f}")
