.PHONY: demo real test clean

demo:
	python scripts/make_demo_data.py
	python scripts/run_pipeline.py --input data/processed/demo_features.csv

real:
	python scripts/download_data.py --start 2023-01-01 --end 2026-01-01
	python scripts/run_pipeline.py --input data/processed/market_features.csv

test:
	pytest -q

clean:
	rm -f outputs/*.json outputs/test_predictions.csv models/*.joblib
	rm -f outputs/figures/*.png
