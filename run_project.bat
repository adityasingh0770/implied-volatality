@echo off
python scripts\make_demo_data.py
python scripts\run_pipeline.py --input data\processed\demo_features.csv
pause
