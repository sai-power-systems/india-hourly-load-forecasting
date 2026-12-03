# India Hourly Load Forecasting 🇮🇳⚡

Short-Term Load Forecasting (STLF) for India using hourly load + temperature data.

Predicts 24h-ahead demand to support grid dispatch and operational planning.

## Problem
Grid operators need to predict demand 24h ahead to schedule generation and avoid blackouts / over-generation.

## Data
Dataset: [Hourly Load India - Electrical Load Forecasting](https://www.kaggle.com/datasets/shubhamvashisht/hourly-load-india-electrical-load-forecasting) by Shubham Vashisht on Kaggle.
See `data/README.md` for full attribution and download instructions.

## Result (fill after training)
| Model | MAPE | MAE |
| :--- | :--- | :--- |
| Ridge (Baseline) | X% | X MW |
| Random Forest | X% | X MW |
| HistGradientBoosting | **X%** | **X MW** |

## Key Insight (fill after training)
`load_lag_24` and `load_lag_168` were the most important features — load is highly cyclical with daily + weekly patterns.

## How to Run
```bash
pip install -r requirements.txt
python data/download_data.py
jupyter notebook notebooks/01_eda_and_baseline.ipynb
```

## Data Attribution
See data/README.md
