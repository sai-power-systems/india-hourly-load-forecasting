# India Hourly Load Forecasting 🇮🇳⚡

Short-Term Load Forecasting (STLF) for India using hourly load + temperature data.

Predicts 24h-ahead demand to support grid dispatch and operational planning.

## Problem
Grid operators need to predict demand 24h ahead to schedule generation and avoid blackouts / over-generation.

## Data
Dataset: [Hourly Load India - Electrical Load Forecasting](https://www.kaggle.com/datasets/shubhamvashisht/hourly-load-india-electrical-load-forecasting) by Shubham Vashisht on Kaggle.
See `data/README.md` for full attribution and download instructions.

## Result

Full data: (46560, 12), 2019-01-08 00:00:00 to 2024-04-30 23:00:00
Train: (26136, 12), Test: (20424, 12)

### Split 2022-01-01 — Train: 26,136 (2019-2021) / Test: 20,424 (2022-2024)

| Model | MAE | RMSE | MAPE |
| --- | --- | --- | --- |
| Ridge (Baseline) | 2,917 MW | 3,754 MW | 1.70% |
| LinearRegression | 2,923 MW | 3,760 MW | 1.70% |
| RandomForest | 3,245 MW | 4,952 MW | 1.77% |
| HistGradientBoosting | 4,173 MW | 6,921 MW | 2.19% |

### Top 8 Features

| Feature | Importance |
| --- | --- |
| load_lag_1 | 0.842682 |
| load_lag_24 | 0.125299 |
| hour | 0.014132 |
| load_lag_48 | 0.003118 |
| dayofweek | 0.003056 |
| load_roll_24h | 0.002612 |
| load_lag_168 | 0.002610 |
| temp_squared | 0.002543 |


### Split 2021-01-01 — Train: 17,376 (2019-2020) / Test: 29,184 (2021-2024)

| Model | MAE | RMSE | MAPE |
| --- | --- | --- | --- |
| Ridge (Baseline) | 2,820 MW | 3,635 MW | 1.69% |
| LinearRegression | 2,822 MW | 3,637 MW | 1.69% |
| RandomForest | 5,723 MW | 9,412 MW | 3.05% |
| HistGradientBoosting | 6,246 MW | 10,484 MW | 3.30% |

### Top 8 Features

| Feature | Importance |
| --- | --- |
| load_lag_1 | 0.858688 |
| load_lag_24 | 0.107419 |
| hour | 0.014160 |
| load_lag_168 | 0.004027 |
| dayofweek | 0.003298 |
| load_lag_48 | 0.003197 |
| load_roll_24h | 0.002850 |
| max_temp | 0.002477 |


<table>
  <thead>
    <tr>
      <th>Split</th>
      <th>7-day plot</th>
      <th>14-day plot</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>2021-01-01</strong></td>
      <td><img src="./src/forecast_7d_2021.png" alt="7-day forecast, split 2021-01-01" width="100%"></td>
      <td><img src="./src/forecast_14d_2021.png" alt="14-day forecast, split 2021-01-01" width="100%"></td>
    </tr>
    <tr>
      <td><strong>2022-01-01</strong></td>
      <td><img src="./src/forecast_7d_2022.png" alt="7-day forecast, split 2022-01-01" width="100%"></td>
      <td><img src="./src/forecast_14d_2022.png" alt="14-day forecast, split 2022-01-01" width="100%"></td>
    </tr>
  </tbody>
</table>





## Key Insight

Tree performance is limited by training range, not capacity. With a 2021-01-01 split (2 years train), RF MAPE was 3.05% and predictions saturated at ~181,000 MW. Adding one year of higher-load training data (2022-01-01 split, 3 years train) cut RF error by 42% to 1.77% and raised its ceiling to ~198,000 MW — but it still could not match LinearRegression (1.70%), which has no ceiling and extrapolates the lag relationship. HGB showed the same pattern, improving from 3.30% to 2.19%.

## How to Run
```bash
pip install -r requirements.txt
python data/download_data.py
python src/train.py
jupyter notebook notebooks/01_eda_and_baseline.ipynb
```

## Data Attribution
See data/README.md
