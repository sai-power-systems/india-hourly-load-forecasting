# India Hourly Load Forecasting 🇮🇳⚡

Short-Term Load Forecasting (STLF) for India using hourly load + temperature data.

Predicts 24h-ahead demand to support grid dispatch and operational planning.

## Problem
Grid operators need to predict demand 24h ahead to schedule generation and avoid blackouts / over-generation.

## Data
Dataset: [Hourly Load India - Electrical Load Forecasting](https://www.kaggle.com/datasets/shubhamvashisht/hourly-load-india-electrical-load-forecasting) by Shubham Vashisht on Kaggle.
See `data/README.md` for full attribution and download instructions.

## Result (fill after training)
### Split 2021-01-01 — Train: 17,376 (2019-2020) / Test: 29,184 (2021-2024)
| Model | MAE | RMSE | MAPE |
| --- | --- | --- | --- |
| Ridge (Baseline) | 2,816 MW | 3,631 MW | 1.69% |
| LinearRegression | 2,822 MW | 3,637 MW | 1.69% |
| RandomForest | 5,723 MW | 9,412 MW | 3.05% |
| HistGradientBoosting | 6,246 MW | 10,484 MW | 3.30% |




### Split 2022-01-01 — Train: 26,136 (2019-2021) / Test: 20,424 (2022-2024)

| Model | MAE | RMSE | MAPE |
| --- | --- | --- | --- |
| Ridge (Baseline) | 2,903 MW | 3,740 MW | 1.69% |
| LinearRegression | 2,923 MW | 3,760 MW | 1.70% |
| RandomForest | 3,245 MW | 4,952 MW | 1.77% |
| HistGradientBoosting | 4,173 MW | 6,921 MW | 2.19% |

[7day plot](./src/forecast_7d_2022.png)
[14day plot](./src/forecast_14d_2022.png)

Full data for both: (46560, 12), 2019-01-08 00:00:00 to 2024-04-30 23:00:00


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
      <td><strong>2021-01-01</strong><br/>Train: 2 years</td>
      <td><img src="./src/forecast_7d_2021.png" alt="7-day forecast, split 2021-01-01" width="100%"></td>
      <td><img src="./src/forecast_14d_2021.png" alt="14-day forecast, split 2021-01-01" width="100%"></td>
    </tr>
    <tr>
      <td><strong>2022-01-01</strong><br>Train: 3 years</td>
      <td><img src="./src/forecast_7d_2022.png" alt="7-day forecast, split 2022-01-01" width="100%"></td>
      <td><img src="./src/forecast_14d_2022.png" alt="14-day forecast, split 2022-01-01" width="100%"></td>
    </tr>
  </tbody>
</table>





## Key Insight
Tree performance is limited by training range, not capacity. With a 2021-01-01 split, RF MAPE was 3.05% and predictions saturated at ∼181,000 MW. Adding one year of higher-load training data (2022-01-01 split) cut RF error by 42% to 1.77%.

## How to Run
```bash
pip install -r requirements.txt
python data/download_data.py
jupyter notebook notebooks/01_eda_and_baseline.ipynb
```

## Data Attribution
See data/README.md
