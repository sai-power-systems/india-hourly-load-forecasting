import pandas as pd
import matplotlib.pyplot as plt
from pandas.core.common import random_state
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.features import load_data, build_features

def evaluate(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mape = (abs(y_true - y_pred) / y_true).mean() * 100
    print(f"{name:30} | MAE={mae:,.0f} MW | RMSE={rmse:,.0f} MW | MAPE={mape:.2f}%")
    return mape

if __name__ == "__main__":
    # 1. Load + features
    df = load_data(target="National Hourly Demand")
    df = build_features(df)
    print(f"Full data: {df.shape}, {df.index.min()} to {df.index.max()}")

    # 2. TIME-BASED SPLIT - never random for time series
    # Temp is only valid until Dec 2021, so test on 2021
    split_date = '2021-01-01'
    train = df[df.index < split_date]
    test = df[df.index >= split_date]
    print(f"Train: {train.shape}, Test: {test.shape}")

    X_train, y_train = train.drop(columns=['load']), train['load']
    X_test, y_test = test.drop(columns=['load']), test['load']

    # 3. Models
    models = {
        'Ridge (Baseline)': Ridge(),
        'RandomForest': RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42),
        'HistGradientBoosting': HistGradientBoostingRegressor(random_state=42),
        'LinearRegression': LinearRegression()
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = pred
        evaluate(y_test, pred, name)

    # 4. Feature importance (HGB doesn't have it directly, use RandomForest)
    rf = models['RandomForest']
    importance = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    print("\nTop features:")
    print(importance.head(8).to_string())

    plt.figure(figsize=(10, 4))
    importance.head(8).plot(kind='barh')
    plt.title('Feature Importance - RandomForest')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("\nSaved feature_importance.png")

    # 5. Plot last 7 days: Actual vs Predicted (best model)
    last_7d = test.iloc[-168:]
    pred_7d = models['LinearRegression'].predict(last_7d.drop(columns=['load']))
    pred_7d_rf = models['RandomForest'].predict(last_7d.drop(columns=['load']))
    plt.figure(figsize=(14, 4))
    plt.plot(last_7d.index, last_7d['load'], label='Actual', linewidth=1.5)
    plt.plot(last_7d.index, pred_7d, label='Predicted (Linear Regression)', linewidth=1.2, alpha=0.8)
    plt.plot(last_7d.index, pred_7d_rf, label='Predicted (Random Forest)', linewidth=1.2, alpha=0.8)
    plt.plot()
    plt.title('Last 7 Days: Actual vs Predicted - India National Load (2024)')
    plt.ylabel('MW')
    plt.legend()
    plt.tight_layout()
    plt.savefig('forecast_7d.png')
    print("Saved forecast_7d.png")
    plt.show()