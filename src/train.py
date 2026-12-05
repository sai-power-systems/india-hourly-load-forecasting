import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import load_data, build_features

# ---------- 1. Evaluation ----------
def evaluate(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mape = (abs(y_true - y_pred) / y_true).mean() * 100
    print(f"{name:30} | MAE={mae:,.0f} MW | RMSE={rmse:,.0f} MW | MAPE={mape:.2f}%")
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}

def train_and_evaluate(models, X_train, y_train, X_test, y_test):
    """Fit every model in dict, evaluate, return {name: predictions}."""
    results = {}
    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = pred
        metrics[name] = evaluate(y_test, pred, name)
    return results, metrics

# ---------- 2. Plots ----------
def plot_feature_importance(model, feature_names, top_n=8,
                            title='Feature Importance - RandomForest',
                            figsize=(10, 4), filename='feature_importance.png',
                            show=True):
    importance = (
        pd.Series(model.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
    )
    print(f"\nTop {top_n} features:")
    print(importance.head(top_n).to_string())

    plt.figure(figsize=figsize)
    importance.head(top_n).plot(kind='barh')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    print(f"\nSaved {filename}")
    plt.show() if show else plt.close()
    return importance

def plot_forecast(models, test_df, target='load', days=7,year="2021",
                  title='Last 7 Days: Actual vs Predicted - India National Load',
                  figsize=(14, 4), show=True):
    """
    models: dict {label: fitted model} OR single model
    test_df: test set with DatetimeIndex + target column
    """
    filename = f'forecast_{days}d_{year}.png'
    if not isinstance(models, dict):
        models = {'Predicted': models}

    last_n = test_df.iloc[-days * 24:]
    X_last = last_n.drop(columns=[target])

    plt.figure(figsize=figsize)
    plt.plot(last_n.index, last_n[target], label='Actual', linewidth=2)
    for label, model in models.items():
        pred = model.predict(X_last)
        plt.plot(last_n.index, pred, label=f'Predicted ({label})',
                 linewidth=1.5, alpha=0.8)

    plt.title(title)
    plt.ylabel('MW')
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Saved {filename}")
    plt.show() if show else plt.close()
    return last_n

# ---------- 3. Main ----------
def get_models():
    return {
        'Ridge (Baseline)': make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        'RandomForest': RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42),
        'HistGradientBoosting': make_pipeline(StandardScaler(),HistGradientBoostingRegressor(random_state=42)),
        'LinearRegression': make_pipeline(StandardScaler(),LinearRegression()),
    }

def main(split_date='2022-01-01', days=7):
    # 1. Load + features
    df = load_data(target="National Hourly Demand")
    df = build_features(df)
    print(f"Full data: {df.shape}, {df.index.min()} to {df.index.max()}")

    # 2. TIME-BASED SPLIT - never random for time series
    train = df[df.index < split_date]
    test = df[df.index >= split_date]
    print(f"Train: {train.shape}, Test: {test.shape}")

    X_train, y_train = train.drop(columns=['load']), train['load']
    X_test, y_test = test.drop(columns=['load']), test['load']

    # 3. Train + evaluate all models
    models = get_models()
    results, metrics = train_and_evaluate(models, X_train, y_train, X_test, y_test)

    # 4. Feature importance
    plot_feature_importance(
        model=models['RandomForest'],
        feature_names=X_train.columns,
        top_n=8,
        filename='feature_importance.png'
    )





    # 5. Plot last N days - ALL models on ONE plot, with correct labels
    plot_forecast(
        models=models,  # or {'LinearRegression': models['LinearRegression']}
        test_df=test,
        target='load',
        days=days,
        year=split_date.split("-")[0],
        title=f'Last {days} Days: Actual vs Predicted - India National Load : date = {split_date}',

    )

if __name__ == "__main__":
    main(split_date='2020-01-01', days=14)