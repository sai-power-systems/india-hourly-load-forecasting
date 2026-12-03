import pandas as pd

def add_time_features(df):
    df = df.copy()
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    return df

def add_lag_features(df, target_col='load'):
    df = df.copy()
    for lag in [1, 24, 48, 168]:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    df[f'{target_col}_roll_24h'] = df[target_col].shift(1).rolling(24).mean()
    return df

def add_temp_features(df, temp_col='temperature'):
    df = df.copy()
    if temp_col in df.columns:
        df['temp_squared'] = df[temp_col] ** 2
    return df

def build_features(df):
    df = add_time_features(df)
    df = add_lag_features(df)
    df = add_temp_features(df)
    return df.dropna()
