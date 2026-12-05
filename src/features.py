import pandas as pd

MONTH_MAP = {
    'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
    'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
}

def load_data(load_path="../data/hourlyLoadDataIndia.xlsx",
              temp_path="../data/monthly_temp.xlsx",
              target="National Hourly Demand"):
    load = pd.read_excel(load_path)
    load['datetime'] = pd.to_datetime(load['datetime'])
    load = load.sort_values('datetime').set_index('datetime')

    # Keep only target to keep it clean, rename to 'load'
    df = load[[target]].rename(columns={target: 'load'})

    # --- Merge monthly max_temp ---
    temp = pd.read_excel(temp_path)
    temp['month_num'] = temp['Month'].map(MONTH_MAP)
    # Build a Year-Month key for both
    temp['ym'] = temp['Year'].astype(str) + "-" + temp['month_num'].astype(str).str.zfill(2)
    temp_map = dict(zip(temp['ym'], temp['max_temp']))

    df['ym'] = df.index.year.astype(str) + "-" + df.index.month.astype(str).str.zfill(2)
    df['max_temp'] = df['ym'].map(temp_map)
    df = df.drop(columns=['ym'])
    # Temp only covers 36 months, rest will be NaN - forward-fill is OK for monthly
    df['max_temp'] = df['max_temp'].ffill().bfill()

    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Time features
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)

    # Lag features - THE most important
    for lag in [1, 24, 48, 168]:
        df[f'load_lag_{lag}'] = df['load'].shift(lag)

    df['load_roll_24h'] = df['load'].shift(1).rolling(24).mean()

    # Temp - non-linear AC effect
    df['temp_squared'] = df['max_temp'] ** 2

    return df.dropna()