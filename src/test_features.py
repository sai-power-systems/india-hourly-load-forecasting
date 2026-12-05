from src.features import load_data, build_features

df = load_data()
print("Raw:", df.shape)
print(df.head())

df_feat = build_features(df)
print("\nWith features:", df_feat.shape)
print(df_feat.head(2).to_string())
print("\nDate range:", df_feat.index.min(), "to", df_feat.index.max())