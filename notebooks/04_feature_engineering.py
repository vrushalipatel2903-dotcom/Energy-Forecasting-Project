import pandas as pd
import numpy as np

print("Loading hourly data...")
df = pd.read_csv('data/processed/energydata_hourly.csv', index_col='date', parse_dates=True)

# 1. Time-based & Cyclical features
print("Adding time-based features...")
df['hour'] = df.index.hour
df['dayofweek'] = df.index.dayofweek
df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)

# Cyclical encoding to help ML models understand that hour 23 is close to hour 0
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)

# 2. Lagged features (1 hour, 24 hours, and 168 hours for the week)
print("Adding lag features...")
df['lag_1'] = df['Appliances'].shift(1)
df['lag_24'] = df['Appliances'].shift(24)
df['lag_168'] = df['Appliances'].shift(168)

# 3. Rolling window features (must shift first to prevent data leakage)
print("Adding rolling window features...")
df['roll_mean_24'] = df['Appliances'].shift(1).rolling(window=24).mean()
df['roll_std_24'] = df['Appliances'].shift(1).rolling(window=24).std()

# 4. Clean up missing values caused by lagging 168 hours
df_features = df.dropna()

# 5. Save the enriched dataset
df_features.to_csv('energydata_features.csv')
print("✅ Feature engineering complete! Data saved as 'energydata_features.csv'")