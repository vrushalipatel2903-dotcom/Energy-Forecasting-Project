import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

print("Starting Forecasting Pipeline...")

# 1. Load Processed Data
df = pd.read_csv('data/processed/energydata_features.csv', index_col='date', parse_dates=True)
target = 'Appliances'
test_size = 14 * 24
forecast_horizon = 24

train = df.iloc[:-test_size].copy()
test = df.iloc[-test_size:].copy()
actuals = test[target].iloc[:forecast_horizon]

# 2. Initialize Outputs DataFrame
forecasts = pd.DataFrame(index=actuals.index)
forecasts['actual'] = actuals.values

# 3. Generate Benchmark Forecasts
forecasts['mean'] = train[target].mean()
forecasts['naive'] = train[target].iloc[-1]
forecasts['seasonal_naive_daily'] = train[target].iloc[-24:].values
forecasts['seasonal_naive_weekly'] = train[target].iloc[-168:-168+forecast_horizon].values

y1, yT = train[target].iloc[0], train[target].iloc[-1]
drift_slope = (yT - y1) / (len(train) - 1)
forecasts['drift'] = [yT + drift_slope * h for h in range(1, forecast_horizon + 1)]

# 4. Generate Machine Learning Forecast (XGBoost)
X_train, y_train = train.drop(columns=[target]), train[target]
X_test_24 = test.drop(columns=[target]).iloc[:forecast_horizon]

model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)
forecasts['feature_model'] = model.predict(X_test_24)

# 5. Save all forecasts to outputs folder
forecasts.to_csv('outputs/forecasts/all_forecasts.csv')
print("✅ Saved forecasts to 'outputs/forecasts/all_forecasts.csv'")

# 6. Calculate Metrics (MAE, RMSE, MASE, Bias)
results = []
naive_mae = mean_absolute_error(train[target].iloc[1:], train[target].iloc[:-1])

for col in forecasts.columns:
    if col == 'actual': 
        continue
    
    rmse = np.sqrt(mean_squared_error(forecasts['actual'], forecasts[col]))
    mae = mean_absolute_error(forecasts['actual'], forecasts[col])
    bias = np.mean(forecasts[col] - forecasts['actual'])
    mase = mae / naive_mae if naive_mae != 0 else np.nan
    
    results.append({
        'model': col, 
        'MAE': round(mae, 2), 
        'RMSE': round(rmse, 2), 
        'MASE': round(mase, 3), 
        'Bias': round(bias, 2)
    })

# 7. Save model comparison metrics to outputs folder
metrics_df = pd.DataFrame(results)
metrics_df.to_csv('outputs/metrics/model_comparison.csv', index=False)
print("✅ Saved metrics to 'outputs/metrics/model_comparison.csv'")
print("\n🎉 Pipeline completed successfully!")

import matplotlib.pyplot as plt

print("Generating and saving figures...")

# --- Plot 1: Forecast Comparison ---
plt.figure(figsize=(14, 7))
plt.plot(forecasts.index, forecasts['actual'], label='Actual Usage', color='black', linewidth=2)
plt.plot(forecasts.index, forecasts['seasonal_naive_daily'], label='Daily Seasonal Naive', linestyle='--', color='blue')
plt.plot(forecasts.index, forecasts['feature_model'], label='XGBoost Forecast', linestyle='-.', color='green')

plt.title('24-Hour Forecast Comparison vs Actuals')
plt.xlabel('Date')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
# Save the figure instead of just showing it
plt.savefig('outputs/figures/forecast_comparison.png')
plt.close()

# --- Plot 2: Feature Importance (XGBoost) ---
plt.figure(figsize=(10, 6))
importances = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(10)
importances.plot(kind='bar', color='teal')
plt.title('Top 10 Most Important Features (XGBoost)')
plt.ylabel('Importance Score')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
# Save the figure
plt.savefig('outputs/figures/feature_importance.png')
plt.close()

# --- Plot 3: Error Diagnostics Bar Chart ---
plt.figure(figsize=(10, 6))
# Exclude actuals and plot just the RMSE for the models
rmse_scores = metrics_df.set_index('model')['RMSE'].sort_values()
rmse_scores.plot(kind='barh', color='coral')
plt.title('Model Comparison: RMSE Scores (Lower is Better)')
plt.xlabel('RMSE (Wh)')
plt.tight_layout()
# Save the figure
plt.savefig('outputs/figures/error_diagnostics.png')
plt.close()

print("✅ Figures successfully saved to 'outputs/figures/' folder!")