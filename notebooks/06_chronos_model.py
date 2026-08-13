import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from chronos import ChronosPipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error

print("Loading data...")
df = pd.read_csv('data/processed/energydata_hourly.csv', index_col='date', parse_dates=True)
target = 'Appliances'

# 1. Train/Test Split (Same as previous models)
test_size = 14 * 24
train = df.iloc[:-test_size][target]
test = df.iloc[-test_size:][target]

# We are forecasting the next 24 hours
forecast_horizon = 24
actuals = test.iloc[:forecast_horizon]

# 2. Initialize the Chronos Pipeline
print("Initializing Chronos Foundation Model (downloading if first time)...")
pipeline = ChronosPipeline.from_pretrained(
    "amazon/chronos-t5-tiny",
    device_map="cpu",  # Forces CPU usage to avoid GPU setup errors on standard machines
    torch_dtype=torch.float32,
)

# 3. Prepare the context data
# Chronos expects a 1D tensor of the historical data
print("Generating forecast...")
context = torch.tensor(train.values, dtype=torch.float32)

# 4. Predict the next 24 hours
# Chronos generates multiple sample paths (trajectories). We'll generate 20 paths.
forecast_samples = pipeline.predict(
    context,
    prediction_length=forecast_horizon,
    num_samples=20
)

# 5. Extract the median (50th percentile) prediction and confidence intervals
# forecast_samples shape: [1, num_samples, prediction_length]
samples = forecast_samples[0].numpy()
median_forecast = np.quantile(samples, 0.5, axis=0)
lower_bound = np.quantile(samples, 0.1, axis=0) # 10th percentile
upper_bound = np.quantile(samples, 0.9, axis=0) # 90th percentile

# 6. Evaluate Performance
rmse = np.sqrt(mean_squared_error(actuals, median_forecast))
mae = mean_absolute_error(actuals, median_forecast)

print("\n--- Chronos Foundation Model Performance ---")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")

# 7. Plot Forecast vs Actuals
plt.figure(figsize=(12, 6))
plt.plot(actuals.index, actuals.values, label='Actual Usage', color='black')
plt.plot(actuals.index, median_forecast, label='Chronos Median Forecast', color='purple', linestyle='--')

# Shade the prediction interval
plt.fill_between(actuals.index, 
                 lower_bound, 
                 upper_bound, 
                 color='purple', alpha=0.15, label='80% Prediction Interval')

plt.title(f'Chronos 24-Hour Forecast (RMSE: {rmse:.2f})')
plt.xlabel('Date')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# --- Calculate MASE and Bias for Chronos ---
naive_mae = mean_absolute_error(train.iloc[1:], train.iloc[:-1])
bias = np.mean(median_forecast - actuals.values)
mase = mae / naive_mae if naive_mae != 0 else np.nan

print(f"Chronos Bias: {bias:.2f}")
print(f"Chronos MASE: {mase:.3f}")