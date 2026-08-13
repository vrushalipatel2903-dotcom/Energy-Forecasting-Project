import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf
from sklearn.metrics import mean_squared_error, mean_absolute_error
import itertools
import warnings

# Ignore convergence warnings to keep the output clean during the grid search
warnings.filterwarnings("ignore") 

# 1. Load Data
df = pd.read_csv('data/processed/energydata_hourly.csv', index_col='date', parse_dates=True)
target = 'Appliances'

# ==========================================
# PART 1 & 4: EDA & STATIONARITY TESTING
# ==========================================

print("--- Plotting Seasonal Decomposition ---")
# Decompose the time series to check for components (Period = 24 for daily seasonality)
decomposition = seasonal_decompose(df[target].dropna(), model='additive', period=24)
fig = decomposition.plot()
fig.set_size_inches(12, 8)
plt.show()

def adf_test(series):
    print("--- Augmented Dickey-Fuller Test ---")
    result = adfuller(series.dropna())
    print(f'ADF Statistic: {result[0]:.4f}')
    print(f'p-value: {result[1]:.4f}')
    if result[1] <= 0.05:
        print("Conclusion: Strong evidence against the null hypothesis, data is STATIONARY.\n")
    else:
        print("Conclusion: Weak evidence against null hypothesis, data is NON-STATIONARY.\n")

adf_test(df[target])

# ==========================================
# PART 4: SARIMA GRID SEARCH & FORECASTING
# ==========================================

# Train/Test Split (Same as before: 14 days test, 24h horizon)
test_size = 14 * 24
train = df.iloc[:-test_size][target]
test = df.iloc[-test_size:][target]
forecast_horizon = 24
actuals = test.iloc[:forecast_horizon]

# 1. Grid Search setup for p, d, q
p_values = range(0, 7) # [0, 6]
d_values = range(0, 3) # [0, 2]
q_values = range(0, 7) # [0, 6]
pdq = list(itertools.product(p_values, d_values, q_values))

best_aic = float("inf")
best_params = None

# To speed up the 147-iteration grid search, we use the last 2 weeks of the training set.
train_subset = train.iloc[-14*24:]

print(f"Starting Grid Search for {len(pdq)} combinations... (This will take a few minutes)")
for param in pdq:
    try:
        model = sm.tsa.SARIMAX(train_subset, 
                               order=param, 
                               enforce_stationarity=False, 
                               enforce_invertibility=False)
        results = model.fit(disp=False)
        
        if results.aic < best_aic:
            best_aic = results.aic
            best_params = param
            
        if pdq.index(param) % 20 == 0:
            print(f"Tested {pdq.index(param)}/{len(pdq)} combinations. Best AIC so far: {best_aic:.2f} with parameters {best_params}")
    except Exception as e:
        continue

print(f"\n✅ Grid Search Complete! Best ARIMA Parameters (p,d,q): {best_params} with AIC: {best_aic:.2f}")

# 2. Fit the Final SARIMA Model
# Because we observed daily seasonality in the decomposition, we add a seasonal component (s=24)
print("\nFitting final SARIMA model on full training data with seasonal parameters...")
final_model = sm.tsa.SARIMAX(train, 
                             order=best_params, 
                             seasonal_order=(1, 0, 1, 24), # Simple daily seasonality assumption
                             enforce_stationarity=False, 
                             enforce_invertibility=False)
final_results = final_model.fit(disp=False)

# 3. Residual Analysis
residuals = final_results.resid
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(residuals, lags=48, ax=ax[0])
ax[0].set_title('ACF of SARIMA Residuals')
residuals.plot(kind='kde', ax=ax[1])
ax[1].set_title('Density Distribution of Residuals')
plt.show()

# 4. Forecasting the Next 24 Hours
forecast_obj = final_results.get_forecast(steps=forecast_horizon)
forecast_mean = forecast_obj.predicted_mean
conf_int = forecast_obj.conf_int()

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(actuals, forecast_mean))
print(f"--- SARIMA Forecast RMSE: {rmse:.2f} ---")

# 5. Plot Forecast vs Actuals with Confidence Intervals
plt.figure(figsize=(12, 6))
plt.plot(actuals.index, actuals.values, label='Actual Usage', color='black')
plt.plot(forecast_mean.index, forecast_mean.values, label='SARIMA Forecast', color='blue', linestyle='--')

# Shade the confidence interval area
plt.fill_between(conf_int.index, 
                 conf_int.iloc[:, 0], 
                 conf_int.iloc[:, 1], 
                 color='blue', alpha=0.15, label='95% Confidence Interval')

plt.title(f'SARIMA 24-Hour Forecast (RMSE: {rmse:.2f})')
plt.xlabel('Date')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# --- Calculate MASE and Bias for SARIMA ---
naive_mae = mean_absolute_error(train.iloc[1:], train.iloc[:-1])

# FIXED: Replaced 'test' and 'forecast' with the correctly matched 24-hour horizon variables
sarima_mae = mean_absolute_error(actuals, forecast_mean)
bias = np.mean(forecast_mean.values - actuals.values)
mase = sarima_mae / naive_mae if naive_mae != 0 else np.nan

print(f"SARIMA Bias: {bias:.2f}")
print(f"SARIMA MASE: {mase:.3f}")