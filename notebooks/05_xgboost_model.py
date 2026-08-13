import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

print("Loading feature-engineered data...")
df = pd.read_csv('data/processed/energydata_features.csv', index_col='date', parse_dates=True)
target = 'Appliances'

# 1. Define Features (X) and Target (y)
X = df.drop(columns=[target])
y = df[target]

# 2. Train/Test Split (14 days = 336 hours)
test_size = 14 * 24
X_train, X_test = X.iloc[:-test_size].copy(), X.iloc[-test_size:].copy()
y_train, y_test = y.iloc[:-test_size].copy(), y.iloc[-test_size:].copy()

# 3. Define 24-Hour Forecast Horizon
forecast_horizon = 24
X_test_24 = X_test.iloc[:forecast_horizon]
y_test_24 = y_test.iloc[:forecast_horizon]

# 4. Train the XGBoost Model
print("Training XGBoost model... (This is usually much faster than SARIMA!)")
model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 5. Forecast the Next 24 Hours
print("Generating forecast...")
predictions = model.predict(X_test_24)

# 6. Evaluate Performance
rmse = np.sqrt(mean_squared_error(y_test_24, predictions))
mae = mean_absolute_error(y_test_24, predictions)

print("\n--- XGBoost Forecast Performance ---")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")

# 7. Plot 1: Feature Importances (Crucial for Part 9 of your report)
plt.figure(figsize=(10, 5))
# Get the top 10 most important features
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
importances.plot(kind='bar', color='teal')
plt.title('Top 10 Most Important Features (XGBoost)')
plt.ylabel('Importance Score')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 8. Plot 2: Forecast vs Actuals
plt.figure(figsize=(12, 6))
plt.plot(y_test_24.index, y_test_24.values, label='Actual Usage', color='black')
plt.plot(y_test_24.index, predictions, label='XGBoost Forecast', color='green', linestyle='--', marker='o')

plt.title(f'XGBoost 24-Hour Forecast (RMSE: {rmse:.2f})')
plt.xlabel('Date')
plt.ylabel('Energy (Wh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()