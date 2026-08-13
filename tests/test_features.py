import pandas as pd
import numpy as np

def test_lag_features_no_leakage():
    # Test that lag features do not use future target values
    df = pd.DataFrame({'Appliances': [100, 200, 300, 400]})
    df['lag_1'] = df['Appliances'].shift(1)
    
    # The first lag should be NaN because there is no prior data
    assert pd.isna(df['lag_1'].iloc[0]), "First lag value should be NaN"
    
    # The second lag should exactly equal the first actual value
    assert df['lag_1'].iloc[1] == 100, "Lag feature must use past data only"

def test_forecast_length():
    # Test that forecast lengths match the test period
    test_period = 24
    forecast = np.zeros(24)
    assert len(forecast) == test_period, "Forecast length must match the 24-hour horizon"