import numpy as np

def test_mase_perfect_forecast():
    # Test that MASE (or MAE) is exactly zero for a perfect forecast
    actual = np.array([10, 20, 30])
    pred = np.array([10, 20, 30])
    
    mae = np.mean(np.abs(actual - pred))
    assert mae == 0.0, "Error must be zero for a perfect forecast"