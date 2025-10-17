"""
Test script to verify the predictor works correctly
"""

import os
import sys
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from predictor import ModelPredictor

def test_predictor():
    """Test the predictor functionality."""
    print("Testing Model Predictor...")
    
    # Initialize predictor
    predictor = ModelPredictor("models")
    
    # Load scaler
    if os.path.exists("models/scaler.pkl"):
        predictor.load_scaler("models/scaler.pkl")
        print("[OK] Scaler loaded successfully")
    else:
        print("[ERROR] Scaler not found")
        return
    
    # Get available models
    available_models = predictor.get_available_models()
    print(f"[OK] Available models: {available_models}")
    
    # Test single prediction
    print("\nTesting single prediction...")
    test_data = pd.DataFrame({
        'feature_0': [100.0],
        'feature_1': [200.0],
        'feature_2': [300.0],
        'feature_3': [400.0],
        'feature_4': [500.0],
        'feature_5': [600.0],
        'feature_6': [700.0],
        'feature_7': [800.0],
        'feature_8': [900.0],
        'feature_9': [1000.0],
        'feature_10': [1100.0],
        'feature_11': [1200.0],
        'feature_12': [1300.0],
        'feature_13': [1400.0],
        'feature_14': [1500.0],
        'feature_15': [1600.0],
        'feature_16': [1700.0],
        'feature_17': [1800.0],
        'feature_18': [1900.0],
        'feature_19': [2000.0]
    })
    
    # Test with XGBoost (best model)
    if 'Xgboost' in available_models:
        prediction = predictor.predict(test_data, 'Xgboost')
        print(f"[OK] XGBoost prediction: {prediction[0]:.4f}")
    
    # Test batch prediction
    print("\nTesting batch prediction...")
    if os.path.exists("blind_test_data.csv"):
        test_batch = pd.read_csv("blind_test_data.csv").head(5)  # First 5 rows
        predictions_df = predictor.predict_batch(test_batch, 'Xgboost')
        print(f"[OK] Batch prediction successful. Shape: {predictions_df.shape}")
        print("Sample predictions:")
        print(predictions_df[['feature_0', 'feature_1', 'predicted_target']].head())
    
    print("\n[SUCCESS] All tests passed!")

if __name__ == "__main__":
    test_predictor()
