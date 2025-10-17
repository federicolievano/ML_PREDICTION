"""
Simplified Training Script (without TensorFlow)

This script trains multiple regression models and saves them for later use.
"""

import os
import sys
import logging
import joblib
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader, explore_data

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_models_simple():
    """
    Train models without TensorFlow for initial testing.
    """
    from sklearn.linear_model import LinearRegression, Ridge, Lasso
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import xgboost as xgb
    
    logger.info("Starting simplified model training...")
    
    # File paths
    train_path = "training_data.csv"
    test_path = "blind_test_data.csv"
    
    # Check if files exist
    if not os.path.exists(train_path):
        logger.error(f"Training data not found at {train_path}")
        return
    
    if not os.path.exists(test_path):
        logger.error(f"Test data not found at {test_path}")
        return
    
    # Explore the data
    logger.info("Exploring training data...")
    train_stats = explore_data(train_path)
    logger.info(f"Training data shape: {train_stats['shape']}")
    logger.info(f"Features: {len([col for col in train_stats['columns'] if col != 'target'])}")
    
    # Initialize data loader
    data_loader = DataLoader(train_path, test_path)
    
    # Load and preprocess training data
    logger.info("Loading and preprocessing training data...")
    X_train, X_val, y_train, y_val = data_loader.load_training_data()
    
    # Save the scaler for later use
    os.makedirs("models", exist_ok=True)
    joblib.dump(data_loader.scaler, "models/scaler.pkl")
    logger.info("Scaler saved to models/scaler.pkl")
    
    # Define models
    models = {
        'LinearRegression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.1),
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
    }
    
    results = {}
    
    # Train each model
    for name, model in models.items():
        logger.info(f"Training {name}...")
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred_train = model.predict(X_train)
        y_pred_val = model.predict(X_val)
        
        # Calculate metrics
        train_metrics = {
            'mse': mean_squared_error(y_train, y_pred_train),
            'rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'mae': mean_absolute_error(y_train, y_pred_train),
            'r2': r2_score(y_train, y_pred_train)
        }
        
        val_metrics = {
            'mse': mean_squared_error(y_val, y_pred_val),
            'rmse': np.sqrt(mean_squared_error(y_val, y_pred_val)),
            'mae': mean_absolute_error(y_val, y_pred_val),
            'r2': r2_score(y_val, y_pred_val)
        }
        
        results[name] = {
            'model': model,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics
        }
        
        # Save the model
        joblib.dump(model, f"models/{name.lower()}.pkl")
        
        logger.info(f"{name} - Val RMSE: {val_metrics['rmse']:.4f}, Val R²: {val_metrics['r2']:.4f}")
    
    # Find best model
    best_model_name = None
    best_r2 = -np.inf
    
    for name, result in results.items():
        r2 = result['val_metrics']['r2']
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
    
    logger.info(f"Best model: {best_model_name} (R² = {best_r2:.4f})")
    
    # Create comparison DataFrame
    comparison_data = []
    for name, result in results.items():
        val_metrics = result['val_metrics']
        comparison_data.append({
            'Model': name,
            'RMSE': val_metrics['rmse'],
            'MAE': val_metrics['mae'],
            'R²': val_metrics['r2']
        })
    
    comparison_df = pd.DataFrame(comparison_data).sort_values('R²', ascending=False)
    logger.info("Model comparison:")
    print(comparison_df.to_string(index=False))
    
    # Save comparison results
    comparison_df.to_csv("models/model_comparison.csv", index=False)
    logger.info("Model comparison saved to models/model_comparison.csv")
    
    # Test prediction on blind test data
    logger.info("Testing prediction on blind test data...")
    try:
        # Load test data
        test_data = pd.read_csv(test_path)
        logger.info(f"Blind test data shape: {test_data.shape}")
        
        # Make predictions with the best model
        best_model = results[best_model_name]['model']
        predictions = best_model.predict(data_loader.scaler.transform(test_data))
        
        # Create predictions DataFrame
        predictions_df = test_data.copy()
        predictions_df['predicted_target'] = predictions
        
        # Save predictions
        predictions_df.to_csv("blind_test_predictions.csv", index=False)
        logger.info(f"Predictions saved to blind_test_predictions.csv")
        logger.info(f"Sample predictions: {predictions[:5]}")
        
    except Exception as e:
        logger.error(f"Error making predictions: {e}")
    
    logger.info("Training process completed!")


if __name__ == "__main__":
    train_models_simple()
