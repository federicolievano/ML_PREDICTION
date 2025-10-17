"""
Simplified Machine Learning Models Module

This module contains implementations of various regression models for comparison.
No TensorFlow/Keras dependencies for simplicity.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import logging
import joblib
import os

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    A class to train and evaluate multiple regression models.
    """
    
    def __init__(self, models_dir: str = "models"):
        """
        Initialize the ModelTrainer.
        
        Args:
            models_dir (str): Directory to save trained models
        """
        self.models_dir = models_dir
        self.models = {}
        self.results = {}
        
        # Create models directory if it doesn't exist
        os.makedirs(models_dir, exist_ok=True)
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray) -> dict:
        """
        Train all models and return comprehensive results.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            
        Returns:
            dict: Results for all models
        """
        logger.info("Training all models...")
        
        # Define all models
        models = {
            'LinearRegression': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=0.1),
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
            'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
        }
        
        all_results = {}
        
        for name, model in models.items():
            logger.info(f"Training {name}...")
            
            # Train the model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred_train = model.predict(X_train)
            y_pred_val = model.predict(X_val)
            
            # Calculate metrics
            train_metrics = self._calculate_metrics(y_train, y_pred_train)
            val_metrics = self._calculate_metrics(y_val, y_pred_val)
            
            all_results[name] = {
                'model': model,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics
            }
            
            # Save the model
            self._save_model(model, name)
            
            logger.info(f"{name} - Val RMSE: {val_metrics['rmse']:.4f}, Val R²: {val_metrics['r2']:.4f}")
        
        self.results = all_results
        return all_results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """
        Calculate regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            dict: Dictionary containing metrics
        """
        return {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred)
        }
    
    def _save_model(self, model, name: str):
        """
        Save a trained model.
        
        Args:
            model: The trained model
            name: Name of the model
        """
        # All models are sklearn models, save as .pkl
        joblib.dump(model, os.path.join(self.models_dir, f'{name.lower()}.pkl'))
    
    def get_best_model(self) -> tuple:
        """
        Get the best performing model based on validation R² score.
        
        Returns:
            tuple: (model_name, model, metrics)
        """
        if not self.results:
            raise ValueError("No models have been trained yet.")
        
        best_model_name = None
        best_r2 = -np.inf
        
        for name, result in self.results.items():
            r2 = result['val_metrics']['r2']
            if r2 > best_r2:
                best_r2 = r2
                best_model_name = name
        
        return best_model_name, self.results[best_model_name]['model'], self.results[best_model_name]['val_metrics']
    
    def compare_models(self) -> pd.DataFrame:
        """
        Compare all trained models.
        
        Returns:
            pd.DataFrame: Comparison table of model performance
        """
        if not self.results:
            raise ValueError("No models have been trained yet.")
        
        comparison_data = []
        
        for name, result in self.results.items():
            val_metrics = result['val_metrics']
            comparison_data.append({
                'Model': name,
                'RMSE': val_metrics['rmse'],
                'MAE': val_metrics['mae'],
                'R²': val_metrics['r2']
            })
        
        return pd.DataFrame(comparison_data).sort_values('R²', ascending=False)
