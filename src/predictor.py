"""
Prediction Module

This module handles loading trained models and making predictions on new data.
"""

import numpy as np
import pandas as pd
import joblib
import os
import logging
from typing import Union, List
# TensorFlow/Keras support removed for simplicity

logger = logging.getLogger(__name__)


class ModelPredictor:
    """
    A class to load trained models and make predictions.
    """
    
    def __init__(self, models_dir: str = "models"):
        """
        Initialize the ModelPredictor.
        
        Args:
            models_dir (str): Directory containing trained models
        """
        self.models_dir = models_dir
        self.loaded_models = {}
        self.scaler = None
    
    def load_model(self, model_name: str):
        """
        Load a trained model from disk.
        
        Args:
            model_name (str): Name of the model to load
        """
        model_path = os.path.join(self.models_dir, f"{model_name.lower()}.pkl")
        h5_path = os.path.join(self.models_dir, f"{model_name.lower()}.h5")
        
        if os.path.exists(model_path):
            # Load sklearn model
            self.loaded_models[model_name] = joblib.load(model_path)
            logger.info(f"Loaded {model_name} from {model_path}")
        elif os.path.exists(h5_path):
            # Skip .h5 files (Keras models not supported in simplified version)
            logger.warning(f"Keras model {model_name} not supported in simplified version")
        else:
            raise FileNotFoundError(f"Model {model_name} not found in {self.models_dir}")
    
    def load_scaler(self, scaler_path: str):
        """
        Load the fitted scaler.
        
        Args:
            scaler_path (str): Path to the saved scaler
        """
        self.scaler = joblib.load(scaler_path)
        logger.info(f"Loaded scaler from {scaler_path}")
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame], model_name: str) -> np.ndarray:
        """
        Make predictions using a loaded model.
        
        Args:
            X: Input features
            model_name (str): Name of the model to use for prediction
            
        Returns:
            np.ndarray: Predictions
        """
        if model_name not in self.loaded_models:
            self.load_model(model_name)
        
        model = self.loaded_models[model_name]
        
        # Scale the input if scaler is available
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X
        
        # Make predictions (all models are sklearn models)
        predictions = model.predict(X_scaled)
        
        return predictions
    
    def predict_batch(self, X: Union[np.ndarray, pd.DataFrame], model_name: str) -> pd.DataFrame:
        """
        Make predictions on a batch of data and return results as DataFrame.
        
        Args:
            X: Input features
            model_name (str): Name of the model to use for prediction
            
        Returns:
            pd.DataFrame: DataFrame with predictions
        """
        # Ensure model is loaded
        if model_name not in self.loaded_models:
            self.load_model(model_name)
        
        # Get the model (not the scaler!)
        model = self.loaded_models[model_name]
        
        # Scale the input if scaler is available
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X
        
        # Make predictions using the model (not the scaler!)
        predictions = model.predict(X_scaled)
        
        # Create DataFrame with predictions
        if isinstance(X, pd.DataFrame):
            result_df = X.copy()
        else:
            # Create feature columns if X is numpy array
            feature_cols = [f'feature_{i}' for i in range(X.shape[1])]
            result_df = pd.DataFrame(X, columns=feature_cols)
        
        result_df['predicted_target'] = predictions
        
        return result_df
    
    def get_available_models(self) -> List[str]:
        """
        Get list of available trained models.
        
        Returns:
            List[str]: List of available model names
        """
        available_models = []
        
        # Files to exclude (not models)
        exclude_files = {'scaler.pkl', 'model_comparison.csv'}
        
        for file in os.listdir(self.models_dir):
            if file.endswith('.pkl') and file not in exclude_files:
                model_name = file.split('.')[0].title()
                available_models.append(model_name)
        
        return available_models


def load_and_predict_blind_test(model_name: str, test_data_path: str, 
                               models_dir: str = "models", 
                               scaler_path: str = "models/scaler.pkl") -> pd.DataFrame:
    """
    Convenience function to load a model and predict on blind test data.
    
    Args:
        model_name (str): Name of the model to use
        test_data_path (str): Path to the blind test data
        models_dir (str): Directory containing trained models
        scaler_path (str): Path to the saved scaler
        
    Returns:
        pd.DataFrame: DataFrame with predictions
    """
    # Initialize predictor
    predictor = ModelPredictor(models_dir)
    
    # Load scaler
    if os.path.exists(scaler_path):
        predictor.load_scaler(scaler_path)
    
    # Load test data
    test_data = pd.read_csv(test_data_path)
    
    # Make predictions
    predictions_df = predictor.predict_batch(test_data, model_name)
    
    return predictions_df
