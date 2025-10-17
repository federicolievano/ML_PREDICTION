"""
Data Loading and Preprocessing Module

This module handles loading and preprocessing of the training and test datasets.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """
    A class to handle data loading and preprocessing operations.
    """
    
    def __init__(self, train_path: str, test_path: str = None):
        """
        Initialize the DataLoader.
        
        Args:
            train_path (str): Path to the training data CSV file
            test_path (str, optional): Path to the test data CSV file
        """
        self.train_path = train_path
        self.test_path = test_path
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def load_training_data(self) -> tuple:
        """
        Load and preprocess the training data.
        
        Returns:
            tuple: (X_train, X_val, y_train, y_val) - Training and validation sets
        """
        logger.info(f"Loading training data from {self.train_path}")
        
        # Load the data
        df = pd.read_csv(self.train_path)
        logger.info(f"Training data shape: {df.shape}")
        
        # Separate features and target
        X = df.drop('target', axis=1)
        y = df['target']
        
        # Split into train and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Fit scaler on training data and transform both sets
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        self.is_fitted = True
        
        logger.info(f"Training set shape: {X_train_scaled.shape}")
        logger.info(f"Validation set shape: {X_val_scaled.shape}")
        
        return X_train_scaled, X_val_scaled, y_train.values, y_val.values
    
    def load_test_data(self) -> np.ndarray:
        """
        Load and preprocess the test data.
        
        Returns:
            np.ndarray: Scaled test features
        """
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted on training data first. Call load_training_data() first.")
        
        logger.info(f"Loading test data from {self.test_path}")
        
        # Load the test data
        df = pd.read_csv(self.test_path)
        logger.info(f"Test data shape: {df.shape}")
        
        # Transform using fitted scaler
        X_test_scaled = self.scaler.transform(df)
        
        return X_test_scaled
    
    def get_feature_names(self) -> list:
        """
        Get the feature names from the training data.
        
        Returns:
            list: List of feature names
        """
        df = pd.read_csv(self.train_path)
        return [col for col in df.columns if col != 'target']


def explore_data(data_path: str) -> dict:
    """
    Perform basic data exploration.
    
    Args:
        data_path (str): Path to the data CSV file
        
    Returns:
        dict: Dictionary containing data statistics
    """
    df = pd.read_csv(data_path)
    
    stats = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'basic_stats': df.describe().to_dict()
    }
    
    return stats
