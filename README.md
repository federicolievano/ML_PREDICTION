# ML Regression Challenge - Wizeline

A comprehensive machine learning solution for multivariate regression with multiple model comparison and deployment capabilities.

> **Simplified Version**: This solution focuses on classical ML algorithms (no TensorFlow/Keras) for maximum simplicity and easy deployment.

## 🎯 Project Overview

This project implements a complete ML pipeline for predicting target values using 20 features. It includes:

- **Multiple Model Training**: Linear Regression, Ridge, Lasso, Random Forest, and XGBoost
- **Model Comparison**: Automated evaluation and comparison of all models
- **Easy Deployment**: Streamlit web application for interactive predictions
- **Batch Processing**: Support for bulk predictions on new data
- **Model Persistence**: Save and load trained models for future use

## 📁 Project Structure

```
WIZELINE/
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Data loading and preprocessing
│   ├── models_simple.py    # Model training and evaluation
│   └── predictor.py        # Model prediction utilities
├── models/                 # Trained models directory (created after training)
├── training_data.csv       # Training dataset (800 samples)
├── blind_test_data.csv     # Test dataset (200 samples)
├── train_models_simple.py  # Main training script
├── streamlit_app.py        # Web application
├── test_predictor.py       # Testing script
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models

```bash
python train_models_simple.py
```

This will:
- Load and preprocess the training data
- Train 5 different models
- Compare model performance
- Save the best model and scaler
- Generate predictions for the blind test data

### 3. Run Web Application

```bash
python -m streamlit run streamlit_app.py
```

The web app will open in your browser with the following features:
- **Home**: Overview and model status
- **Single Prediction**: Input individual feature values
- **Batch Prediction**: Upload CSV files for bulk predictions
- **Model Comparison**: View performance metrics and visualizations

## 📊 Data Description

- **Training Data**: 800 samples with 20 features (feature_0 to feature_19) and target values
- **Test Data**: 200 samples with the same 20 features (no target values)
- **Features**: Continuous numerical values
- **Target**: Continuous numerical values (regression problem)

## 🤖 Available Models

1. **Linear Regression**: Basic linear model
2. **Ridge Regression**: Linear model with L2 regularization
3. **Lasso Regression**: Linear model with L1 regularization
4. **Random Forest**: Ensemble of decision trees
5. **XGBoost**: Gradient boosting framework

## 📈 Model Evaluation

Models are evaluated using:
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination

The best model is automatically selected based on the highest R² score on the validation set.

## 🔧 Usage Examples

### Training Models

```python
from src.data_loader import DataLoader
from src.models_simple import ModelTrainer

# Load data
data_loader = DataLoader("training_data.csv", "blind_test_data.csv")
X_train, X_val, y_train, y_val = data_loader.load_training_data()

# Train models
trainer = ModelTrainer("models")
results = trainer.train_all_models(X_train, y_train, X_val, y_val)

# Get best model
best_name, best_model, best_metrics = trainer.get_best_model()
```

### Making Predictions

```python
from src.predictor import ModelPredictor

# Initialize predictor
predictor = ModelPredictor("models")
predictor.load_scaler("models/scaler.pkl")

# Single prediction
input_data = pd.DataFrame([[1, 2, 3, ...]])  # 20 features
prediction = predictor.predict(input_data, "XGBoost")

# Batch prediction
predictions_df = predictor.predict_batch(test_data, "XGBoost")
```

## 🌐 Web Application Features

### Single Prediction
- Input 20 feature values manually
- Select from available trained models
- Get instant predictions

### Batch Prediction
- Upload CSV files with feature columns
- Download predictions as CSV
- View prediction statistics and distributions

### Model Comparison
- Performance metrics table
- Interactive visualizations
- Best model identification

## 🧪 Testing

Test the predictor functionality:

```bash
python test_predictor.py
```

This will verify that:
- Models can be loaded correctly
- Predictions work with both single and batch data
- All components are functioning properly

## 📋 Requirements

- Python 3.8+
- See `requirements.txt` for complete dependency list

### Simplified Dependencies (No TensorFlow)
- scikit-learn
- xgboost  
- streamlit
- plotly
- joblib
- numpy
- pandas

## 🔄 Production Deployment

For production deployment:

1. **Model Retraining**: Use `train_models_simple.py` to retrain models with new data
2. **Model Versioning**: Save models with timestamps for version control
3. **API Deployment**: Convert Streamlit app to FastAPI for production
4. **Monitoring**: Add logging and performance monitoring
5. **Data Pipeline**: Implement automated data preprocessing pipeline

## 📝 Notes

- The scaler is fitted only on training data to prevent data leakage
- Models are saved as `.pkl` files (sklearn format)
- The web app automatically detects available models
- All predictions are made on scaled features

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is part of the Wizeline AI Engineering Hiring Challenge.
