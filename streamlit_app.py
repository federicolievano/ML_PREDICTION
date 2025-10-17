"""
Streamlit Web Application for ML Predictions

This app provides an interactive interface for making predictions using trained models.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import logging
import plotly.express as px
import plotly.graph_objects as go

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from predictor import ModelPredictor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="ML Regression Predictor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_model_comparison():
    """Load model comparison results."""
    try:
        if os.path.exists("models/model_comparison.csv"):
            return pd.read_csv("models/model_comparison.csv")
        return None
    except Exception as e:
        st.error(f"Error loading model comparison: {e}")
        return None


def initialize_predictor():
    """Initialize the model predictor."""
    try:
        predictor = ModelPredictor("models")
        
        # Load scaler if available
        if os.path.exists("models/scaler.pkl"):
            predictor.load_scaler("models/scaler.pkl")
        
        return predictor
    except Exception as e:
        st.error(f"Error initializing predictor: {e}")
        return None


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🤖 ML Regression Predictor</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", ["Home", "Single Prediction", "Batch Prediction", "Model Comparison"])
    
    # Initialize predictor
    predictor = initialize_predictor()
    
    if page == "Home":
        show_home_page()
    elif page == "Single Prediction":
        show_single_prediction_page(predictor)
    elif page == "Batch Prediction":
        show_batch_prediction_page(predictor)
    elif page == "Model Comparison":
        show_model_comparison_page()


def show_home_page():
    """Display the home page."""
    st.markdown("## Welcome to the ML Regression Predictor! 🎯")
    
    st.markdown("""
    This application allows you to make predictions using trained machine learning models.
    
    ### Features:
    - **Single Prediction**: Make predictions for individual samples
    - **Batch Prediction**: Upload CSV files for bulk predictions
    - **Model Comparison**: View performance metrics of different models
    
    ### Available Models:
    - Linear Regression
    - Ridge Regression
    - Lasso Regression
    - Random Forest
    - XGBoost
    """)
    
    # Check if models are available
    if os.path.exists("models"):
        model_files = [f for f in os.listdir("models") if f.endswith('.pkl')]
        if model_files:
            st.success(f"✅ {len(model_files)} trained models found!")
            
            # Show available models
            st.markdown("### Available Models:")
            for model_file in model_files:
                model_name = model_file.split('.')[0].title()
                st.write(f"- {model_name}")
        else:
            st.warning("⚠️ No trained models found. Please run the training script first.")
    else:
        st.warning("⚠️ Models directory not found. Please run the training script first.")
    
    # Instructions
    st.markdown("""
    ### Getting Started:
    1. Make sure you have trained models in the `models/` directory
    2. Use the navigation menu to access different features
    3. For single predictions, input feature values manually
    4. For batch predictions, upload a CSV file with the same feature structure
    """)


def show_single_prediction_page(predictor):
    """Display the single prediction page."""
    st.markdown("## Single Prediction 🔮")
    
    if predictor is None:
        st.error("Predictor not initialized. Please check if models are available.")
        return
    
    # Get available models
    available_models = predictor.get_available_models()
    
    if not available_models:
        st.error("No trained models found. Please run the training script first.")
        return
    
    # Model selection
    selected_model = st.selectbox("Select a model:", available_models)
    
    st.markdown("### Input Features")
    st.markdown("Enter values for each feature (feature_0 to feature_19):")
    
    # Create input fields for each feature
    feature_values = {}
    cols = st.columns(4)  # 4 columns for better layout
    
    for i in range(20):
        with cols[i % 4]:
            feature_values[f'feature_{i}'] = st.number_input(
                f'Feature {i}',
                value=0.0,
                format="%.2f",
                key=f'feature_{i}'
            )
    
    # Make prediction button
    if st.button("Make Prediction", type="primary"):
        try:
            # Convert to DataFrame
            input_data = pd.DataFrame([feature_values])
            
            # Make prediction
            prediction = predictor.predict(input_data, selected_model)
            
            # Display result
            st.markdown("### Prediction Result")
            st.markdown(f"""
            <div class="success-message">
                <h3>Predicted Target Value: {prediction[0]:.4f}</h3>
                <p>Model used: {selected_model}</p>
            </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"Error making prediction: {e}")


def show_batch_prediction_page(predictor):
    """Display the batch prediction page."""
    st.markdown("## Batch Prediction 📊")
    
    if predictor is None:
        st.error("Predictor not initialized. Please check if models are available.")
        return
    
    # Get available models
    available_models = predictor.get_available_models()
    
    if not available_models:
        st.error("No trained models found. Please run the training script first.")
        return
    
    # Model selection
    selected_model = st.selectbox("Select a model:", available_models)
    
    # File upload
    st.markdown("### Upload CSV File")
    uploaded_file = st.file_uploader(
        "Choose a CSV file with features (feature_0 to feature_19)",
        type="csv"
    )
    
    if uploaded_file is not None:
        try:
            # Read the uploaded file
            df = pd.read_csv(uploaded_file)
            
            st.markdown("### Uploaded Data Preview")
            st.dataframe(df.head())
            
            # Check if the file has the right structure
            expected_features = [f'feature_{i}' for i in range(20)]
            missing_features = [f for f in expected_features if f not in df.columns]
            
            if missing_features:
                st.error(f"Missing features: {missing_features}")
                st.info("Please ensure your CSV file contains columns: feature_0, feature_1, ..., feature_19")
            else:
                # Make predictions
                if st.button("Make Predictions", type="primary"):
                    try:
                        with st.spinner("Making predictions..."):
                            predictions_df = predictor.predict_batch(df, selected_model)
                        
                        st.markdown("### Predictions")
                        st.dataframe(predictions_df)
                        
                        # Download button
                        csv = predictions_df.to_csv(index=False)
                        st.download_button(
                            label="Download Predictions as CSV",
                            data=csv,
                            file_name="predictions.csv",
                            mime="text/csv"
                        )
                        
                        # Summary statistics
                        st.markdown("### Prediction Summary")
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Total Predictions", len(predictions_df))
                        
                        with col2:
                            st.metric("Mean Prediction", f"{predictions_df['predicted_target'].mean():.4f}")
                        
                        with col3:
                            st.metric("Std Prediction", f"{predictions_df['predicted_target'].std():.4f}")
                        
                        # Visualization
                        st.markdown("### Prediction Distribution")
                        fig = px.histogram(
                            predictions_df, 
                            x='predicted_target',
                            title="Distribution of Predictions",
                            nbins=30
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"Error making predictions: {e}")
        
        except Exception as e:
            st.error(f"Error reading file: {e}")


def show_model_comparison_page():
    """Display the model comparison page."""
    st.markdown("## Model Comparison 📈")
    
    # Load comparison data
    comparison_df = load_model_comparison()
    
    if comparison_df is None:
        st.error("No model comparison data found. Please run the training script first.")
        return
    
    st.markdown("### Model Performance Metrics")
    st.dataframe(comparison_df, use_container_width=True)
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### RMSE Comparison")
        fig_rmse = px.bar(
            comparison_df, 
            x='Model', 
            y='RMSE',
            title="Root Mean Square Error by Model",
            color='RMSE',
            color_continuous_scale='Reds'
        )
        fig_rmse.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_rmse, use_container_width=True)
    
    with col2:
        st.markdown("### R² Score Comparison")
        fig_r2 = px.bar(
            comparison_df, 
            x='Model', 
            y='R²',
            title="R² Score by Model",
            color='R²',
            color_continuous_scale='Greens'
        )
        fig_r2.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_r2, use_container_width=True)
    
    # Best model highlight
    best_model = comparison_df.loc[comparison_df['R²'].idxmax()]
    st.markdown(f"""
    <div class="metric-card">
        <h3>🏆 Best Performing Model</h3>
        <p><strong>Model:</strong> {best_model['Model']}</p>
        <p><strong>R² Score:</strong> {best_model['R²']:.4f}</p>
        <p><strong>RMSE:</strong> {best_model['RMSE']:.4f}</p>
        <p><strong>MAE:</strong> {best_model['MAE']:.4f}</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
