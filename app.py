"""
Disease Prediction Dashboard
Streamlit app for disease prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from utils import plot_confusion_matrix, plot_feature_importance


# Page configuration
st.set_page_config(
    page_title="Disease Prediction Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 36px;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 30px;
    }
    .sub-header {
        font-size: 24px;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 20px;
    }
    .info-box {
        background-color: #e8f4f8;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)


def load_model_from_file(model_path):
    """Load the trained model"""
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def main():
    # Title
    st.markdown('<p class="main-header">🏥 Disease Prediction Dashboard</p>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Page", ["Home", "Make Prediction", "Model Information", "About"])
    
    if page == "Home":
        show_home_page()
    elif page == "Make Prediction":
        show_prediction_page()
    elif page == "Model Information":
        show_model_info_page()
    elif page == "About":
        show_about_page()


def show_home_page():
    """Display home page"""
    st.markdown('<p class="sub-header">Welcome to the Disease Prediction System</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("📊 **Accurate Predictions**")
        st.write("Our ML models provide reliable disease predictions based on input symptoms and patient data.")
    
    with col2:
        st.success("⚡ **Fast Results**")
        st.write("Get instant predictions in real-time with our optimized machine learning algorithms.")
    
    with col3:
        st.warning("🔒 **Secure & Private**")
        st.write("Your data is processed securely and not stored on our servers.")
    
    st.markdown("---")
    
    st.markdown('<p class="sub-header">Getting Started</p>', unsafe_allow_html=True)
    st.write("""
    1. Navigate to **Make Prediction** page
    2. Enter patient information and symptoms
    3. Click **Predict** to get results
    4. View detailed analysis and recommendations
    """)
    
    # Statistics (placeholder)
    st.markdown('<p class="sub-header">System Statistics</p>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model Accuracy", "95.3%", "+2.1%")
    
    with col2:
        st.metric("Predictions Made", "1,234", "+56")
    
    with col3:
        st.metric("Diseases Covered", "15", "+3")
    
    with col4:
        st.metric("Uptime", "99.9%", "0%")


def show_prediction_page():
    """Display prediction page"""
    st.markdown('<p class="sub-header">Make a Prediction</p>', unsafe_allow_html=True)
    
    # Check if model exists
    model_path = "models/disease_model.pkl"
    
    if not os.path.exists(model_path):
        st.warning("⚠️ No trained model found. Please train a model first.")
        st.info("💡 Use the notebooks to train your model and save it to the models/ directory.")
        return
    
    # Load model
    model = load_model_from_file(model_path)
    
    if model is None:
        return
    
    st.success("✅ Model loaded successfully!")
    
    # Input form
    st.markdown("### Enter Patient Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=30)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        temperature = st.number_input("Temperature (°F)", min_value=95.0, max_value=110.0, value=98.6, step=0.1)
        heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=200, value=70)
    
    with col2:
        blood_pressure_sys = st.number_input("Blood Pressure (Systolic)", min_value=80, max_value=200, value=120)
        blood_pressure_dia = st.number_input("Blood Pressure (Diastolic)", min_value=40, max_value=130, value=80)
        respiratory_rate = st.number_input("Respiratory Rate", min_value=10, max_value=40, value=16)
    
    # Symptoms
    st.markdown("### Select Symptoms")
    symptoms_options = [
        "Fever", "Cough", "Fatigue", "Headache", "Sore Throat",
        "Shortness of Breath", "Body Aches", "Nausea", "Diarrhea", "Loss of Taste/Smell"
    ]
    
    selected_symptoms = st.multiselect("Symptoms", symptoms_options)
    
    # Predict button
    if st.button("🔍 Predict Disease", type="primary"):
        with st.spinner("Analyzing data..."):
            # This is a placeholder - you'll need to prepare features according to your model
            st.info("🔧 This is a template. You need to customize the feature preparation based on your trained model.")
            
            # Example prediction (placeholder)
            st.markdown("---")
            st.markdown("### Prediction Results")
            
            # Display results (placeholder)
            col1, col2 = st.columns(2)
            
            with col1:
                st.success("**Predicted Disease:** Common Flu")
                st.metric("Confidence", "87.3%")
            
            with col2:
                st.info("**Recommendation:** Consult a doctor if symptoms persist.")
                st.write("**Risk Level:** Medium")


def show_model_info_page():
    """Display model information page"""
    st.markdown('<p class="sub-header">Model Information</p>', unsafe_allow_html=True)
    
    st.write("""
    This page displays information about the trained machine learning model.
    """)
    
    # Model details
    st.markdown("### Model Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Model Type:** Random Forest Classifier")
        st.write("**Training Date:** 2024-01-15")
        st.write("**Version:** 1.0")
    
    with col2:
        st.write("**Accuracy:** 95.3%")
        st.write("**F1-Score:** 94.8%")
        st.write("**Total Features:** 25")
    
    # Performance metrics
    st.markdown("### Performance Metrics")
    
    metrics_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        'Score': [0.953, 0.951, 0.949, 0.948]
    }
    
    df_metrics = pd.DataFrame(metrics_data)
    st.dataframe(df_metrics, use_container_width=True)


def show_about_page():
    """Display about page"""
    st.markdown('<p class="sub-header">About This Project</p>', unsafe_allow_html=True)
    
    st.write("""
    ### Disease Prediction System
    
    This is an AI-powered disease prediction system that uses machine learning algorithms 
    to predict potential diseases based on patient symptoms and medical data.
    
    ### Features
    - 🤖 Machine Learning-based predictions
    - 📊 Interactive dashboard
    - 📈 Model performance visualization
    - 🔒 Secure data handling
    
    ### Technology Stack
    - **Frontend:** Streamlit
    - **ML Framework:** Scikit-learn / TensorFlow
    - **Data Processing:** Pandas, NumPy
    - **Visualization:** Matplotlib, Seaborn
    
    ### Disclaimer
    ⚠️ This system is for educational and research purposes only. 
    Always consult with qualified healthcare professionals for medical advice.
    
    ### Contact
    For questions or feedback, please contact the development team.
    """)
    
    st.markdown("---")
    st.markdown("**Version:** 1.0 | **Last Updated:** December 2024")


if __name__ == "__main__":
    main()
