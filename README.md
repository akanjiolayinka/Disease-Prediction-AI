# 🏥 Disease Prediction AI System

An AI-powered disease prediction system that leverages machine learning algorithms to predict potential diseases based on patient symptoms and medical data.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Training](#model-training)
- [Dashboard](#dashboard)
- [Technologies](#technologies)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements a machine learning-based disease prediction system with an interactive Streamlit dashboard. The system can analyze patient data and symptoms to provide disease predictions with confidence scores.

## ✨ Features

- 🤖 **Multiple ML Algorithms**: Support for Random Forest, Gradient Boosting, Logistic Regression, and more
- 📊 **Interactive Dashboard**: User-friendly Streamlit interface for predictions
- 📈 **Model Evaluation**: Comprehensive metrics including accuracy, precision, recall, and F1-score
- 🔧 **Modular Design**: Clean, reusable code structure
- 📝 **Jupyter Notebooks**: Interactive notebooks for exploration and experimentation
- 💾 **Model Persistence**: Save and load trained models
- 🎨 **Visualizations**: Feature importance, confusion matrices, and more

## 📁 Project Structure

```
disease-prediction-ai/
├── data/               # Raw and processed datasets (CSV files)
├── models/             # Saved .h5 or .pkl model files
├── notebooks/          # Jupyter notebooks for EDA and experimentation
├── src/                # Modular Python code
│   ├── preprocessing.py    # Data preprocessing utilities
│   ├── train.py           # Model training functions
│   └── utils.py           # Helper functions and visualizations
├── app.py              # Streamlit dashboard application
├── requirements.txt    # Python dependencies
├── README.md          # Project documentation
└── .gitignore         # Git ignore rules
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone the repository** (or download the project)
   ```bash
   cd disease-prediction-ai
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage

### 1. Prepare Your Data

Place your dataset in the `data/` folder. The dataset should be in CSV format with:
- Features (symptoms, patient data, etc.)
- Target column (disease labels)

### 2. Data Preprocessing

```python
from src.preprocessing import preprocess_pipeline

# Run the preprocessing pipeline
X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(
    filepath='data/your_dataset.csv',
    target_column='disease',
    categorical_cols=['gender', 'age_group'],
    test_size=0.2
)
```

### 3. Model Training

```python
from src.train import train_model, evaluate_model, save_model

# Train a model
model = train_model(X_train, y_train, model_type='random_forest')

# Evaluate the model
metrics = evaluate_model(model, X_test, y_test)

# Save the model
save_model(model, 'models/disease_model.pkl')
```

### 4. Run the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 🔬 Model Training

### Available Models

- **Random Forest**: `model_type='random_forest'`
- **Gradient Boosting**: `model_type='gradient_boosting'`
- **Logistic Regression**: `model_type='logistic_regression'`
- **SVM**: `model_type='svm'`

### Training Multiple Models

```python
from src.train import train_multiple_models

# Train and compare multiple models
results = train_multiple_models(X_train, y_train, X_test, y_test)

# Best model is automatically selected and reported
```

### Using Jupyter Notebooks

Navigate to the `notebooks/` folder and create a new notebook for:
- Exploratory Data Analysis (EDA)
- Feature engineering
- Model experimentation
- Performance analysis

## 🎨 Dashboard

The Streamlit dashboard includes:

1. **Home Page**: Overview and statistics
2. **Make Prediction**: Input patient data and get predictions
3. **Model Information**: View model performance metrics
4. **About**: Project information and disclaimer

## 🛠️ Technologies

- **Python 3.8+**
- **Machine Learning**: scikit-learn, TensorFlow/Keras (optional)
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Web Framework**: Streamlit
- **Notebooks**: Jupyter

## 📊 Model Performance

Example metrics (update with your actual results):

| Metric    | Score |
|-----------|-------|
| Accuracy  | 95.3% |
| Precision | 95.1% |
| Recall    | 94.9% |
| F1-Score  | 94.8% |

## 🔒 Disclaimer

⚠️ **Important**: This system is for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for medical concerns.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📧 Contact

For questions or feedback, please open an issue in the repository.

---

**Made with ❤️ for healthcare innovation**
