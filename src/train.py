"""
Model Training Module
Handles model training, evaluation, and saving
"""

import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import joblib


def train_model(X_train, y_train, model_type='random_forest', **kwargs):
    """
    Train a machine learning model
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_type (str): Type of model to train
        **kwargs: Additional parameters for the model
        
    Returns:
        Trained model
    """
    models = {
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=42, **kwargs),
        'gradient_boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, **kwargs),
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=42, **kwargs),
        'svm': SVC(kernel='rbf', random_state=42, **kwargs)
    }
    
    if model_type not in models:
        raise ValueError(f"Model type {model_type} not supported")
    
    model = models[model_type]
    print(f"Training {model_type} model...")
    model.fit(X_train, y_train)
    print("Training completed!")
    
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
    print("\nConfusion Matrix:")
    print(cm)
    
    return {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm,
        'predictions': y_pred
    }


def cross_validate_model(model, X, y, cv=5):
    """
    Perform cross-validation
    
    Args:
        model: Model to validate
        X: Features
        y: Labels
        cv (int): Number of folds
        
    Returns:
        Cross-validation scores
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    print(f"\nCross-Validation Scores: {scores}")
    print(f"Mean CV Score: {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    return scores


def save_model(model, filepath):
    """
    Save trained model to disk
    
    Args:
        model: Trained model
        filepath (str): Path to save the model
    """
    try:
        joblib.dump(model, filepath)
        print(f"Model saved successfully to {filepath}")
    except Exception as e:
        print(f"Error saving model: {e}")


def load_model(filepath):
    """
    Load a saved model from disk
    
    Args:
        filepath (str): Path to the saved model
        
    Returns:
        Loaded model
    """
    try:
        model = joblib.load(filepath)
        print(f"Model loaded successfully from {filepath}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


def train_multiple_models(X_train, y_train, X_test, y_test):
    """
    Train and compare multiple models
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        
    Returns:
        dict: Dictionary of trained models and their scores
    """
    model_types = ['random_forest', 'gradient_boosting', 'logistic_regression']
    results = {}
    
    for model_type in model_types:
        print(f"\n{'='*50}")
        print(f"Training {model_type.upper()}")
        print('='*50)
        
        model = train_model(X_train, y_train, model_type)
        metrics = evaluate_model(model, X_test, y_test)
        
        results[model_type] = {
            'model': model,
            'accuracy': metrics['accuracy']
        }
    
    # Find best model
    best_model_name = max(results, key=lambda x: results[x]['accuracy'])
    print(f"\n{'='*50}")
    print(f"Best Model: {best_model_name.upper()} with accuracy {results[best_model_name]['accuracy']:.4f}")
    print('='*50)
    
    return results


if __name__ == "__main__":
    print("Model Training Module - Import this module to train your models")
