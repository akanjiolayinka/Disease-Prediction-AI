"""
Utility Functions
Helper functions for visualization, file handling, and other utilities
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
import json


def plot_confusion_matrix(cm, classes, title='Confusion Matrix', cmap=plt.cm.Blues):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        classes: List of class names
        title (str): Plot title
        cmap: Color map
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model, feature_names, top_n=10):
    """
    Plot feature importance for tree-based models
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        top_n (int): Number of top features to display
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        plt.figure(figsize=(10, 6))
        plt.title(f'Top {top_n} Feature Importances')
        plt.bar(range(top_n), importances[indices])
        plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.tight_layout()
        plt.show()
    else:
        print("Model does not have feature_importances_ attribute")


def plot_training_history(history):
    """
    Plot training history for deep learning models
    
    Args:
        history: Training history object
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()


def plot_data_distribution(df, target_column):
    """
    Plot distribution of target variable
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_column (str): Name of target column
    """
    plt.figure(figsize=(8, 6))
    df[target_column].value_counts().plot(kind='bar')
    plt.title(f'Distribution of {target_column}')
    plt.xlabel(target_column)
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def create_directory_structure(base_path):
    """
    Create project directory structure
    
    Args:
        base_path (str): Base path for the project
    """
    directories = ['data', 'models', 'notebooks', 'src']
    
    for directory in directories:
        dir_path = os.path.join(base_path, directory)
        os.makedirs(dir_path, exist_ok=True)
    
    print(f"Directory structure created at {base_path}")


def save_metrics(metrics, filepath):
    """
    Save evaluation metrics to JSON file
    
    Args:
        metrics (dict): Dictionary of metrics
        filepath (str): Path to save the JSON file
    """
    # Convert numpy arrays to lists for JSON serialization
    serializable_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            serializable_metrics[key] = value.tolist()
        elif isinstance(value, (np.int64, np.float64)):
            serializable_metrics[key] = float(value)
        else:
            serializable_metrics[key] = str(value)
    
    with open(filepath, 'w') as f:
        json.dump(serializable_metrics, f, indent=4)
    
    print(f"Metrics saved to {filepath}")


def load_metrics(filepath):
    """
    Load evaluation metrics from JSON file
    
    Args:
        filepath (str): Path to the JSON file
        
    Returns:
        dict: Dictionary of metrics
    """
    with open(filepath, 'r') as f:
        metrics = json.load(f)
    
    return metrics


def print_dataset_info(df):
    """
    Print detailed information about the dataset
    
    Args:
        df (pd.DataFrame): Input dataframe
    """
    print("="*50)
    print("DATASET INFORMATION")
    print("="*50)
    print(f"\nShape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nBasic Statistics:\n{df.describe()}")
    print("="*50)


def get_correlation_matrix(df, figsize=(12, 10)):
    """
    Generate and plot correlation matrix
    
    Args:
        df (pd.DataFrame): Input dataframe
        figsize (tuple): Figure size
    """
    numeric_df = df.select_dtypes(include=[np.number])
    
    plt.figure(figsize=figsize)
    correlation_matrix = numeric_df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.show()
    
    return correlation_matrix


if __name__ == "__main__":
    print("Utility Functions Module - Import this module to use utility functions")
