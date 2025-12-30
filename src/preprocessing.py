"""
Data Preprocessing Module
Handles data cleaning, transformation, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split


def load_data(filepath):
    """
    Load dataset from CSV file
    
    Args:
        filepath (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    try:
        data = pd.read_csv(filepath)
        print(f"Data loaded successfully: {data.shape}")
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None


def handle_missing_values(df, strategy='mean'):
    """
    Handle missing values in the dataset
    
    Args:
        df (pd.DataFrame): Input dataframe
        strategy (str): Strategy for handling missing values ('mean', 'median', 'mode', 'drop')
        
    Returns:
        pd.DataFrame: Dataframe with handled missing values
    """
    df_copy = df.copy()
    
    if strategy == 'drop':
        df_copy = df_copy.dropna()
    elif strategy == 'mean':
        numeric_cols = df_copy.select_dtypes(include=[np.number]).columns
        df_copy[numeric_cols] = df_copy[numeric_cols].fillna(df_copy[numeric_cols].mean())
    elif strategy == 'median':
        numeric_cols = df_copy.select_dtypes(include=[np.number]).columns
        df_copy[numeric_cols] = df_copy[numeric_cols].fillna(df_copy[numeric_cols].median())
    
    return df_copy


def encode_categorical_features(df, columns):
    """
    Encode categorical features using Label Encoding
    
    Args:
        df (pd.DataFrame): Input dataframe
        columns (list): List of column names to encode
        
    Returns:
        pd.DataFrame: Dataframe with encoded features
        dict: Dictionary of encoders for each column
    """
    df_copy = df.copy()
    encoders = {}
    
    for col in columns:
        if col in df_copy.columns:
            le = LabelEncoder()
            df_copy[col] = le.fit_transform(df_copy[col].astype(str))
            encoders[col] = le
    
    return df_copy, encoders


def scale_features(X_train, X_test):
    """
    Scale features using StandardScaler
    
    Args:
        X_train: Training features
        X_test: Test features
        
    Returns:
        Scaled training and test features, and the scaler object
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler


def split_data(df, target_column, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_column (str): Name of the target column
        test_size (float): Proportion of test set
        random_state (int): Random seed
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test


def preprocess_pipeline(filepath, target_column, categorical_cols=None, test_size=0.2):
    """
    Complete preprocessing pipeline
    
    Args:
        filepath (str): Path to the CSV file
        target_column (str): Name of the target column
        categorical_cols (list): List of categorical columns to encode
        test_size (float): Proportion of test set
        
    Returns:
        Preprocessed training and test sets
    """
    # Load data
    df = load_data(filepath)
    if df is None:
        return None
    
    # Handle missing values
    df = handle_missing_values(df, strategy='mean')
    
    # Encode categorical features
    if categorical_cols:
        df, encoders = encode_categorical_features(df, categorical_cols)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(df, target_column, test_size)
    
    # Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
