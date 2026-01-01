import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import FEATURES, TARGET, SCALER_PATH, RANDOM_STATE, TEST_SIZE

class Preprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
    
    def prepare(self, data):
        """Prepare data for training"""
        print("\nPreprocessing data...")
        
        # Handle zeros (missing values)
        for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
            zeros = (data[col] == 0).sum()
            if zeros > 0:
                median_val = data[col].median()
                data[col] = data[col].replace(0, median_val)
                print(f"  Fixed {zeros} zeros in {col}")
        
        # Split features and target
        X = data[FEATURES]
        y = data[TARGET]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Save scaler
        joblib.dump(self.scaler, SCALER_PATH)
        print(f"✓ Scaler saved")
        
        print(f"✓ Training: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test