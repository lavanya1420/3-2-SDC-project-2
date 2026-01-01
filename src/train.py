import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import MODEL_PATH, RANDOM_STATE

class ModelTrainer:
    def __init__(self):
        self.model = None
    
    def train(self, X_train, y_train):
        """Train Random Forest model"""
        print("\nTraining model...")
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=RANDOM_STATE
        )
        
        self.model.fit(X_train, y_train)
        print("✓ Model trained")
        
        return self.model
    
    def evaluate(self, X_test, y_test):
        """Evaluate model"""
        if self.model is None:
            return 0
        
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"✓ Accuracy: {accuracy:.1%}")
        return accuracy
    
    def save(self):
        """Save model"""
        if self.model:
            joblib.dump(self.model, MODEL_PATH)
            print("✓ Model saved")