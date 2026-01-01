import pandas as pd
import joblib
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import FEATURES, MODEL_PATH, SCALER_PATH

class DiabetesPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
    
    def load(self):
        """Load model and scaler"""
        try:
            self.model = joblib.load(MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            print("✓ Model loaded")
            return True
        except:
            print("✗ Model not found. Train first.")
            return False
    
    def predict(self, patient_data):
        """Predict for a patient"""
        if self.model is None or self.scaler is None:
            return {"error": "Model not loaded"}
        
        # Create DataFrame
        df = pd.DataFrame([patient_data])
        
        # Ensure all features
        for feature in FEATURES:
            if feature not in df.columns:
                return {"error": f"Missing {feature}"}
        
        # Scale and predict
        scaled = self.scaler.transform(df[FEATURES])
        prediction = self.model.predict(scaled)[0]
        probability = self.model.predict_proba(scaled)[0][1]
        
        # Risk assessment
        if probability < 0.3:
            risk = "Low"
            advice = "Maintain healthy lifestyle"
        elif probability < 0.7:
            risk = "Medium"
            advice = "Monitor regularly"
        else:
            risk = "High"
            advice = "Consult doctor"
        
        return {
            'diabetes': bool(prediction),
            'probability': round(probability, 3),
            'risk': risk,
            'advice': advice
        }