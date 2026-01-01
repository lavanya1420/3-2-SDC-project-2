import os
from pathlib import Path

# Get current directory
CURRENT_DIR = Path(__file__).parent.parent

# Paths
DATA_PATH = CURRENT_DIR / "data" / "diabetes.csv"
MODEL_PATH = CURRENT_DIR / "diabetes_model.pkl"
SCALER_PATH = CURRENT_DIR / "scaler.pkl"

# Features
FEATURES = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
]
TARGET = 'Outcome'

# Settings
RANDOM_STATE = 42
TEST_SIZE = 0.2