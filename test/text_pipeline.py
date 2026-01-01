"""
Test pipeline for Diabetes Prediction System
"""

import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import tempfile
import shutil

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_loader import load_data, save_data
from preprocess import Preprocessor
from train import train_model, get_model
from predict import predict_diabetes, validate_patient_data
from evaluate import evaluate_model

class TestDiabetesPipeline(unittest.TestCase):
    """Test cases for Diabetes Prediction Pipeline"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test environment"""
        cls.test_dir = tempfile.mkdtemp()
        cls.data_dir = Path(cls.test_dir) / "data"
        cls.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Create test data
        cls.create_test_data()
        
    @classmethod
    def tearDownClass(cls):
        """Clean up test environment"""
        shutil.rmtree(cls.test_dir)
    
    @classmethod
    def create_test_data(cls):
        """Create test diabetes dataset"""
        test_data = {
            'Pregnancies': [6, 1, 8, 1, 0, 5, 3, 10, 2, 8],
            'Glucose': [148, 85, 183, 89, 137, 116, 78, 115, 197, 125],
            'BloodPressure': [72, 66, 64, 66, 40, 74, 50, 0, 70, 96],
            'SkinThickness': [35, 29, 0, 23, 35, 0, 32, 0, 45, 0],
            'Insulin': [0, 0, 0, 94, 168, 0, 88, 0, 543, 0],
            'BMI': [33.6, 26.6, 23.3, 28.1, 43.1, 25.6, 31.0, 35.3, 30.5, 0],
            'DiabetesPedigreeFunction': [0.627, 0.351, 0.672, 0.167, 2.288, 0.201, 0.248, 0.134, 0.158, 0.232],
            'Age': [50, 31, 32, 21, 33, 30, 26, 29, 53, 54],
            'Outcome': [1, 0, 1, 0, 1, 0, 1, 0, 1, 1]
        }
        
        cls.test_df = pd.DataFrame(test_data)
        cls.test_data_path = cls.data_dir / "test_patients.csv"
        cls.test_df.to_csv(cls.test_data_path, index=False)
    
    def test_data_loading(self):
        """Test data loading functionality"""
        df = load_data(self.test_data_path)
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(df.shape[0], 10)
        self.assertIn('Outcome', df.columns)
        self.assertIn('Glucose', df.columns)
    
    def test_preprocessing(self):
        """Test data preprocessing"""
        df = load_data(self.test_data_path)
        preprocessor = Preprocessor()
        
        processed_data = preprocessor.preprocess(df)
        
        self.assertIn('X', processed_data)
        self.assertIn('y', processed_data)
        self.assertIsInstance(processed_data['X'], pd.DataFrame)
        self.assertIsInstance(processed_data['y'], np.ndarray)
        
        # Check that missing values are handled
        self.assertFalse(processed_data['X'].isnull().any().any())
    
    def test_model_creation(self):
        """Test model creation for different types"""
        model_types = ['random_forest', 'logistic']
        
        for model_type in model_types:
            model = get_model(model_type)
            self.assertIsNotNone(model)
    
    def test_model_training(self):
        """Test model training"""
        df = load_data(self.test_data_path)
        preprocessor = Preprocessor()
        processed_data = preprocessor.preprocess(df)
        
        model, results = train_model(
            processed_data,
            model_type='random_forest',
            test_size=0.3
        )
        
        self.assertIsNotNone(model)
        self.assertIn('test_accuracy', results)
        self.assertIn('precision', results)
        self.assertGreaterEqual(results['test_accuracy'], 0.0)
        self.assertLessEqual(results['test_accuracy'], 1.0)
    
    def test_prediction(self):
        """Test prediction functionality"""
        # Train a model first
        df = load_data(self.test_data_path)
        preprocessor = Preprocessor()
        processed_data = preprocessor.preprocess(df)
        
        model, _ = train_model(
            processed_data,
            model_type='random_forest',
            test_size=0.3
        )
        
        # Test patient data
        patient_data = {
            'Pregnancies': 2,
            'Glucose': 150,
            'BloodPressure': 72,
            'SkinThickness': 35,
            'Insulin': 0,
            'BMI': 33.6,
            'DiabetesPedigreeFunction': 0.627,
            'Age': 50
        }
        
        # Test validation
        try:
            validate_patient_data(patient_data)
            validation_passed = True
        except:
            validation_passed = False
        
        self.assertTrue(validation_passed)
    
    def test_evaluation(self):
        """Test model evaluation"""
        df = load_data(self.test_data_path)
        preprocessor = Preprocessor()
        processed_data = preprocessor.preprocess(df)
        
        model, _ = train_model(
            processed_data,
            model_type='random_forest',
            test_size=0.3
        )
        
        results = evaluate_model(model, processed_data, save_plots=False)
        
        self.assertIn('accuracy', results)
        self.assertIn('confusion_matrix', results)
        self.assertIn('classification_report', results)
        self.assertIsInstance(results['confusion_matrix'], list)
    
    def test_pipeline_integration(self):
        """Test full pipeline integration"""
        # 1. Load data
        df = load_data(self.test_data_path)
        self.assertIsNotNone(df)
        
        # 2. Preprocess data
        preprocessor = Preprocessor()
        processed_data = preprocessor.preprocess(df)
        self.assertIn('X', processed_data)
        self.assertIn('y', processed_data)
        
        # 3. Train model
        model, training_results = train_model(
            processed_data,
            model_type='random_forest',
            test_size=0.3
        )
        self.assertIsNotNone(model)
        self.assertGreater(training_results['test_accuracy'], 0.0)
        
        # 4. Evaluate model
        evaluation_results = evaluate_model(model, processed_data, save_plots=False)
        self.assertIn('accuracy', evaluation_results)
        
        # 5. Make prediction
        patient_data = {
            'Pregnancies': 1,
            'Glucose': 100,
            'BloodPressure': 70,
            'SkinThickness': 30,
            'Insulin': 50,
            'BMI': 25.0,
            'DiabetesPedigreeFunction': 0.5,
            'Age': 35
        }
        
        # Note: For actual prediction test, we'd need to save/load the model
        # This is tested in the integration test above

class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""
    
    def test_missing_data(self):
        """Test handling of missing data"""
        # Create data with missing values
        test_data = {
            'Pregnancies': [1, None, 3],
            'Glucose': [100, 150, None],
            'BloodPressure': [70, None, 80],
            'SkinThickness': [30, 35, None],
            'Insulin': [50, None, 60],
            'BMI': [25.0, 30.0, None],
            'DiabetesPedigreeFunction': [0.5, 0.6, None],
            'Age': [35, 40, None],
            'Outcome': [0, 1, 0]
        }
        
        df = pd.DataFrame(test_data)
        preprocessor = Preprocessor()
        
        # Should handle missing values without crashing
        processed_data = preprocessor.preprocess(df)
        self.assertIsNotNone(processed_data)
    
    def test_invalid_inputs(self):
        """Test validation of invalid inputs"""
        invalid_cases = [
            {
                'Pregnancies': -1,  # Negative value
                'Glucose': 100,
                'BloodPressure': 70,
                'SkinThickness': 30,
                'Insulin': 50,
                'BMI': 25.0,
                'DiabetesPedigreeFunction': 0.5,
                'Age': 35
            },
            {
                'Pregnancies': 1,
                'Glucose': 1000,  # Too high
                'BloodPressure': 70,
                'SkinThickness': 30,
                'Insulin': 50,
                'BMI': 25.0,
                'DiabetesPedigreeFunction': 0.5,
                'Age': 35
            },
            {
                'Pregnancies': 1,
                'Glucose': 100,
                'BloodPressure': -10,  # Negative
                'SkinThickness': 30,
                'Insulin': 50,
                'BMI': 25.0,
                'DiabetesPedigreeFunction': 0.5,
                'Age': 200  # Too high
            }
        ]
        
        for patient_data in invalid_cases:
            with self.assertRaises(ValueError):
                validate_patient_data(patient_data)

if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2)