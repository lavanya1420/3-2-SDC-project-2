"""
MAIN SCRIPT - Run this directly
"""
print("="*60)
print("DIABETES PREDICTION SYSTEM")
print("="*60)

# Import from src package
from src.data_loader import DataLoader
from src.preprocess import Preprocessor
from src.train import ModelTrainer
from src.predict import DiabetesPredictor
from src.evaluate import ModelEvaluator

def main():
    # Step 1: Load data
    print("\n[1] LOADING DATA")
    loader = DataLoader()
    data = loader.load()
    
    if data is None:
        return
    
    loader.show_info()
    
    # Step 2: Preprocess
    print("\n[2] PREPROCESSING")
    preprocessor = Preprocessor()
    X_train, X_test, y_train, y_test = preprocessor.prepare(data)
    
    # Step 3: Train
    print("\n[3] TRAINING")
    trainer = ModelTrainer()
    model = trainer.train(X_train, y_train)
    
    # Step 4: Evaluate
    print("\n[4] EVALUATING")
    accuracy = trainer.evaluate(X_test, y_test)
    trainer.save()
    
    # Optional: Plot confusion matrix
    try:
        evaluator = ModelEvaluator(model)
        evaluator.plot_confusion_matrix(X_test, y_test)
    except:
        print("Note: matplotlib not available for plotting")
    
    # Step 5: Demo predictions
    print("\n[5] DEMO PREDICTIONS")
    predictor = DiabetesPredictor()
    
    # Sample patients
    samples = [
        {
            'Pregnancies': 1,
            'Glucose': 85,
            'BloodPressure': 66,
            'SkinThickness': 29,
            'Insulin': 0,
            'BMI': 26.6,
            'DiabetesPedigreeFunction': 0.351,
            'Age': 31
        },
        {
            'Pregnancies': 8,
            'Glucose': 183,
            'BloodPressure': 64,
            'SkinThickness': 0,
            'Insulin': 0,
            'BMI': 23.3,
            'DiabetesPedigreeFunction': 0.672,
            'Age': 32
        }
    ]
    
    for i, patient in enumerate(samples, 1):
        result = predictor.predict(patient)
        if 'error' not in result:
            print(f"\nPatient {i}:")
            print(f"  Diabetes: {'YES' if result['diabetes'] else 'NO'}")
            print(f"  Probability: {result['probability']:.1%}")
            print(f"  Risk: {result['risk']}")
            print(f"  Advice: {result['advice']}")
        else:
            print(f"  {result['error']}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"✓ Model accuracy: {accuracy:.1%}")
    print("✓ Model saved as 'diabetes_model.pkl'")
    print("✓ Scaler saved as 'scaler.pkl'")
    print("\nTo make predictions:")
    print("""
from src.predict import DiabetesPredictor
predictor = DiabetesPredictor()
predictor.load()
result = predictor.predict({
    'Pregnancies': 5,
    'Glucose': 120,
    'BloodPressure': 80,
    'SkinThickness': 25,
    'Insulin': 100,
    'BMI': 28.0,
    'DiabetesPedigreeFunction': 0.5,
    'Age': 35
})
    """)

if __name__ == "__main__":
    main()