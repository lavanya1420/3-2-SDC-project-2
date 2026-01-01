import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

class ModelEvaluator:
    def __init__(self, model):
        self.model = model
    
    def plot_confusion_matrix(self, X_test, y_test):
        """Plot confusion matrix"""
        y_pred = self.model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png')
        plt.show()
        print("✓ Confusion matrix saved")