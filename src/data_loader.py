import pandas as pd
import os
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import DATA_PATH, FEATURES, TARGET

class DataLoader:
    def __init__(self):
        self.data = None
    
    def load(self):
        """Load diabetes dataset"""
        print("Loading data...")
        
        if not os.path.exists(DATA_PATH):
            print(f"ERROR: File not found: {DATA_PATH}")
            return None
        
        try:
            self.data = pd.read_csv(DATA_PATH)
            print(f"✓ Loaded {len(self.data)} records")
            return self.data
        except Exception as e:
            print(f"✗ Error: {e}")
            return None
    
    def show_info(self):
        """Show data information"""
        if self.data is not None:
            print(f"Shape: {self.data.shape}")
            print(f"Columns: {list(self.data.columns)}")
            print(f"Diabetes cases: {self.data[TARGET].sum()}/{len(self.data)}")