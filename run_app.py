#!/usr/bin/env python3
"""
Startup script for Laptop Price Predictor
This script handles compatibility issues and starts the application
"""

import sys
import os
import subprocess

def check_model_compatibility():
    """Check if model files are compatible with current Python version"""
    try:
        import pickle
        import numpy
        # Try to load the model
        with open('pipe.pkl', 'rb') as f:
            pipe = pickle.load(f)
        with open('df.pkl', 'rb') as f:
            df = pickle.load(f)
        return True
    except Exception as e:
        print(f"Model compatibility issue: {e}")
        return False

def recreate_model():
    """Recreate the model with current Python version"""
    print("Recreating model with current Python version...")
    try:
        result = subprocess.run([sys.executable, 'train_model.py'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("Model recreated successfully!")
            return True
        else:
            print(f"Error recreating model: {result.stderr}")
            return False
    except Exception as e:
        print(f"Error running train_model.py: {e}")
        return False

def main():
    """Main startup function"""
    print("Starting Laptop Price Predictor...")
    
    # Check if model files exist
    if not os.path.exists('pipe.pkl') or not os.path.exists('df.pkl'):
        print("Model files not found. Creating new model...")
        if not recreate_model():
            print("Failed to create model. Exiting.")
            sys.exit(1)
    
    # Check model compatibility
    if not check_model_compatibility():
        print("Model compatibility issue detected. Recreating model...")
        if not recreate_model():
            print("Failed to recreate model. Exiting.")
            sys.exit(1)
    
    # Check model compatibility again
    if not check_model_compatibility():
        print("Model still not compatible. Please check your Python environment.")
        sys.exit(1)
    
    # Start the Streamlit app
    print("Starting Streamlit app...")
    try:
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', 'app.py'])
    except KeyboardInterrupt:
        print("\nApplication stopped by user.")
    except Exception as e:
        print(f"Error starting app: {e}")

if __name__ == "__main__":
    main()
