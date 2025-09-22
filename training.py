import pandas as pd
import numpy as np
from pathlib import Path
import os
import sys
import joblib

# Include the root directory in the module search path
PACKAGE_ROOT = Path(os.path.abspath(os.path.dirname(__file__))).parent
sys.path.append(str(PACKAGE_ROOT))

from my_model.config import config
from my_model.processing.data_handling import Dataset
import my_model.processing.preprocessing as pp
import my_model.pipeline as pipe

def training():
    # Load data from the Dataset class
    dataset = Dataset(config.FILE_NAME)
    
    # Get the train-test split (X_train, X_test, y_train, y_test)
    X_train, X_test, y_train, y_test = dataset()
    print("X_train type:", type(X_train))
    # Prepare test data (including target column) and save it to a CSV file
    test_data = X_test.copy()
    test_data[config.TARGET] = y_test
    test_data.to_csv(os.path.join(config.DATAPATH, config.TEST_FILE), index=False)

   
    pipe.classification_pipeline.fit(X_train, y_train)

    # Save the trained pipeline model
    print("Saving the trained model...")
    dataset.save_pipeline(pipe.classification_pipeline)  # Save the pipeline directly

    print("Training complete and model saved!")

if __name__ == '__main__':
    training()
