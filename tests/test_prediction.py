import pytest
import numpy as np
from pathlib import Path
import os
import sys

# Add the parent directory of 'my_model' to sys.path, so imports like 'from my_model.config' work
PACKAGE_ROOT = Path(__file__).resolve().parent.parent  # this points to 'my_model'
sys.path.append(str(PACKAGE_ROOT.parent))  # add parent of 'my_model'

from my_model.config import config
from my_model.processing.data_handling import Dataset  # Assuming you have load_pipeline here

# Load the trained pipeline model once to reuse in tests
classification_pipeline = Dataset.load_pipeline(config.MODEL_NAME)

@pytest.fixture
def single_prediction():
    # Load test dataset using your Dataset class or from CSV
    X, y = Dataset.load_test_data(config.TEST_FILE)
    
    # Run prediction using your loaded pipeline
    pred = classification_pipeline.predict(X)
    return pred

def test_single_pred_not_none(single_prediction):
    assert single_prediction is not None

def test_single_pred_type(single_prediction):
    # Check prediction output type (adjust according to your target type)
    print(f"single_prediction[0]: {single_prediction[0]}, type: {type(single_prediction[0])}")
    assert isinstance(single_prediction[0], str)

