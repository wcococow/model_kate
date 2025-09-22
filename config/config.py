import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib
import pathlib
from pathlib import Path

# Configuration
PACKAGE_ROOT = Path(os.path.abspath(os.path.dirname(__file__))).parent
DATAPATH = os.path.join(PACKAGE_ROOT, "datasets")
FILE_NAME = 'train_dataset.csv'
TEST_FILE = "test_dataset.csv"
MODEL_NAME = 'classification.pkl'
SAVE_MODEL_PATH = os.path.join(PACKAGE_ROOT, 'trained_models')

TARGET = 'loan_status'

FEATURES = ['no_of_dependents', 'education', 'self_employed', 'income_annum',
            'loan_amount', 'loan_term', 'cibil_score', 'residential_assets_value',
            'commercial_assets_value', 'luxury_assets_value', 'bank_asset_value', 'loan_status']

PRED_FEATURES = ['loan_id', 'no_of_dependents', 'education', 'self_employed',
       'income_annum', 'loan_amount', 'loan_term', 'cibil_score',
       'residential_assets_value', 'commercial_assets_value',
       'luxury_assets_value', 'bank_asset_value']

NUM_FEATURES = [
    'no_of_dependents', 
    'income_annum', 
    'loan_amount', 
    'loan_term', 
    'cibil_score', 
    'residential_assets_value', 
    'commercial_assets_value', 
    'luxury_assets_value', 
    'bank_asset_value'
]

CAT_FEATURES = ['education', 'self_employed']

FEATURES_TO_ENCODE = {
    'education': ['Graduate'],
    'self_employed': ['Yes']
}

NEW_FEATURE_ADD = 'total_assets_value'
FEATURE_TO_ADD = ['residential_assets_value', 'commercial_assets_value', 'luxury_assets_value', 'bank_asset_value']

DROP_FEATURES = ['residential_assets_value', 'commercial_assets_value', 'luxury_assets_value', 'bank_asset_value']

LOG_FEATURES = ['income_annum', 'loan_amount', 'total_assets_value']
