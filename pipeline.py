from sklearn.pipeline import Pipeline
from pathlib import Path
import os
import sys

PACKAGE_ROOT = Path(os.path.abspath(os.path.dirname(__file__))).parent
sys.path.append(str(PACKAGE_ROOT))

from my_model.config import config
import my_model.processing.preprocessing as pp 
from sklearn.linear_model import LogisticRegression
import numpy as np
from my_model.hyperparameter_tuning import tune_hyperparameters

# Get the best logistic regression params
best_params = tune_hyperparameters()

classification_pipeline = Pipeline(
    [
        ('Imputer',pp.MissingValueImputer(strategy='mean',variables = config.NUM_FEATURES)),
        ('DomainProcessing',pp.DomainProcessing(variable_to_add = config.FEATURE_TO_ADD)),
        ('DropFeatures', pp.DropColumns(variables_to_drop=config.DROP_FEATURES)),
        ('LabelEncoder',pp.CustomLabelEncoder(variables=config.FEATURES_TO_ENCODE)),
        ('LogTransform',pp.LogTransforms(variables=config.LOG_FEATURES)),
        ('LogisticClassifier',LogisticRegression(random_state=0,**best_params))
    ]
)