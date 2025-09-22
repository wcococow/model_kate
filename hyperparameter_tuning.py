from pathlib import Path
import os
import sys
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import joblib

PACKAGE_ROOT = Path(os.path.abspath(os.path.dirname(__file__))).parent
sys.path.append(str(PACKAGE_ROOT))

import my_model.processing.preprocessing as pp
from my_model.config import config
from my_model.processing.data_handling import Dataset

def tune_hyperparameters():
    # Load dataset and split
    dataset = Dataset(config.FILE_NAME)
    X_train, X_test, y_train, y_test = dataset()

    # Encode target if it's categorical
    if y_train.dtype == 'O' or y_train.dtype == 'object':
        y_train = y_train.str.strip()
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)

    # Define pipeline
    pipeline = Pipeline([
        ('Imputer', pp.MissingValueImputer(strategy='mean', variables=config.NUM_FEATURES)),
        ('DomainProcessing', pp.DomainProcessing(variable_to_add=config.FEATURE_TO_ADD)),
        ('DropFeatures', pp.DropColumns(variables_to_drop=config.DROP_FEATURES)),
        ('LabelEncoder', pp.CustomLabelEncoder(variables=config.FEATURES_TO_ENCODE)),
        ('LogTransform', pp.LogTransforms(variables=config.LOG_FEATURES)),
        ('LogisticClassifier', LogisticRegression(random_state=0))
    ])

    param_grid = {
        'LogisticClassifier__C': [0.01, 0.1, 1, 10],
        'LogisticClassifier__penalty': ['l2'],
        'LogisticClassifier__solver': ['liblinear']
    }

    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1')
    grid_search.fit(X_train, y_train)

    print("Best parameters found:", grid_search.best_params_)

    # Save the best model
    best_model_path = os.path.join(config.SAVE_MODEL_PATH, "best_model.pkl")
    joblib.dump(grid_search.best_estimator_, best_model_path)
    print(f"Best model saved to: {best_model_path}")

    # Return just the LogisticRegression parameters for later use
    best_params = {
        k.split('__')[1]: v
        for k, v in grid_search.best_params_.items()
    }
    return best_params


if __name__ == '__main__':
    best_params = tune_hyperparameters()
    print("Returned best params:", best_params)
