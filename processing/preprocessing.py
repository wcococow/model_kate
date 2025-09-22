from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
import numpy as np
import pandas as pd
import os
from my_model.config import config

class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, variables_to_drop=None):
        self.variables_to_drop = variables_to_drop
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.drop(columns=self.variables_to_drop)
        return X


class DomainProcessing(BaseEstimator,TransformerMixin):
    def __init__(self,variable_to_add = None):
        self.new_column = config.NEW_FEATURE_ADD
        self.variable_to_add = variable_to_add
    
    def fit(self,X,y=None):
        return self
    
    def transform(self,X):
        X[self.new_column] = X[self.variable_to_add].sum(axis=1)
        return X


class CustomLabelEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, variables=None):
        self.variables = variables
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        for column_name, positive_values in self.variables.items():
            X[column_name] = X[column_name].apply(
                lambda x: 1 if x.strip() in positive_values else 0
            )
        return X


# Try out Log Transformation
class LogTransforms(BaseEstimator, TransformerMixin):
    def __init__(self, variables=None):
        self.variables = variables
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        for col in self.variables:
            X[col] = np.log(X[col])
        return X


class MissingValueImputer(BaseEstimator, TransformerMixin):
    def __init__(self, strategy="mean", variables=None):
        """
        Custom transformer to handle missing values.
        
        :param strategy: Imputation strategy ('mean', 'median', 'most_frequent', 'constant')
        :param variables: List of variables (columns) to impute
        """
        self.strategy = strategy
        self.variables = variables
        self.imputer = SimpleImputer(strategy=self.strategy)
    
    def fit(self, X, y=None):
        # Fit the imputer only on the selected variables
        self.imputer.fit(X[self.variables])
        return self
    
    def transform(self, X):
        # Apply the imputer to the selected variables
        X_copy = X.copy()
        X_copy[self.variables] = self.imputer.transform(X_copy[self.variables])
        return X_copy


# Now, you can integrate MissingValueImputer in your pipeline:
