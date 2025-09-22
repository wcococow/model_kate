import os
import pandas as pd
from sklearn.model_selection import train_test_split
import joblib
from my_model.config import config
from pathlib import Path

class Dataset:
    def __init__(self, file_name, test_size=0.2, random_state=42):
        """
        Initializes the Dataset class. Loads, preprocesses, and splits the data into train and test sets.
        """
        self.file_name = file_name
        self.test_size = test_size
        self.random_state = random_state

        # Load and preprocess the dataset
        self._load_dataset()
        self._separate_data()

        # Split the data into train and test sets
        self.split_data()

    def _load_dataset(self):
        """
        Internal method to load the dataset and clean column names.
        """
        filepath = os.path.join(config.DATAPATH, self.file_name)
        self.data = pd.read_csv(filepath)
        self.data.columns = [c.strip() for c in self.data.columns]  # Clean column names
        print(f"Dataset {self.file_name} loaded successfully.")

    def _separate_data(self):
        """
        Internal method to separate features (X) and target (y).
        """
        X = self.data.drop(config.TARGET, axis=1)
        y = self.data[config.TARGET]
        self.X = X
        self.y = y
        print(f"Data separated into X and y. Features: {X.columns.tolist()}, Target: {config.TARGET}")

    def split_data(self):
        """
        Method to split the data into training and testing sets.
        This method will use the separated X and y data.
        """
        X_train, X_test, y_train, y_test = train_test_split(self.X, self.y, test_size=self.test_size, random_state=self.random_state)
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        print(f"Dataset split into training and testing sets. Test size: {self.test_size}")

    @staticmethod
    def save_pipeline(pipeline_to_save):
        """
        Static method to save the trained model pipeline. Can be called without creating an instance of Dataset.
        """
        save_path = os.path.join(config.SAVE_MODEL_PATH, config.MODEL_NAME)
        print(f"Saving model to {save_path}")
        joblib.dump(pipeline_to_save, save_path)
        print(f"Model has been saved under the name {config.MODEL_NAME}")

    @staticmethod
    def load_pipeline(pipeline_to_load):
        """
        Instance method to load a pre-trained model pipeline.
        """
        save_path = os.path.join(config.SAVE_MODEL_PATH, pipeline_to_load)
        model_loaded = joblib.load(save_path)
        print(f"Model {pipeline_to_load} has been loaded successfully.")
        return model_loaded

    @staticmethod
    def load_test_data(file_name):
        """
        Static method to load the test split from the dataset file.
        Use this in your tests to get X_test, y_test without instantiating Dataset.
        """
        filepath = os.path.join(config.DATAPATH, file_name)
        data = pd.read_csv(filepath)
        data.columns = [c.strip() for c in data.columns]

        X = data.drop(config.TARGET, axis=1)
        y = data[config.TARGET]

        # Split with fixed random state and test_size from config or default 0.2
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        print(f"Static load_test_data: Loaded test split from {file_name}")
        return X_test, y_test

    def __call__(self):
        """
        This method allows the instance of the Dataset class to be called like a function
        to directly return the split data (X_train, X_test, y_train, y_test).
        """
        
        assert isinstance(self.X_train, pd.DataFrame), "X_train is not a DataFrame"
        assert isinstance(self.X_test, pd.DataFrame), "X_test is not a DataFrame"
        assert isinstance(self.y_train, pd.Series), "y_train is not a Series"
        assert isinstance(self.y_test, pd.Series), "y_test is not a Series"
        return self.X_train, self.X_test, self.y_train, self.y_test
