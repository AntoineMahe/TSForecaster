#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler

class Reader:
    """
    Reader class for handling various data formats and performing data operations.

    Attributes:
        data (pd.DataFrame or np.ndarray): The dataset loaded into the Reader.
    """

    def __init__(self, filepath, file_type):
        """
        Initializes the Reader object by loading the data from the specified file.

        Parameters:
            filepath (str): Path to the file.
            file_type (str): Type of the file ('pandas', 'npy', 'csv', 'h5').
        """
        self.data = self._load_data(filepath, file_type)

    def _load_data(self, filepath, file_type):
        """
        Loads data from the specified file.

        Parameters:
            filepath (str): Path to the file.
            file_type (str): Type of the file.

        Returns:
            Loaded data as a pandas DataFrame or numpy array.
        """
        if file_type == 'pandas':
            # Assuming the file is a pickle file readable by pandas
            return pd.read_pickle(filepath)
        elif file_type == 'npy':
            return np.load(filepath)
        elif file_type == 'csv':
            return pd.read_csv(filepath)
        elif file_type == 'h5':
            return pd.read_hdf(filepath)
        else:
            raise ValueError("Unsupported file type")

    def split_data(self, test_size=0.2, validation_size=0.1, random_state=None):
        """
        Splits the data into training, testing, and validation sets.

        Parameters:
            test_size (float): Proportion of the dataset to include in the test split.
            validation_size (float): Proportion of the dataset to include in the validation split.
            random_state (int, optional): Controls the shuffling applied to the data before applying the split.

        Returns:
            Tuple containing train, validation, and test splits of the data.
        """
        train_data, test_data = train_test_split(self.data, test_size=test_size, random_state=random_state)
        validation_size_adjusted = validation_size / (1 - test_size)
        train_data, val_data = train_test_split(train_data, test_size=validation_size_adjusted, random_state=random_state)
        return train_data, val_data, test_data

    def perform_kfold(self, n_splits=5):
        """
        Performs K-Fold cross-validation on the data.

        Parameters:
            n_splits (int): Number of folds.

        Returns:
            Generator of train-test splits for each fold.
        """
        kf = KFold(n_splits=n_splits)
        for train_index, test_index in kf.split(self.data):
            train_data, test_data = self.data[train_index], self.data[test_index]
            yield train_data, test_data

    def normalize_data(self, data):
        """
        Normalizes the given data.

        Parameters:
            data (pd.DataFrame or np.ndarray): The data to be normalized.

        Returns:
            Normalized data.
        """
        # FIXME saving trnasform param
        scaler = StandardScaler()
        return scaler.fit_transform(data)

    def generate_trajectories(self, N, input_columns, output_columns):
        """
        Generates trajectories of N input/N output from the dataset.

        Parameters:
            N (int): Number of steps in each trajectory.
            input_columns (list): List of columns to be used as input.
            output_columns (list): List of columns to be used as output.

        Returns:
            Trajectories as a list of tuples (input, output).
        """
        # Implementation depends on the specific requirements of the trajectory generation
        pass

# Example usage
# reader = Reader('path_to_file.csv', 'csv')
# train_data, val_data, test_data = reader.split_data()

