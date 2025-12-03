import pandas as pd
import numpy as np
import optuna
from typing import List
from optuna.samplers import TPESampler
from sklearn.model_selection import TimeSeriesSplit, KFold
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor as xgb
import warnings
warnings.filterwarnings("ignore")

useless_cols_in_train = [
    'Unnamed: 0',
    'training',
]

useless_cols_in_test = [
    'Unnamed: 0', 
]

def load_data(filepath:str, useless_cols:List[str]) -> pd.DataFrame:
    """
    Function to load the dataset

    filepath: Path of the file to load
    useless_cols: Columns to skip reading
    return: Loaded dataset
    """
    # Read the CSV file
    data = pd.read_csv(filepath, parse_dates=["Timestamp"]).iloc[2:].drop(columns=useless_cols).apply(pd.to_numeric, errors='coerce')
    data['Timestamp'] = pd.to_datetime(data['Timestamp'], errors='coerce')

    data['year'] = data['Timestamp'].dt.year
    data['month'] = data['Timestamp'].dt.month
    data['day'] = data['Timestamp'].dt.day

    # Fractional hours
    data['hour'] = data['Timestamp'].dt.hour
    data['minute'] = data['Timestamp'].dt.minute
    data['time_in_hours'] = data['hour'] + data['minute'] / 60

    # Cyclical encoding
    data['time_sin'] = np.sin(2 * np.pi * data['time_in_hours'] / 24)
    data['time_cos'] = np.cos(2 * np.pi * data['time_in_hours'] / 24)

    # Drop intermediate columns
    data = data.drop(columns=['Timestamp', 'hour', 'minute', 'time_in_hours'])

    # Return the dataset
    return data

def get_ratio_clearing(data:pd.DataFrame) -> None:
    """
    Void function to print the ratio after clearing the data

    data: Dataset used to the get the ratio
    """
    # Dataset removing all rows with missing value
    data_1 = data.copy().dropna()
    # Dataset removing all rows with tar missing value
    data_2 = data.copy().dropna(subset=["target_feature"])
    print(f"The ratio of removing all missing: {100 * len(data_1) / len(data): .2f}%")
    print(f"The ratio of removing tar missing: {100 * len(data_2) / len(data): .2f}%\n")

def clear_data(data:pd.DataFrame, only_tar:bool=True) -> pd.DataFrame:
    """
    Function to remove the rows with missing value

    data: Dataset to be cleared
    only_tar: Whether to remove rows with any missing value or only tar missing
    return: Cleared dataset
    """
    if only_tar:
        return data.copy().dropna(subset=["target_feature"])
    return data.copy().dropna()

def run_xgb_opt_ind():
    """
    Hyperparameter-tuning assuming independence of observations

    10-fold cross-validation with random suffle
        -> Whether include or exclude missing values set as a hyper to tune
        -> n_estimators / num_boost_rounds as one hyper (no early stopping)
        -> GPU (cuda) mandatory

    Optuna optimization for mean validation mae:
        -> TPE sampler
    """
    def objective(trial):

        # if remove all rows with missing value or the rows with missing target
        only_tar = trial.suggest_categorical("only_tar", [True, False])
        train = load_data("train.csv", useless_cols_in_train)
        train = clear_data(train, only_tar)

        # set the parameters
        params = {
            # Number of trees
            "n_estimators": trial.suggest_int("n_estimators", 100, 1_000),
            # Tree depth
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            # Learning rate
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.3, log=True),
            # Subsample ratio of training instances
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            # Subsample ratio of columns when constructing each tree
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            # Regularization
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),  # L1
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0), # L2
            # Minimum sum of instance weight needed in a child
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            # Optional: gamma - minimum loss reduction to make a split
            "gamma": trial.suggest_float("gamma", 0.0, 10.0),
            # Random seed for reproducibility
            "random_state": 42,
            # Tree method (optional, good for speed with large datasets)
            "tree_method": "hist",
            # GPU
            "device": "cuda",
            # Evaluation metric
            "eval_metric": "mae",
            # verbosity
            "verbosity": 0,
        }  

        # set the K fold cross-validation
        kf = KFold(n_splits=10, shuffle=True, random_state=42)
        scores = []

        # set the features and target
        X = train.copy().drop(columns=["target_feature"])
        y = train.copy()["target_feature"]

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # fit the model
            model = xgb(**params)
            model.fit(
                X_train, y_train,
                verbose=False,
            )

            y_pred = model.predict(X_val)
            mae = mean_absolute_error(y_val, y_pred)
            scores.append(mae)

        # Return the objective function to optimize
        return np.mean(scores)

    # Create study and optimize
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=42))
    study.optimize(objective, n_trials=10, show_progress_bar=True)

    print("Best Params:", study.best_params)
    print("Best MSE:", study.best_value)

def run_xgb_opt():
    """
    Hyperparameter-tuning by following temporal order
        -> train = clear_data(train, False/True) determine whether to include missing values

    5 splits time series cross-validation by temporal order
        -> n_estimators / num_boost_rounds as one hyper (no early stopping)
        -> GPU (cuda) mandatory

    Optuna optimization for mean validation mae:
        -> TPE sampler
    """
    def objective(trial):

        train = load_data("data/train.csv", useless_cols_in_train)
        train = clear_data(train, False)

        # set the parameters
        params = {
            # Number of trees
            "n_estimators": trial.suggest_int("n_estimators", 100, 1_000),
            # Tree depth
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            # Learning rate
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.3, log=True),
            # Subsample ratio of training instances
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            # Subsample ratio of columns when constructing each tree
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            # Regularization
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),  # L1
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0), # L2
            # Minimum sum of instance weight needed in a child
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            # Optional: gamma - minimum loss reduction to make a split
            "gamma": trial.suggest_float("gamma", 0.0, 10.0),
            # Random seed for reproducibility
            "random_state": 42,
            # Tree method (optional, good for speed with large datasets)
            "tree_method": "hist",
            # GPU
            "device": "cuda",
            # Evaluation metric
            "eval_metric": "mae",
            # verbosity
            "verbosity": 0,
        }  
        
        X = train.copy().drop(columns=["target_feature"])
        y = train.copy()["target_feature"]

        tscv = TimeSeriesSplit(n_splits=5)

        maes = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = xgb(**params)

            model.fit(
                X_train, y_train,
                verbose=False,
            )

            y_pred = model.predict(X_val)
            mae = mean_absolute_error(y_val, y_pred)
            maes.append(mae)

        return np.mean(maes)
    
    # Create study and optimize
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=42))
    study.optimize(objective, n_trials=1000, show_progress_bar=True)

    print("Best Params:", study.best_params)
    print("Best MAE:", study.best_value)

def run_xgb_model():
    """
    Train mode and predict the test
        -> train = clear_data(train, False/True) determine whether to include missing values
    """

    print("=====The data is loading=====")
    train = load_data("data/train.csv", useless_cols_in_train)
    test = load_data("data/test.csv", useless_cols_in_test)
    train = clear_data(train, only_tar=True)

    ind_params = {
        'n_estimators': 4126, 
        'max_depth': 12, 
        'learning_rate': 0.017511461488525188, 
        'subsample': 0.6964376613347724, 
        'colsample_bytree': 0.5104169152603376, 
        'reg_alpha': 4.830628381742968, 
        'reg_lambda': 6.873003258574976, 
        'min_child_weight': 8, 
        'gamma': 0.0016973430815546732,
        "random_state": 42,
        "tree_method": "hist",
        "device": "cuda",
        "eval_metric": "mae",
        "verbosity": 0,
    }  

    false_params = {
        'n_estimators': 6581, 
        'max_depth': 8, 
        'learning_rate': 0.008252337208155108, 
        'subsample': 0.5520081694301573, 
        'colsample_bytree': 0.510822791013725, 
        'reg_alpha': 0.25823502476318144, 
        'reg_lambda': 0.25517205519730607, 
        'min_child_weight': 1, 
        'gamma': 0.1943418075011115,
        "random_state": 42,
        "tree_method": "hist",
        "device": "cuda",
        "eval_metric": "mae",
        "verbosity": 0,
    }

    true_params = {
        'n_estimators': 6746, 
        'max_depth': 13, 
        'learning_rate': 0.0020555640924557078, 
        'subsample': 0.7598065902919184, 
        'colsample_bytree': 0.9442616739052557, 
        'reg_alpha': 0.5449889197696773, 
        'reg_lambda': 0.23316083702075965, 
        'min_child_weight': 14, 
        'gamma': 0.02467041598995623,
        "random_state": 42,
        "tree_method": "hist",
        "device": "cuda",
        "eval_metric": "mae",
        "verbosity": 0,
    }

    X = train.copy().drop(columns=["target_feature"])
    y = train.copy()["target_feature"]

    print("=====The model is preparing=====")
    model = xgb(**true_params)

    print("=====The model is training=====")
    model.fit(
        X, y,
        verbose=False,
    )

    print("=====The model is predicting=====")
    y_pred = model.predict(test)
    test["target_feature"] = y_pred
    whole_test = pd.read_csv("data/test.csv").iloc[2:]
    result = pd.concat([whole_test["Unnamed: 0"], test["target_feature"]], axis=1)
    result.columns = ["id", "target_feature"]
    result.to_csv("output.csv", index=False)
    print("=====Output written done=====")

def train_mlp_model():
    pass

if __name__ == "__main__":
    pass