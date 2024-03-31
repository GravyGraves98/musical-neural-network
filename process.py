from collections import Counter
from scipy.stats import chi2
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import numpy as np
import yaml


def read_config(file_path):
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)

    # Validate config
    valid_action_types = ["test", "train"]
    #valid_model_types = ["decision_tree", "random_forest"]
    #valid_ig_types = ["entropy", "mis_error", "gini"]

    action_type = config.get('action_type')
    # model_type = config.get('model_type')
    # ig_type = config.get('ig_type')
    # alpha_level = float(config.get('alpha_level'))
    # min_sample_split = config.get('min_sample_split')
    # max_depth = config.get('max_depth')
    # num_features = config.get('num_features')
    # num_trees = config.get('num_trees')

    if action_type not in valid_action_types:
        raise ValueError(f"Invalid action_type: {action_type}")
    # if model_type not in valid_model_types:
    #     raise ValueError(f"Invalid model_type: {model_type}")
    # if ig_type not in valid_ig_types:
    #     raise ValueError(f"Invalid ig_type: {ig_type}")
    # if not 0.01 <= alpha_level <= 0.9:
    #     raise ValueError("alpha_level must be a float in the range [0.01 - 0.9]")
    # if not 2 <= min_sample_split <= 40:
    #     raise ValueError("min_sample_split must be an int in the range [2 - 40]")
    # if not 1 <= max_depth <= 100:
    #     raise ValueError("max_depth must be an int in the range [1 - 100]")
    # if not 1 <= num_features <= 20:
    #     raise ValueError("num_features must be an int in the range [1 - 20]")
    # if not 1 <= num_trees <= 50:
    #     raise ValueError("num_trees must be an int in the range [1 - 50]")

    return config


def process_data(df, mode):
    df.fillna(value=np.nan, inplace=True)
    # n = len(df.columns) - 1  # Number of features
    n = 26
    selected_rows = df.iloc[:len(df)]

    if mode == "validate":
        y = selected_rows.iloc[:, n].values  # Our classes
    else:
        y = None

    audio_id = selected_rows.iloc[:, 0]  # Select IDs
    X_categorical = selected_rows.iloc[:, 1:10].values  # Select categorical features
    X_numerical = selected_rows.iloc[:, 10:n].values  # Select numerical features

    # Accounting for missing data
    num_impute = SimpleImputer(strategy='mean')
    X_num_imputed = num_impute.fit_transform(X_numerical)
    cat_impute = SimpleImputer(strategy='most_frequent')
    X_cat_imputed = cat_impute.fit_transform(X_categorical)

    label_encoders = {}
    for i, column in enumerate(X_cat_imputed.T):  # Transpose to iterate over columns
        label_encoders[i] = LabelEncoder()
        X_cat_imputed[:, i] = label_encoders[i].fit_transform(column)

    X = np.concatenate((X_cat_imputed, X_num_imputed), axis=1)

    return X, y, trans_ID
