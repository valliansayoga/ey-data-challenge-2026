import pandas as pd
from .preprocess import preprocess, preprocess_original

TARGETS = [
    "total_alkalinity",
    "electrical_conductance",
    "dissolved_reactive_phosphorus",
]


def load_data_clean():
    """
    Returns preprocessed
    X_train, y_train, X_sub, sub_template
    """
    train = pd.read_parquet("data/gemstat/train_gemstat_final_cleaned.parquet")
    sub = pd.read_parquet("data/gemstat/sub_gemstat_final_cleaned.parquet")
    sub_template = pd.read_csv("data/submission_template.csv")

    X_train, y_train = train.drop(TARGETS, axis=1), train[TARGETS]
    X_sub = sub.drop(TARGETS, axis=1)

    X_train = preprocess(X_train)
    X_sub = preprocess(X_sub)
    return X_train, y_train, X_sub, sub_template


def load_data_original():
    """
    Returns preprocessed with missing and unencoded strings
    X_train, y_train, X_sub, sub_template
    """
    train = pd.read_parquet("data/gemstat/train_gemstat.parquet")
    sub = pd.read_parquet("data/gemstat/sub_gemstat.parquet")
    sub_template = pd.read_csv("data/submission_template.csv")

    X_train, y_train = train.drop(TARGETS, axis=1), train[TARGETS]
    X_sub = sub.drop(TARGETS, axis=1)

    X_train = preprocess_original(X_train)
    X_sub = preprocess_original(X_sub)
    return X_train, y_train, X_sub, sub_template


def load_data_augment():
    """
    Returns preprocessed train with more samples
    X_train, y_train, X_sub, sub_template
    """
    train = pd.read_parquet("data/gemstat/train_augment_final_cleaned.parquet")
    sub = pd.read_parquet("data/gemstat/sub_gemstat_final_cleaned.parquet")
    sub_template = pd.read_csv("data/submission_template.csv")

    X_train, y_train = train.drop(TARGETS, axis=1), train[TARGETS]
    X_sub = sub[X_train.columns]

    X_train = preprocess_original(X_train)
    X_sub = preprocess_original(X_sub)
    return X_train, y_train, X_sub, sub_template


def cv_split(cv_object, X, y):
    """
    Yields split X and y to
    X_train, X_test, y_train, y_test
    """
    for train_indices, test_indices in cv_object.split(X, y):
        yield (
            X.iloc[train_indices],
            X.iloc[test_indices],
            y.iloc[train_indices],
            y.iloc[test_indices],
        )
