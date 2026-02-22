from matplotlib.pyplot import step
from optuna.trial import TrialState
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from scripts.trace import predict_with_tracing, trace_cv_score_mean
from scripts.load_data import load_data_clean, load_data_original
import logging
from catboost import CatBoostRegressor, Pool
import numpy as np
from dotenv import load_dotenv
import os


optuna.logging.set_verbosity(optuna.logging.DEBUG)
load_dotenv()

OPTUNA_DATABASE_URI = os.getenv("OPTUNA_DATABASE_URI")

assert OPTUNA_DATABASE_URI is not None, "Please set the OPTUNA_DATABASE_URI environment variable in your .env file."

GKF = GroupKFold(3)
clusters = pd.read_csv("data/gemstat/train_gemstat_clusters.csv")



logging.getLogger("mlflow").setLevel(logging.ERROR)


TARGETS = ["total_alkalinity", "electrical_conductance", "dissolved_reactive_phosphorus"]
SUB_TARGETS = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]


# mlflow.catboost.

X_train, y_train, X_sub, sub_template = load_data_original()
# X_train, y_train, X_sub, sub_template = load_data_clean()


keep_cols = X_train.isna().sum() / len(X_train)
keep_cols = keep_cols[keep_cols <= 0.5].index.tolist()

X_train = X_train[keep_cols]
X_sub = X_sub[keep_cols]

cat_features = X_train.select_dtypes("category").columns.tolist()

# dtrain = Pool(X_train, y_train, cat_features=cat_features)
dsub = Pool(X_sub, cat_features=cat_features)
# dsub = Pool(X_sub)


def data_generator(X=X_train, y=y_train, groups=clusters.clusters):
    gkf = GroupKFold(n_splits=3)

    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        X_trn, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_trn, y_val = y.iloc[train_idx], y.iloc[val_idx]
        yield X_trn, y_trn, X_val, y_val

def objective(trial: optuna.Trial):
    # 1. Define the Parameter Space
    param = {
        "iterations": trial.suggest_int("iterations", 500, 2000),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10),
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS", "Poisson"]),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 20),
        # "max_leaves": trial.suggest_int("max_leaves", 16, 255, step=16),
        "nan_mode": trial.suggest_categorical("nan_mode", ["Min", "Max"]),
        # "random_strength": trial.suggest_float("random_strength", 1e-8, 10, log=True),
        
        "od_type": "Iter",
        "od_wait": 50,
        "verbose": False,
        "allow_writing_files": False,
        "random_seed": 42,
        "task_type": "GPU",
        "objective": "MultiRMSE",
        "boosting_type": "Plain",
        # "gpu_ram_part": 0.5,
    }
    
    # Conditional parameters based on bootstrap_type
    if param["bootstrap_type"] == "Bayesian":
        param["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0, 10)
    elif param["bootstrap_type"] in ["Bernoulli", "MVS", "Poisson"]:
        param["subsample"] = trial.suggest_float("subsample", 0.1, 1)

    # 2. Strategy: GroupKFold using your Lat/Long clusters
    scores = []

    for X_trn, y_trn, X_val, y_val in data_generator():
        model = CatBoostRegressor(**param)
        model.fit(X_trn, y_trn, eval_set=[(X_val, y_val)], early_stopping_rounds=50, cat_features=cat_features)
        
        preds = model.predict(X_val)
        preds = np.nan_to_num(preds, posinf=1e9, neginf=-1e9)
        
        score = r2_score(y_val, preds)
        scores.append(score)
    return np.mean(scores)

pruner = None
study = optuna.create_study(
    direction="maximize", storage=OPTUNA_DATABASE_URI, study_name="catboost_optimization", 
    load_if_exists=True,
    pruner=pruner
)


print("Total:", len(study.trials))
print("Complete:", sum(t.state == TrialState.COMPLETE for t in study.trials))
print("Failed:", sum(t.state == TrialState.FAIL for t in study.trials))
print("Pruned:", sum(t.state == TrialState.PRUNED for t in study.trials))
study.optimize(
    objective, 
    n_trials=100,
    gc_after_trial=True,
    show_progress_bar=True
)

print(f"Best R2: {study.best_value}")
print(f"Best Params: {study.best_params}")