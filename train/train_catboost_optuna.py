import mlflow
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

load_dotenv()

OPTUNA_DATABASE_URI = os.getenv("OPTUNA_DATABASE_URI")

assert OPTUNA_DATABASE_URI is not None, "Please set the OPTUNA_DATABASE_URI environment variable in your .env file."

GKF = GroupKFold(3)
clusters = pd.read_csv("data/gemstat/train_gemstat_clusters.csv")



logging.getLogger("mlflow").setLevel(logging.ERROR)


TARGETS = ["total_alkalinity", "electrical_conductance", "dissolved_reactive_phosphorus"]
SUB_TARGETS = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]


# mlflow.catboost.

# X_train, y_train, X_sub, sub_template = load_data_original()
X_train, y_train, X_sub, sub_template = load_data_clean()
# cat_features = X_train.select_dtypes("category").columns.tolist()   
# dtrain = Pool(X_train, y_train, cat_features=cat_features)
# dsub = Pool(X_sub, cat_features=cat_features)
dsub = Pool(X_sub)

def objective(trial, X, y, groups):
    # 1. Define the Parameter Space
    param = {
        "iterations": trial.suggest_int("iterations", 500, 2000),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10),
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS"]),
        "random_strength": trial.suggest_float("random_strength", 1e-8, 10, log=True),
        
        "od_type": "Iter",
        "od_wait": 50,
        "verbose": False,
        "allow_writing_files": False,
        "random_seed": 42,
        "task_type": "GPU",
        "objective": "MultiRMSE",
        "boosting_type": "Plain",
    }
    
    # Conditional parameters based on bootstrap_type
    if param["bootstrap_type"] == "Bayesian":
        param["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0, 10)
    elif param["bootstrap_type"] in ["Bernoulli", "MVS"]:
        param["subsample"] = trial.suggest_float("subsample", 0.1, 1)

    # 2. Strategy: GroupKFold using your Lat/Long clusters
    gkf = GroupKFold(n_splits=3)
    scores = []

    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        X_trn, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_trn, y_val = y.iloc[train_idx], y.iloc[val_idx]

        dtrain = Pool(X_trn, y_trn)
        dval = Pool(X_val, y_val)
        model = CatBoostRegressor(**param)
        model.fit(dtrain, eval_set=dval, early_stopping_rounds=100)
        
        preds = model.predict(dval)
        preds = np.nan_to_num(preds, posinf=1e9, neginf=-1e9)
        
        score = r2_score(y_val, preds)
        scores.append(score)

    return np.mean(scores)

# --- Execution ---
# X: Features (without targets/lat/long)
# y: Target
# groups: The 'geo_cluster' column you created earlier
pruner = optuna.pruners.PatientPruner(optuna.pruners.MedianPruner(), patience=50)
study = optuna.create_study(
    direction="maximize", storage=OPTUNA_DATABASE_URI, study_name="catboost_optimization", load_if_exists=True,
    pruner=pruner
)
study.optimize(
    lambda trial: objective(trial, X_train, y_train, clusters.clusters), 
    n_trials=100,
    gc_after_trial=True,
    show_progress_bar=True
)

print(f"Best R2: {study.best_value}")
print(f"Best Params: {study.best_params}")