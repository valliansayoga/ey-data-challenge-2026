import numpy as np
import optuna
from optuna.trial import TrialState
from dotenv import load_dotenv
import os
import mlflow
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_validate, GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
from scripts.trace import predict_with_tracing, trace_cv_score_mean
from scripts.load_data import load_data_clean
from sklearn.decomposition import PCA
import logging
import pandas as pd

load_dotenv()

OPTUNA_DATABASE_URI = os.getenv("OPTUNA_DATABASE_URI")

assert OPTUNA_DATABASE_URI is not None, "Please set the OPTUNA_DATABASE_URI environment variable in your .env file."

logging.getLogger("mlflow").setLevel(logging.ERROR)


TARGETS = ["total_alkalinity", "electrical_conductance", "dissolved_reactive_phosphorus"]
SUB_TARGETS = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]
GKF = GroupKFold(5)

mlflow.sklearn.autolog()

X_train, y_train, X_sub, sub_template = load_data_clean()
clusters = pd.read_csv("data/gemstat/train_gemstat_clusters.csv")

def objective(trial, X, y, groups):
    param = {
        "n_estimators": trial.suggest_int("iterations", 50, 2000),
        "max_depth": trial.suggest_int("max_depth", 2, 24),
        "criterion": trial.suggest_categorical("criterion", ["squared_error", "poisson", "absolute_error", "friedman_mse"]),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "min_weight_fraction_leaf": trial.suggest_float("min_weight_fraction_leaf", 0, 0.5),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 16, 16*5, step=16),
        "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 0, 1.0),
        "oob_score": trial.suggest_categorical("oob_score", [True, False]),
        
        
        # "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        "random_state": 42,

        "max_samples": trial.suggest_float("max_samples", 0.1, 1.0),
        "n_jobs": -1,
    }
    
    # 2. Strategy: GroupKFold using your Lat/Long clusters
    gkf = GroupKFold(n_splits=3)
    scores = []

    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        X_trn, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_trn, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = RandomForestRegressor(**param)
        pipeline = Pipeline([
            ("imputer", SimpleImputer()),
            ("scaler", StandardScaler()),
            ("model", model)
        ])
        pipeline.fit(X_trn, y_trn)
        
        preds = pipeline.predict(X_val)
        preds = np.nan_to_num(preds, posinf=1e9, neginf=-1e9)
        
        score = r2_score(y_val, preds)
        scores.append(score)

    return np.mean(scores)

pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10, interval_steps=5)
study = optuna.create_study(
    direction="maximize", storage=OPTUNA_DATABASE_URI, study_name="rf_optimization", load_if_exists=True,
    pruner=pruner
)


print("Total:", len(study.trials))
print("Complete:", sum(t.state == TrialState.COMPLETE for t in study.trials))
print("Failed:", sum(t.state == TrialState.FAIL for t in study.trials))
print("Pruned:", sum(t.state == TrialState.PRUNED for t in study.trials))
study.optimize(
    lambda trial: objective(trial, X_train, y_train, clusters.clusters), 
    n_trials=100,
    gc_after_trial=True,
    show_progress_bar=True,
    n_jobs=2
)

print(f"Best R2: {study.best_value}")
print(f"Best Params: {study.best_params}")