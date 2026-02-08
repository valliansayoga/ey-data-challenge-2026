import geopandas as gpd
import pandas as pd
from setup_logger import setup_logger
from typing_extensions import Literal
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, AdaBoostRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score
from sklearn.base import BaseEstimator, clone
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from prepare_dataset import process_data
from concat_final_features import main as main_concat_final_features


logger = setup_logger("train")
TARGETS = ["total_alkalinity", "electrical_conductance", "dissolved_reactive_phosphorus"]
RECREATE_DATA = False

if RECREATE_DATA:
    main_concat_final_features()


def train_sklearn(
    model_class: BaseEstimator, 
    X: pd.DataFrame | gpd.GeoDataFrame,
    y: pd.Series | gpd.GeoSeries
) -> BaseEstimator:
    model = clone(model_class)
    model.fit(X, y)
    return model

X_train, y_train = process_data("train")
X_validation, y_validation = process_data("validation")

# train_means = X_train.median(numeric_only=True)
# X_train = X_train.fillna(train_means)
# X_validation = X_validation.fillna(train_means)

model_kwargs = {
    # # ET / RF
    "random_state": 42,
    "n_jobs": -1,
    "n_estimators": 300,
    "max_features": "sqrt",
    "max_depth": 8,
    # "max_samples": 0.95,
    "criterion": "poisson",
    # "oob_score": True

    # # HGB
    # "max_features": 0.8,
    # "max_iter": 1000,
    # "loss": "poisson",
    # "quantile": 0.75,
    # "l2_regularization": 2,
    # "learning_rate": 0.01,

    # "poly": 3,
    # "kernel": "poly",

    # # KNN
    # "weights": "distance",
}

model = make_pipeline(
    # StandardScaler(),
    RobustScaler(),
    SimpleImputer(strategy="median"),
    # KNNImputer(),
    # ExtraTreesRegressor(**model_kwargs),
    RandomForestRegressor(**model_kwargs),
    # KNeighborsRegressor(**model_kwargs),
    # AdaBoostRegressor(ExtraTreesRegressor(**model_kwargs), n_estimators=100, random_state=42, loss="square")

    # HistGradientBoostingRegressor(**model_kwargs)
)
models = {}
cv_scores = list()
validation_preds = []
r2_scores = []

for target in TARGETS:
    cv_score = cross_val_score(model, X_train, y_train[target], cv=5).mean().item()
    cv_scores.append(cv_score)
    models[target] = train_sklearn(model, X=X_train, y=y_train[target])
    
    train_pred = models[target].predict(X_train)
    validation_preds.append(models[target].predict(X_validation))    
    
    r2 = r2_score(y_train[target], train_pred)
    r2_scores.append(r2)
    logger.info(f"Target: {target} | CV R2: {cv_score:.4f}")
logger.info(f"CV R2 Mean: {np.mean(cv_score).item():.4f}")

submission_names = [
    "Total Alkalinity",
    "Electrical Conductance",
    "Dissolved Reactive Phosphorus"
]
submission_templates = pd.read_csv("data/submission_template.csv")
validation_df = pd.DataFrame({col: pred for col, pred in zip(submission_names, validation_preds)})
submission_templates[submission_names] = validation_df

submission_path = Path("data/submission/submission.csv")
submission_path.parent.mkdir(parents=True, exist_ok=True)
submission_templates.to_csv(submission_path, index=False)