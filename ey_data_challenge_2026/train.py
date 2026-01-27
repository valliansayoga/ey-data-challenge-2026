import geopandas as gpd
import pandas as pd
from setup_logger import setup_logger
from typing_extensions import Literal
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score
from sklearn.base import BaseEstimator, clone
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer, KNNImputer


logger = setup_logger("train")
TARGETS = ["total_alkalinity", "electrical_conductance", "dissolved_reactive_phosphorus"]
"""
1. Load base data -> Load with suffix train / validation
2. Load features -> Scan a dir with suffix
3. Merge base to features one by one
4. Return data
"""

def merge_features(
    base_data: gpd.GeoDataFrame, 
    feature_gdfs: list[gpd.GeoDataFrame],
) -> gpd.GeoDataFrame:
    final_data = base_data.copy()
    for feature in feature_gdfs:
        final_data = final_data.merge(feature, on="idx", how="left")
    return final_data.drop("idx", axis=1)

def process_data(type_: Literal["train", "validation"]) -> gpd.GeoDataFrame:
    BASE_DATA_DIR = Path("data/cleaned")
    READY_TO_TRAIN_DIR = Path("data/ready_to_join")
    feature_paths = sorted(READY_TO_TRAIN_DIR.glob(f"{type_}*.parquet"))
    feature_gdfs = [pd.read_parquet(path) for path in feature_paths]
    base_data = gpd.read_parquet(BASE_DATA_DIR / f"spatial_{type_}.parquet")
    
    final_data = merge_features(base_data, feature_gdfs)
    final_data["year"] = final_data["sample_date"].dt.year
    final_data["quarter"] = final_data["sample_date"].dt.quarter
    final_data["day"] = final_data["sample_date"].dt.day
    final_data["weekday"] = final_data["sample_date"].dt.weekday
    final_data["day_of_year"] = final_data["sample_date"].dt.day_of_year
    drop = ["latitude", "longitude", "sample_date", "geometry", "bbox", "roi_geometry"]
    final_data = final_data.drop(columns=drop)
    return final_data.drop(columns=TARGETS), final_data[TARGETS]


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
    "random_state": 42,
    "n_jobs": -1,
    "n_estimators": 300,
    "max_features": "log2",
    "max_depth": 16,
    # "max_samples": 0.8,
    # "oob_score": True

    # "max_features": 0.8,
    # "max_iter": 1000,
    # # "loss": "quantile",
    # # "quantile": 0.75,
    # "l2_regularization": 1,
    # "learning_rate": 0.01,
}

model = make_pipeline(
    # SimpleImputer(strategy="median"),
    KNNImputer(),
    ExtraTreesRegressor(**model_kwargs),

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
logger.info(f"CV R2 Mean: {np.mean(cv_score).item()}")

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