import geopandas as gpd
import pandas as pd
from setup_logger import setup_logger
from typing_extensions import Literal
from pathlib import Path
import xgboost as xgb
from sklearn.metrics import r2_score
import numpy as np
import matplotlib.pyplot as plt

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


X_train, y_train = process_data("train")
X_validation, y_validation = process_data("validation")

params = {
    # --- Global Configuration ---
    "verbosity": 1,            # 0 (silent), 1 (warning), 2 (info), 3 (debug)
    "nthread": 4,           # int >= 1 or None

    # --- General Parameters ---
    "booster": "gbtree",       # "gbtree", "gblinear", "dart"
    "device": "cpu",           # "cpu", "cuda", "cuda:<ordinal>", "gpu", "gpu:<ordinal>"
    "eta": 0.01,                # range: [0,1]
    "gamma": 0.1,                # range: [0,∞)
    "max_depth": 16,            # int >= 0
    "min_child_weight": 1.5,     # float >= 0
    "max_delta_step": 1,       # float >= 0
    "subsample": 0.8,          # range: (0,1]
    "sampling_method": "uniform",  # "uniform", "gradient_based"
    "colsample_bytree": 0.8,   # range: (0,1]
    "colsample_bylevel": 0.8,  # range: (0,1]
    "colsample_bynode": 0.8,   # range: (0,1]
    "lambda": 7,             # range: [0,∞)
    "alpha": 1.5,              # range: [0,∞)
    "tree_method": "auto",     # "auto", "exact", "approx", "hist", "gpu_hist"
    "grow_policy": "lossguide",# "depthwise", "lossguide"
    "max_leaves": 0,           # int >= 0
    "max_bin": 128,            # int >= 2
    "num_parallel_tree": 2,    # int >= 1

    "objective": "reg:squarederror",  # see below for full list
    "eval_metric": "rmse",        # list[str] or str
    "seed": 0,                  # int
    "multi_strategy": "multi_output_tree",
}

num_round = 10000
verbose_eval = 1000
logger.info("running cross validation")
cv_scores = []
models = {}
validation_preds = []
r2_scores = []

for target in TARGETS:
    dtrain = xgb.DMatrix(X_train, y_train[target])
    dvalidation = xgb.DMatrix(X_validation)

    result = xgb.cv(
        params,
        dtrain,
        num_round,
        nfold=5,
        metrics={"rmse"},
        seed=0,
        early_stopping_rounds=20,
        verbose_eval=verbose_eval,
    )
    cv_score = result["test-rmse-mean"].iloc[-1].item()
    cv_scores.append(cv_score)
    max_round = result.shape[0]
    models[target] = xgb.train(params, dtrain, num_boost_round=max_round, verbose_eval=100)
    
    train_pred = models[target].predict(dtrain)
    validation_preds.append(models[target].predict(dvalidation))    
    
    r2 = r2_score(y_train[target], train_pred)
    r2_scores.append(r2)
    logger.info(f"Target: {target} | CV R2: {r2:.4f}")
logger.info(f"CV R2 Mean: {np.mean(r2_scores).item()}")

submission_names = [
    "Total Alkalinity",
    "Electrical Conductance",
    "Dissolved Reactive Phosphorus"
]
submission_templates = pd.read_csv("data/submission_template.csv")
validation_df = pd.DataFrame({col: pred for col, pred in zip(submission_names, validation_preds)})
submission_templates[submission_names] = validation_df

submission_path = Path("data/submission/submission_xgboost.csv")
submission_path.parent.mkdir(parents=True, exist_ok=True)
submission_templates.to_csv(submission_path, index=False)