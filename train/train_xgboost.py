import mlflow
import mlflow.xgboost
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
from xgboost import DMatrix, XGBRegressor
import xgboost as xgb


logging.getLogger("mlflow").setLevel(logging.ERROR)

TARGETS = ["total_alkalinity", "electrical_conductance", "dissolved_reactive_phosphorus"]
SUB_TARGETS = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]


mlflow.xgboost.autolog()

# X_train, y_train, X_sub, sub_template = load_data_original()
X_train, y_train, X_sub, sub_template = load_data_clean()
dtrain = DMatrix(X_train, y_train, enable_categorical=True)
dsub = DMatrix(X_sub, enable_categorical=True)

params = {
    "random_state": 42,
    "lambda": 5,
    "alpha": 1,
    "max_depth": 8,
    "eta": 0.05,
    "device": "cuda",
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "colsample_bylevel": 0.8,
    "colsample_bynode": 0.8,
    # "sampling_method": "gradient_based",
    # "grow_policy": "lossguide"
}


with mlflow.start_run(run_name="XGB CV"):
    results = xgb.cv(
        params, 
        dtrain, 
        nfold=3,
        seed=42,
        # folds=GKF.split(X_train, y_train, clusters["clusters"]),
        num_boost_round=1000, 
        early_stopping_rounds=20,
    )
    max_round = len(results)
    train_rmse, _, test_rmse, _ = results.tail(1).values[0]
    model = xgb.train(params, dtrain, num_boost_round=max_round)

    cv_score_mean = test_rmse
    trace_cv_score_mean(cv_score_mean)

    train_score = r2_score(model.predict(dtrain), y_train)
    sub_template[SUB_TARGETS] = model.predict(dsub)

    sub_path = "data/submission/submission_xgb.csv"
    sub_template.to_csv(sub_path, index=False)
    mlflow.log_artifact(sub_path)
    print(f"Train R2: {train_score:.3f}, CV RMSE: {cv_score_mean:.3f}")
