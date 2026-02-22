import mlflow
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
from catboost import cv as catboost_cv

GKF = GroupKFold(3)
clusters = pd.read_csv("data/gemstat/train_gemstat_clusters.csv")



logging.getLogger("mlflow").setLevel(logging.ERROR)


TARGETS = ["total_alkalinity", "electrical_conductance", "dissolved_reactive_phosphorus"]
SUB_TARGETS = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]


# mlflow.catboost.

# X_train, y_train, X_sub, sub_template = load_data_original()
X_train, y_train, X_sub, sub_template = load_data_clean()
cat_features = X_train.select_dtypes("category").columns.tolist()   
dtrain = Pool(X_train, y_train, cat_features=cat_features)
dsub = Pool(X_sub, cat_features=cat_features)

verbose = 500
params = {
    "od_type": "Iter",
    "od_wait": 50,
    "verbose": False,
    "allow_writing_files": False,
    "random_seed": 42,
    "task_type": "GPU",
    "objective": "MultiRMSE",
    "boosting_type": "Plain",

    # Optimized parameters from 
    "iterations": 1602,
    "learning_rate": 0.011988276207032862,
    "depth": 6,
    "l2_leaf_reg": 2.409043945873809,
    "bootstrap_type": "Bernoulli",
    "random_strength": 0.0012511786141114957,
    "subsample": 0.12914321106035717,
}
model = CatBoostRegressor(**params)

with mlflow.start_run(run_name="Catboost"):
    model.fit(dtrain, verbose=verbose)
    mlflow.log_params(params)
    mlflow.catboost.log_model(model, "catboost-model-grid")
    mlflow.log_input(X_train)

    train_score = r2_score(model.predict(dtrain), y_train)
    mlflow.log_metric("training_r2_score", train_score)
    sub_template[SUB_TARGETS] = model.predict(dsub)

    sub_path = "data/submission/submission_catboost.csv"
    sub_template.to_csv(sub_path, index=False)
    
    # mlflow.log_artifact("catboost_grid_search_results.csv")
    # results["cv_results"].to_csv("catboost_grid_search_results.csv", index=False)
    mlflow.log_artifact(sub_path)
    # print(f"Train R2: {train_score:.3f}, CV RMSE: {cv_score_mean:.3f}")
