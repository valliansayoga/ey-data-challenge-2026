import mlflow
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_validate, GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from scripts.trace import trace_cv_score_mean
from scripts.load_data import load_data_clean, load_data_augment
import logging
import pandas as pd


logging.getLogger("mlflow").setLevel(logging.ERROR)


TARGETS = [
    "total_alkalinity",
    "electrical_conductance",
    "dissolved_reactive_phosphorus",
]
SUB_TARGETS = [
    "Total Alkalinity",
    "Electrical Conductance",
    "Dissolved Reactive Phosphorus",
]
GKF = GroupKFold(4)

mlflow.sklearn.autolog()

# X_train, y_train, X_sub, sub_template = load_data_clean()
# clusters = pd.read_csv("data/gemstat/train_gemstat_clusters.csv")

X_train, y_train, X_sub, sub_template = load_data_augment()
# clusters = pd.read_csv("data/gemstat/train_augment_clusters_h3.csv")
clusters = pd.read_csv("data/gemstat/train_augment_clusters.csv")

kwargs = {
    "n_estimators": 250,
    # "max_depth": 8,
    "criterion": "poisson",
    "max_features": "log2",
    "oob_score": True,
    "max_samples": 0.8,
    # "min_samples_split": 3,
    # "min_samples_leaf": 2,
    "n_jobs": -1,
}
with mlflow.start_run(run_name="Traditional CV"):
    model = RandomForestRegressor(**kwargs, random_state=42)
    pipeline = make_pipeline(
        SimpleImputer(),
        StandardScaler(),
        # PCA(n_components=5, random_state=42),
        model,
    )
    results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=GKF.split(X_train, y_train, clusters["clusters"]),
        n_jobs=-1,
        scoring="r2",
        verbose=2,
    )

    cv_score_mean = results["test_score"].mean()
    cv_scores = results["test_score"]
    trace_cv_score_mean(cv_score_mean)
    pipeline.fit(X_train, y_train)
    train_score = r2_score(pipeline.predict(X_train), y_train)

    sub_path = "data/submission/submission.csv"
    sub_template[SUB_TARGETS] = pipeline.predict(X_sub)
    sub_template.to_csv(sub_path, index=False)
    mlflow.log_artifact(sub_path)
    print(f"Train R2: {train_score:.3f}, CV R2: {cv_score_mean:.3f}")
