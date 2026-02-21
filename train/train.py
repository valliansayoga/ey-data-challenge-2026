import mlflow
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import cross_validate
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from .trace import predict_with_tracing, trace_cv_score_mean
from .load_data import load_data
import logging


logging.getLogger("mlflow").setLevel(logging.ERROR)


TARGETS = ["total_alkalinity", "electrical_conductance", "dissolved_reactive_phosphorus"]
SUB_TARGETS = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]


mlflow.sklearn.autolog()

X_train, y_train, X_sub, y_sub, sub_template = load_data()


# Train model - MLflow automatically logs everything!
with mlflow.start_run(run_name="Traditional CV"):
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    pipeline = make_pipeline(
        SimpleImputer(),
        StandardScaler(),
        model
    )
    results = cross_validate(pipeline, X_train, y_train, cv=10, n_jobs=-1, scoring="r2")

    cv_score_mean = results["test_score"].mean()
    cv_scores = results["test_score"]
    trace_cv_score_mean(cv_score_mean)
    pipeline.fit(X_train, y_train)
    train_score = r2_score(pipeline.predict(X_train), y_train)
    sub_template[SUB_TARGETS] = predict_with_tracing(pipeline, X_sub)
    sub_template.to_csv("data/submission/submission_traditional.csv", index=False)
    print(f"Train R2: {train_score:.3f}, CV R2: {cv_score_mean:.3f}")
