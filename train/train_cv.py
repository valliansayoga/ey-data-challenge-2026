import mlflow
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
from scripts.trace import predict_with_tracing, trace_cv_score_mean
from scripts.load_data import load_data_clean, load_data_augment
import logging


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


mlflow.sklearn.autolog()

param_grid = {
    "est__n_estimators": [50, 100, 200, 300],
    "est__max_depth": [6, 8, 12, None],
    "est__min_samples_split": [2, 3, 4, 5],
    "imputer__strategy": ["mean", "median"],
}
# X_train, y_train, X_sub, y_sub, sub_template = load_data()
X_train, y_train, X_sub, sub_template = load_data_augment()

with mlflow.start_run(run_name="Grid Search"):
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer()),
            ("scaler", StandardScaler()),
            ("est", RandomForestRegressor(random_state=42, n_jobs=-1)),
        ]
    )
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,  # Reduced to 5 for speed during search, use 10 for final
        scoring="r2",
        n_jobs=-1,
        verbose=1,
    )

    # Fit Grid Search
    grid_search.fit(X_train, y_train)

    # Log best parameters and scores manually if needed (autolog handles most)
    best_pipeline = grid_search.best_estimator_
    cv_score = grid_search.best_score_

    # Predict and Save
    train_preds = best_pipeline.predict(X_train)
    train_r2 = r2_score(y_train, train_preds)

    trace_cv_score_mean(cv_score)

    sub_template[SUB_TARGETS] = predict_with_tracing(best_pipeline, X_sub)
    sub_template.to_csv("data/submission/submission_grid_search.csv", index=False)

    print(f"Best CV R2: {cv_score:.3f}")
    print(f"Train R2: {train_r2:.3f}")
    print(f"Best Params: {grid_search.best_params_}")
