import mlflow


@mlflow.trace
def trace_cv_scores(cv_scores):
    return cv_scores


@mlflow.trace
def trace_cv_score_mean(cv_scores):
    return cv_scores.mean()


@mlflow.trace(name="submission")
def predict_with_tracing(model, data):
    result = model.predict(data)
    return result
