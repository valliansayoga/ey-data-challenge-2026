call .venv\Scripts\activate
mlflow server --backend-store-uri "sqlite:///mlflow.db" --port 6942