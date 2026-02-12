import pandas as pd
from setup_logger import setup_logger
from pathlib import Path
import numpy as np
from sklearn.metrics import r2_score, root_mean_squared_error
from prepare_dataset import process_data
from concat_final_features import main as main_concat_final_features
from sklearn.model_selection import train_test_split
import xgboost as xgb

logger = setup_logger("train")

TARGETS = [
    "total_alkalinity",
    "electrical_conductance",
    "dissolved_reactive_phosphorus",
]

RECREATE_DATA = False
if RECREATE_DATA:
    main_concat_final_features()

# ------------------------------------------------------------------
# Load data (explicit train / validation split)
# ------------------------------------------------------------------
X_train, y_train = process_data("train")
X_validation, y_validation = process_data("validation")

X_train, X_eval, y_train, y_eval = train_test_split(X_train, y_train, test_size=0.3, random_state=42)
# ------------------------------------------------------------------
# XGBoost parameters
# ------------------------------------------------------------------
params = {
    # --- Global Configuration ---
    # "verbosity": 1,            # 0 (silent), 1 (warning), 2 (info), 3 (debug)
    # "nthread": 4,           # int >= 1 or None

    # --- General Parameters ---
    # "booster": "gbtree",       # "gbtree", "gblinear", "dart"
    "device": "cuda",           # "cpu", "cuda", "cuda:<ordinal>", "gpu", "gpu:<ordinal>"
    "eta": 0.01,                # range: [0,1]
    # "gamma": 0.1,                # range: [0,∞)
    "max_depth": 16,            # int >= 0
    # # "min_child_weight": 1.5,     # float >= 0
    # # "max_delta_step": 1,       # float >= 0
    # "subsample": 0.8,          # range: (0,1]
    # "sampling_method": "gradient_based",  # "uniform", "gradient_based"
    # "colsample_bytree": 0.8,   # range: (0,1]
    # "colsample_bylevel": 0.8,  # range: (0,1]
    # "colsample_bynode": 0.8,   # range: (0,1]
    # "lambda": 9,             # range: [0,∞)
    # "alpha": 3,              # range: [0,∞)
    # "tree_method": "auto",     # "auto", "exact", "approx", "hist", "gpu_hist"
    # "grow_policy": "depthwise",# "depthwise", "lossguide"
    # "max_leaves": 0,           # int >= 0
    # # "max_bin": 128,            # int >= 2
    # # "num_parallel_tree": 2,    # int >= 1

    # "objective": "reg:squarederror",  # see below for full list
    # "eval_metric": "rmse",        # list[str] or str
    # "seed": 0,                  # int
    # # "multi_strategy": "multi_output_tree",
}

NUM_ROUNDS = 1000

models = {}
validation_preds = []
train_r2_scores = []
eval_r2_scores = []
eval_rmse_scores = []

# ------------------------------------------------------------------
# Train one model per target
# ------------------------------------------------------------------
for target in TARGETS:
    logger.info(f"Training target: {target}")

    dtrain = xgb.DMatrix(X_train, label=y_train[target])
    deval = xgb.DMatrix(X_eval, label=y_eval[target])
    dvalid = xgb.DMatrix(X_validation)

    evals = [(dtrain, "train"), (deval, "eval")]

    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=NUM_ROUNDS,
        evals=evals,
        early_stopping_rounds=50,
        verbose_eval=100,
    )

    models[target] = model

    # -------------------------
    # Metrics
    # -------------------------
    train_pred = model.predict(dtrain)
    eval_pred = model.predict(deval)
    valid_pred = model.predict(dvalid)

    train_r2 = r2_score(y_train[target], train_pred)
    eval_r2 = r2_score(y_eval[target], eval_pred)
    eval_pred_rmse = root_mean_squared_error(
        y_eval[target], eval_pred
    )

    train_r2_scores.append(train_r2)
    eval_rmse_scores.append(eval_pred_rmse)
    eval_r2_scores.append(eval_r2)
    logger.info(
        f"Target: {target} | "
        f"Train R2: {train_r2:.4f} | "
        f"Eval RMSE: {eval_pred_rmse:.4f} | "
        f"Eval R2: {eval_r2:.4f}"
    )

    validation_preds.append(valid_pred)

logger.info(f"Mean Train R2: {np.mean(train_r2_scores):.4f}")
logger.info(f"Mean Train R2: {np.mean(eval_r2_scores):.4f}")
logger.info(f"Mean Validation RMSE: {np.mean(eval_rmse_scores):.4f}")

# ------------------------------------------------------------------
# Build submission
# ------------------------------------------------------------------
submission_names = [
    "Total Alkalinity",
    "Electrical Conductance",
    "Dissolved Reactive Phosphorus",
]

submission_templates = pd.read_csv("data/submission_template.csv")
validation_df = pd.DataFrame(
    {col: pred for col, pred in zip(submission_names, validation_preds)}
)

submission_templates[submission_names] = validation_df

submission_path = Path("data/submission/submission_xgboost.csv")
submission_path.parent.mkdir(parents=True, exist_ok=True)
submission_templates.to_csv(submission_path, index=False)
