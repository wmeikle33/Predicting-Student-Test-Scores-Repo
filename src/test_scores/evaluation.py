import numpy as np

from sklearn.model_selection import KFold, cross_validate

def evaluate_model(model, X, y, n_splits=5):
    cv = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    }
