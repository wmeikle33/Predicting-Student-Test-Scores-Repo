from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sklearn.model_selection import KFold, cross_validate


SCORING = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    """Calculate standard regression evaluation metrics."""

    mse = mean_squared_error(y_true, y_pred)

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_model(model, X_test, y_test) -> dict[str, float]:
    """Evaluate a fitted model on a held-out dataset."""

    y_pred = model.predict(X_test)

    return calculate_metrics(y_test, y_pred)


def cross_validate_model(
    model,
    X,
    y,
    n_splits: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> dict[str, float]:
    """Evaluate a model using K-fold cross-validation."""

    cv = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    scores = cross_validate(
        estimator=model,
        X=X,
        y=y,
        cv=cv,
        scoring=SCORING,
        n_jobs=n_jobs,
        return_train_score=False,
        error_score="raise",
    )

    results = {}

    for metric, scorer in SCORING.items():
        values = scores[f"test_{metric}"]

        if scorer.startswith("neg_"):
            values = -values

        results[f"{metric}_mean"] = float(np.mean(values))
        results[f"{metric}_std"] = float(np.std(values))

    results["fit_time_mean"] = float(
        np.mean(scores["fit_time"])
    )

    results["score_time_mean"] = float(
        np.mean(scores["score_time"])
    )

    return results


def compare_models(
    models: dict,
    X,
    y,
    n_splits: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Compare multiple regression models using cross-validation."""

    if not models:
        raise ValueError("At least one model must be provided.")

    results = []

    for name, model in models.items():
        metrics = cross_validate_model(
            model=model,
            X=X,
            y=y,
            n_splits=n_splits,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        results.append({
            "model": name,
            **metrics,
        })

    return (
        pd.DataFrame(results)
        .sort_values("rmse_mean")
        .reset_index(drop=True)
    )


def calculate_residuals(y_true, y_pred) -> pd.DataFrame:
    """Calculate prediction errors for residual analysis."""

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Actual and predicted values must have equal lengths."
        )

    residuals = y_true - y_pred

    return pd.DataFrame({
        "actual": y_true,
        "predicted": y_pred,
        "residual": residuals,
        "absolute_error": np.abs(residuals),
        "squared_error": residuals ** 2,
    })


def save_metrics(
    metrics: dict,
    output_path: str | Path,
) -> Path:
    """Save evaluation metrics to a JSON file."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    return output_path


def save_results(
    results: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save evaluation results to a CSV file."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(output_path, index=False)

    return output_path
