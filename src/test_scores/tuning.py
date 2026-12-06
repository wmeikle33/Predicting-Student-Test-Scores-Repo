from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Any

import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    KFold,
)
from sklearn.pipeline import Pipeline


PARAM_GRIDS = {
    "linreg": {
        "model__fit_intercept": [True, False],
    },

    "ridge": {
        "model__alpha": [0.01, 0.1, 1, 10, 100],
        "model__fit_intercept": [True, False],
    },

    "lasso": {
        "model__alpha": [0.001, 0.01, 0.1, 1, 10],
        "model__max_iter": [10000],
    },

    "elasticnet": {
        "model__alpha": [0.001, 0.01, 0.1, 1],
        "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        "model__max_iter": [10000],
    },

    "rf": {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.5, 1.0],
    },

    "extra_trees": {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },

    "histgb": {
        "model__max_iter": [100, 200, 300],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [None, 3, 5, 7],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__l2_regularization": [0, 0.1, 1, 10],
    },

    "xgb": {
        "model__n_estimators": [100, 300, 500, 800],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.6, 0.8, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 3, 5, 10],
        "model__reg_alpha": [0, 0.01, 0.1, 1],
        "model__reg_lambda": [0.1, 1, 5, 10],
    },

    "lgbm": {
        "model__n_estimators": [100, 300, 500, 800],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__num_leaves": [15, 31, 63, 127],
        "model__max_depth": [-1, 5, 10],
        "model__min_child_samples": [10, 20, 50, 100],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__reg_alpha": [0, 0.1, 1],
        "model__reg_lambda": [0, 0.1, 1, 10],
    },

    "catboost": {
        "model__iterations": [200, 500, 800, 1000],
        "model__depth": [4, 6, 8, 10],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__l2_leaf_reg": [1, 3, 5, 10],
        "model__random_strength": [0, 0.5, 1, 2],
    },
}


def get_param_grid(
    model_name: str,
) -> dict[str, Any]:
    """Return the hyperparameter grid for a model."""

    model_name = model_name.lower()

    if model_name not in PARAM_GRIDS:
        raise ValueError(
            f"No parameter grid defined for {model_name}. "
            f"Supported models: {list(PARAM_GRIDS)}"
        )

    return PARAM_GRIDS[model_name].copy()


def tune_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    search_type: Literal["grid", "random"] = "random",
    param_grid: dict[str, Any] | None = None,
    n_iter: int = 30,
    cv: int = 5,
    scoring: str = "neg_root_mean_squared_error",
    random_state: int = 42,
    n_jobs: int = -1,
    verbose: int = 1,
) -> GridSearchCV | RandomizedSearchCV:
    """Optimize a model using cross-validation."""

    if param_grid is None:
        param_grid = get_param_grid(model_name)

    cv_strategy = KFold(
        n_splits=cv,
        shuffle=True,
        random_state=random_state,
    )

    common_params = {
        "estimator": pipeline,
        "cv": cv_strategy,
        "scoring": scoring,
        "n_jobs": n_jobs,
        "verbose": verbose,
        "refit": True,
        "return_train_score": True,
        "error_score": "raise",
    }

    if search_type == "grid":
        search = GridSearchCV(
            param_grid=param_grid,
            **common_params,
        )

    elif search_type == "random":
        search = RandomizedSearchCV(
            param_distributions=param_grid,
            n_iter=n_iter,
            random_state=random_state,
            **common_params,
        )

    else:
        raise ValueError(
            f"Unsupported search type: {search_type}"
        )

    search.fit(X, y)

    return search


def get_tuning_results(
    search: GridSearchCV | RandomizedSearchCV,
) -> pd.DataFrame:
    """Convert cross-validation results to a DataFrame."""

    results = pd.DataFrame(search.cv_results_)

    return results.sort_values(
        "rank_test_score"
    ).reset_index(drop=True)


def save_tuning_results(
    search: GridSearchCV | RandomizedSearchCV,
    model_name: str,
    output_dir: str | Path = "reports/tuning",
) -> None:
    """Save optimization results and best parameters."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = get_tuning_results(search)

    results.to_csv(
        output_dir / f"{model_name}_cv_results.csv",
        index=False,
    )

    summary = {
        "model": model_name,
        "scoring": search.scoring,
        "best_score": float(search.best_score_),
        "best_params": search.best_params_,
        "best_index": int(search.best_index_),
        "n_splits": int(search.n_splits_),
    }

    if search.scoring == "neg_root_mean_squared_error":
        summary["best_rmse"] = -float(search.best_score_)

    with open(
        output_dir / f"{model_name}_best_params.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            default=str,
        )


def print_tuning_summary(
    search: GridSearchCV | RandomizedSearchCV,
) -> None:
    """Display the best optimization results."""

    print("\nHyperparameter Tuning Results")
    print("-" * 40)

    if search.scoring == "neg_root_mean_squared_error":
        print(f"Best CV RMSE: {-search.best_score_:.4f}")
    else:
        print(f"Best CV score: {search.best_score_:.4f}")

    print("\nBest parameters:")

    for parameter, value in search.best_params_.items():
        print(f"  {parameter}: {value}")
