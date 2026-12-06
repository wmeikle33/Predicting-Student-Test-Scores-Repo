from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


MODEL_REGISTRY: dict[str, type[BaseEstimator]] = {
    "dummy": DummyRegressor,
    "linear": LinearRegression,
    "ridge": Ridge,
    "lasso": Lasso,
    "elasticnet": ElasticNet,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "extra_trees": ExtraTreesRegressor,
    "xgb": XGBRegressor,
    "lgbm": LGBMRegressor,
    "catboost": CatBoostRegressor,
}


DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "dummy": {
        "strategy": "mean",
    },
    "linear": {},
    "ridge": {
        "alpha": 1.0,
    },
    "lasso": {
        "alpha": 0.01,
        "max_iter": 5000,
    },
    "elasticnet": {
        "alpha": 0.01,
        "l1_ratio": 0.5,
        "max_iter": 5000,
    },
    "random_forest": {
        "n_estimators": 200,
        "random_state": 42,
        "n_jobs": 1,
    },
    "gradient_boosting": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "random_state": 42,
    },
    "hist_gradient_boosting": {
        "max_iter": 200,
        "learning_rate": 0.05,
        "random_state": 42,
    },
    "extra_trees": {
        "n_estimators": 200,
        "random_state": 42,
        "n_jobs": 1,
    },
    "xgb": {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": 1,
    },
    "lgbm": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "random_state": 42,
        "verbosity": -1,
        "n_jobs": 1,
    },
    "catboost": {
        "iterations": 500,
        "learning_rate": 0.05,
        "depth": 6,
        "random_seed": 42,
        "verbose": False,
        "thread_count": 1,
        "allow_writing_files": False,
    },
}


def list_models() -> list[str]:
    """Return the names of all registered models."""

    return sorted(MODEL_REGISTRY.keys())


def get_default_params(name: str) -> dict[str, Any]:
    """Return a copy of a model's default parameters."""

    name = name.strip().lower()

    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available models: {', '.join(list_models())}"
        )

    return DEFAULT_PARAMS.get(name, {}).copy()


def get_model(
    name: str,
    **kwargs: Any,
) -> BaseEstimator:
    """Initialize a registered model with optional parameters."""

    name = name.strip().lower()

    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available models: {', '.join(list_models())}"
        )

    params = get_default_params(name)
    params.update(kwargs)

    model_class = MODEL_REGISTRY[name]

    return model_class(**params)


def get_all_models() -> dict[str, BaseEstimator]:
    """Initialize all registered models."""

    return {
        name: get_model(name)
        for name in list_models()
    }


def register_model(
    name: str,
    model_class: type[BaseEstimator],
    default_params: dict[str, Any] | None = None,
) -> None:
    """Register an additional model."""

    name = name.strip().lower()

    if not name:
        raise ValueError("Model name cannot be empty.")

    if name in MODEL_REGISTRY:
        raise ValueError(
            f"Model '{name}' is already registered."
        )

    MODEL_REGISTRY[name] = model_class
    DEFAULT_PARAMS[name] = dict(default_params or {})
