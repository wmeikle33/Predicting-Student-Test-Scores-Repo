from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from test_scores.model_registry import get_model


def build_pipeline(
    model_name: str,
    preprocessor,
    **model_params: Any,
) -> Pipeline:
    """Construct a preprocessing and regression pipeline."""

    model = get_model(
        model_name,
        **model_params,
    )

    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", model),
    ])


def save_model(
    model,
    output_path: str | Path,
) -> Path:
    """Serialize a trained model or pipeline."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(model, output_path)

    return output_path


def load_model(
    model_path: str | Path,
):
    """Load a previously serialized model."""

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    return joblib.load(model_path)


def get_model_params(model) -> dict[str, Any]:
    """Retrieve the parameters of a model or pipeline."""

    return model.get_params(deep=True)
