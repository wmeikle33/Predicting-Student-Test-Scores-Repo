from test_scores.model import build_pipeline
from test_scores.model_registry import list_models


def build_benchmark_models(
    preprocessor,
    model_names=None,
    model_params=None,
):
    """Construct independent pipelines for benchmarking."""

    if model_names is None:
        model_names = list_models()

    model_params = model_params or {}

    return {
        name: build_pipeline(
            model_name=name,
            preprocessor=preprocessor,
            **model_params.get(name, {}),
        )
        for name in model_names
    }
