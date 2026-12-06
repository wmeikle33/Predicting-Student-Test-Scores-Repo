import pytest

from sklearn.datasets import make_regression
from sklearn.preprocessing import StandardScaler

from test_scores.benchmark import (
    build_benchmark_models,
    run_benchmark,
    get_best_model,
    save_benchmark_results,
)


@pytest.fixture
def regression_data():
    return make_regression(
        n_samples=100,
        n_features=5,
        noise=10,
        random_state=42,
    )


def test_build_benchmark_models():

    models = build_benchmark_models(
        preprocessor=StandardScaler(),
        model_names=["linear", "ridge"],
    )

    assert len(models) == 2
    assert "linear" in models
    assert "ridge" in models


def test_independent_preprocessors():

    models = build_benchmark_models(
        preprocessor=StandardScaler(),
        model_names=["linear", "ridge"],
    )

    assert (
        models["linear"].named_steps["preprocessor"]
        is not
        models["ridge"].named_steps["preprocessor"]
    )


def test_run_benchmark(regression_data):

    X, y = regression_data

    results = run_benchmark(
        X=X,
        y=y,
        preprocessor=StandardScaler(),
        model_names=["linear", "ridge"],
        n_splits=3,
        n_jobs=1,
    )

    assert len(results) == 2
    assert "rmse_mean" in results.columns
    assert "r2_mean" in results.columns
    assert "rank" in results.columns

    assert results["rmse_mean"].is_monotonic_increasing


def test_get_best_model(regression_data):

    X, y = regression_data

    results = run_benchmark(
        X=X,
        y=y,
        preprocessor=StandardScaler(),
        model_names=["linear", "ridge"],
        n_splits=3,
        n_jobs=1,
    )

    best = get_best_model(results)

    assert best["rmse_mean"] == results["rmse_mean"].min()


def test_save_benchmark_results(
    regression_data,
    tmp_path,
):

    X, y = regression_data

    results = run_benchmark(
        X=X,
        y=y,
        preprocessor=StandardScaler(),
        model_names=["linear"],
        n_splits=3,
        n_jobs=1,
    )

    paths = save_benchmark_results(
        results,
        output_dir=tmp_path,
    )

    assert paths["results"].exists()
    assert paths["best_model"].exists()
