from __future__ import annotations

from typing import Literal, Sequence

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
)


def get_feature_columns(
    X: pd.DataFrame,
    exclude_columns: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    """Identify numerical and categorical features."""

    X = X.drop(
        columns=list(exclude_columns),
        errors="ignore",
    )

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    return numerical_columns, categorical_columns


def build_numerical_pipeline(
    impute_strategy: str = "median",
    scaler: Literal[
        "standard", "minmax", "robust", "none"
    ] = "standard",
) -> Pipeline:
    """Construct the numerical preprocessing pipeline."""

    scalers = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "none": "passthrough",
    }

    if scaler not in scalers:
        raise ValueError(f"Unsupported scaler: {scaler}")

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy=impute_strategy),
            ),
            ("scaler", scalers[scaler]),
        ]
    )


def build_categorical_pipeline(
    encoding: Literal[
        "onehot", "ordinal"
    ] = "onehot",
    impute_strategy: str = "most_frequent",
    sparse_output: bool = False,
) -> Pipeline:
    """Construct the categorical preprocessing pipeline."""

    if encoding == "onehot":
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=sparse_output,
        )

    elif encoding == "ordinal":
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )

    else:
        raise ValueError(
            f"Unsupported encoding: {encoding}"
        )

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy=impute_strategy),
            ),
            ("encoder", encoder),
        ]
    )


def auto_preprocess(
    X: pd.DataFrame,
    exclude_columns: Sequence[str] = (
        "id",
        "exam_score",
    ),
    encoding: Literal[
        "onehot", "ordinal"
    ] = "onehot",
    scaler: Literal[
        "standard", "minmax", "robust", "none"
    ] = "standard",
    numerical_impute: str = "median",
    categorical_impute: str = "most_frequent",
    sparse_output: bool = False,
) -> ColumnTransformer:
    """Automatically construct a preprocessing transformer."""

    numerical_columns, categorical_columns = (
        get_feature_columns(
            X,
            exclude_columns=exclude_columns,
        )
    )

    numerical_pipeline = build_numerical_pipeline(
        impute_strategy=numerical_impute,
        scaler=scaler,
    )

    categorical_pipeline = build_categorical_pipeline(
        encoding=encoding,
        impute_strategy=categorical_impute,
        sparse_output=sparse_output,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor
