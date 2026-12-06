import numpy as np
import pandas as pd

from test_scores.preprocessing import auto_preprocess


def test_preprocessing():
    X = pd.DataFrame({
        "study_hours": [2.0, 4.0, np.nan],
        "sleep_hours": [7.0, 8.0, 6.0],
        "study_method": ["online", "group", "online"],
    })

    preprocessor = auto_preprocess(X)

    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] == 4
    assert not np.isnan(transformed).any()


def test_unseen_categories():
    X_train = pd.DataFrame({
        "study_hours": [2.0, 4.0],
        "study_method": ["online", "group"],
    })

    X_test = pd.DataFrame({
        "study_hours": [3.0],
        "study_method": ["self_study"],
    })

    preprocessor = auto_preprocess(X_train)

    preprocessor.fit(X_train)

    transformed = preprocessor.transform(X_test)

    assert transformed.shape == (1, 3)


def test_excluded_columns():
    X = pd.DataFrame({
        "id": [1, 2],
        "study_hours": [2.0, 4.0],
        "exam_score": [70, 90],
    })

    preprocessor = auto_preprocess(X)
    preprocessor.fit(X)

    assert (
        preprocessor.get_feature_names_out().tolist()
        == ["study_hours"]
    )
