# Predicting Student Test Scores

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Regression-green)
![LightGBM](https://img.shields.io/badge/LightGBM-Regression-green)
![CatBoost](https://img.shields.io/badge/CatBoost-Regression-yellow)
![Code Style](https://img.shields.io/badge/code%20style-black-black)

## Overview

This project implements an end-to-end machine learning
pipeline for predicting student examination scores based
on academic, demographic, and behavioral characteristics.

The project compares traditional statistical regression
models with tree-based ensemble and gradient boosting
algorithms to identify approaches that minimize
prediction error.

The repository emphasizes modular architecture,
reproducibility, automated preprocessing, hyperparameter
optimization, and systematic model evaluation.

## Objectives

- Predict student examination scores using supervised
  machine learning.
- Compare linear and nonlinear regression algorithms.
- Investigate relationships between student characteristics
  and academic performance.
- Optimize model performance through hyperparameter tuning.
- Develop a reproducible training and inference pipeline.
- Prevent data leakage through integrated preprocessing.

## Dataset

The dataset originates from a Kaggle student test score
prediction competition.

The target variable is `exam_score`, representing the
student's examination score.

### Example Features

| Feature | Description |
|---|---|
| `age` | Student age |
| `gender` | Student gender |
| `course` | Academic course |
| `study_hours` | Time spent studying |
| `class_attendance` | Class attendance |
| `sleep_hours` | Average sleeping hours |
| `sleep_quality` | Reported sleep quality |
| `study_method` | Student's study method |
| `exam_score` | Target variable |

The task is formulated as a supervised regression problem.

## Key Features

- Automated numerical and categorical preprocessing
- Missing-value imputation
- One-hot and ordinal encoding
- Model-specific feature scaling
- Multiple regression algorithms
- K-fold cross-validation
- Grid search and randomized search
- Model serialization
- Command-line training and inference
- Automated unit testing

## Machine Learning Pipeline

```mermaid
flowchart TD
    A[Kaggle Dataset] --> B[Data Loading]
    B --> C[Data Validation]
    C --> D[Train and Validation Split]
    D --> E[Preprocessing]

    E --> F[Numerical Features]
    E --> G[Categorical Features]

    F --> H[Imputation and Scaling]
    G --> I[Imputation and Encoding]

    H --> J[Feature Matrix]
    I --> J

    J --> K[Model Training]
    K --> L[Hyperparameter Optimization]
    L --> M[Cross-Validation]
    M --> N[Model Selection]

    N --> O[Validation Evaluation]
    O --> P[Model Serialization]
    P --> Q[Prediction]
    Q --> R[Kaggle Submission]
```

## Repository Structure

```text
Predicting-Student-Test-Scores-Repo/
├── .github/
│   └── workflows/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── reports/
│   ├── figures/
│   └── tuning/
├── scripts/
├── src/
│   └── test_scores/
│       ├── __init__.py
│       ├── data.py
│       ├── preprocessing.py
│       ├── features.py
│       ├── model.py
│       ├── train.py
│       ├── predict.py
│       ├── evaluate.py
│       ├── tuning.py
│       └── utils.py
├── tests/
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/wmeikle33/Predicting-Student-Test-Scores-Repo.git

cd Predicting-Student-Test-Scores-Repo
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -e .
```

To install optional development and machine learning
dependencies:

```bash
pip install -e ".[data,boosting,tuning,analysis,dev]"
```

## Quickstart

###   . Download the dataset

The repository provides an automated script for downloading
the competition dataset from Kaggle.

Configure your Kaggle API credentials before running:

```bash
python scripts/download_data.py
```

The downloaded dataset should be organized as follows:

```text
data/
└── raw/
    ├── train.csv
    ├── test.csv
    └── sample_submission.csv
```

### 2. Train a baseline model

```bash
test-scores-train \
    --csv data/raw/train.csv \
    --label exam_score \
    --model linreg
```

### 3. Train an XGBoost model

```bash
test-scores-train \
    --csv data/raw/train.csv \
    --label exam_score \
    --model xgb
```

### 4. Perform hyperparameter optimization

```bash
test-scores-train \
    --csv data/raw/train.csv \
    --label exam_score \
    --model xgb \
    --tune \
    --search-type random \
    --n-iter 50 \
    --cv 5
```

### 5. Train a LightGBM model

```bash
test-scores-train \
    --csv data/raw/train.csv \
    --label exam_score \
    --model lgbm \
    --tune \
    --n-iter 30
```

### 6. Generate predictions

```bash
test-scores-predict \
    --csv data/raw/test.csv \
    --model-path models/xgb.joblib \
    --output submission.csv
```

## Data Preprocessing

The preprocessing module automatically identifies numerical
and categorical features and constructs a reusable
scikit-learn ColumnTransformer.

### Numerical Features

- Median or mean imputation
- Standard scaling
- Min-max scaling
- Robust scaling
- Optional scaling for tree-based models

### Categorical Features

- Most-frequent imputation
- One-hot encoding
- Ordinal encoding
- Handling of previously unseen categories

Preprocessing is integrated into the model pipeline to
ensure that transformations are fitted exclusively on
training data.

This approach maintains consistency between training,
validation, and inference while preventing data leakage.

## Supported Models

| Model | Identifier | Category |
|---|---|---|
| Linear Regression | `linreg` | Linear |
| Ridge Regression | `ridge` | Regularized Linear |
| Lasso Regression | `lasso` | Regularized Linear |
| Elastic Net | `elasticnet` | Regularized Linear |
| Random Forest | `rf` | Bagging |
| Extra Trees | `extra_trees` | Ensemble |
| HistGradientBoosting | `histgb` | Gradient Boosting |
| XGBoost | `xgb` | Gradient Boosting |
| LightGBM | `lgbm` | Gradient Boosting |
| CatBoost | `catboost` | Gradient Boosting |

## Hyperparameter Optimization

The tuning module supports two optimization strategies:

- GridSearchCV
- RandomizedSearchCV

Model-specific parameter search spaces are defined in
`src/test_scores/tuning.py`.

Hyperparameter configurations are evaluated using
K-fold cross-validation, with root mean squared error
(RMSE) as the primary optimization metric.

Optimization results are exported to:

```text
reports/tuning/
├── xgb_best_params.json
├── xgb_cv_results.csv
├── lgbm_best_params.json
└── lgbm_cv_results.csv
```

## Evaluation Metrics

Model performance is evaluated using the following
regression metrics.

### Mean Absolute Error (MAE)

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

### Root Mean Squared Error (RMSE)

$$
RMSE = \sqrt{
\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}
$$

### Coefficient of Determination (R²)

$$
R^2 = 1 -
\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

RMSE is the primary model selection metric, while MAE
and R² provide complementary measures of predictive
performance.

## Model Performance

The following table summarizes the available baseline
model results.

| Model | RMSE ↓ |
|---|---:|
| Linear Regression | 8.8881 |
| Ridge Regression | Pending |
| Lasso Regression | Pending |
| Elastic Net | Pending |
| Random Forest | Pending |
| Extra Trees | Pending |
| HistGradientBoosting | Pending |
| XGBoost | **8.7651** |
| LightGBM | Pending |
| CatBoost | Pending |

Lower RMSE and MAE values indicate better predictive
performance, while higher R² values are preferable.

Additional experiments will investigate whether
hyperparameter optimization, feature engineering,
and ensemble methods improve predictive accuracy.

## Evaluation Methodology

The evaluation methodology consists of:

1. Separating the training and holdout validation datasets.
2. Constructing a preprocessing and regression pipeline.
3. Performing K-fold cross-validation on training data.
4. Selecting hyperparameters based on cross-validation RMSE.
5. Refitting the selected pipeline on the training dataset.
6. Evaluating the final pipeline on the holdout dataset.
7. Saving the trained pipeline for inference.

All fitted preprocessing transformations are contained
within the scikit-learn pipeline.

## Model Serialization

Trained models and their preprocessing pipelines can
be serialized using Joblib.

```python
import joblib

joblib.dump(pipeline, "models/model.joblib")
```

A saved pipeline can subsequently be loaded for
inference without manually repeating preprocessing.

```python
import joblib
import pandas as pd

pipeline = joblib.load("models/model.joblib")

test_data = pd.read_csv("data/raw/test.csv")

predictions = pipeline.predict(test_data)
```

## Testing

Run the automated test suite using pytest.

```bash
pytest -v
```

Run tests with coverage reporting:

```bash
pytest --cov=test_scores --cov-report=term-missing
```

## Code Quality

Check code quality using Ruff:

```bash
ruff check .
```

Format the code using Black:

```bash
black .
```

Install pre-commit hooks:

```bash
pre-commit install
```

Run all pre-commit checks:

```bash
pre-commit run --all-files
```

## Technologies

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| pandas | Data manipulation |
| NumPy | Numerical computation |
| scikit-learn | Machine learning and preprocessing |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| CatBoost | Gradient boosting |
| Joblib | Model serialization |
| Matplotlib | Data visualization |
| SHAP | Model explainability |
| pytest | Automated testing |
| Ruff | Static code analysis |
| Black | Code formatting |
| GitHub Actions | Continuous integration |

## Future Improvements

- [ ] Complete model benchmarking
- [ ] Expand feature engineering
- [ ] Implement Optuna optimization
- [ ] Add SHAP model explainability
- [ ] Add residual analysis
- [ ] Implement ensemble and stacking models
- [ ] Add automated experiment tracking
- [ ] Evaluate prediction errors across student subgroups
- [ ] Expand unit and integration testing
- [ ] Add Docker support

## Author

William Meikle

GitHub: [wmeikle33](https://github.com/wmeikle33)
