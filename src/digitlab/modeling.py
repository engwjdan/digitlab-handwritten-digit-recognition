"""Dataset access and reproducible model benchmarking for DigitLab."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score


@dataclass
class BenchmarkResult:
    """Results from the model comparison and untouched holdout evaluation."""

    comparison: pd.DataFrame
    best_model_name: str
    best_model: Any
    X_test: np.ndarray
    y_test: np.ndarray
    y_pred: np.ndarray


def load_digits_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return flat features, labels, and 8x8 image arrays from sklearn."""
    dataset = load_digits()
    return (
        dataset.data.astype(np.float32),
        dataset.target.astype(np.int64),
        dataset.images.astype(np.float32),
    )


def build_models(random_state: int = 42) -> dict[str, Any]:
    """Construct comparable estimators; scaling is kept inside each pipeline."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=2500, random_state=random_state)),
            ]
        ),
        "RBF Support Vector Machine": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        estimator=SVC(C=4.0, kernel="rbf", random_state=random_state),
                        method="sigmoid",
                        cv=3,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def benchmark_models(
    test_size: float = 0.20,
    cv_folds: int = 5,
    random_state: int = 42,
) -> BenchmarkResult:
    """Compare models using CV on the training split and reserve a final holdout.

    The selected model is chosen by mean cross-validation accuracy on the
    training split. The holdout split is not used for model selection.
    """
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.05 and 0.5")
    if cv_folds < 2:
        raise ValueError("cv_folds must be at least 2")

    X, y, _ = load_digits_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    cross_validator = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_state,
    )

    rows: list[dict[str, float | str]] = []
    fitted_models: dict[str, Any] = {}
    for name, estimator in build_models(random_state).items():
        cv_scores = cross_val_score(
            estimator,
            X_train,
            y_train,
            cv=cross_validator,
            scoring="accuracy",
            n_jobs=1,
        )
        estimator.fit(X_train, y_train)
        predictions = estimator.predict(X_test)
        fitted_models[name] = estimator
        rows.append(
            {
                "model": name,
                "cv_accuracy_mean": float(cv_scores.mean()),
                "cv_accuracy_std": float(cv_scores.std()),
                "holdout_accuracy": float(accuracy_score(y_test, predictions)),
                "holdout_macro_f1": float(f1_score(y_test, predictions, average="macro")),
            }
        )

    comparison = pd.DataFrame(rows).sort_values(
        "cv_accuracy_mean", ascending=False, ignore_index=True
    )
    best_name = str(comparison.iloc[0]["model"])
    best_model = fitted_models[best_name]
    y_pred = best_model.predict(X_test)

    return BenchmarkResult(
        comparison=comparison,
        best_model_name=best_name,
        best_model=best_model,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred,
    )
