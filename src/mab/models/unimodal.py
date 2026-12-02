"""The four classifiers, from trivial to small neural network.

Each is a scikit-learn pipeline, so standardisation and imputation are fitted on
the training fold only and never see the held-out actors.
"""

from __future__ import annotations

from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ("majority", "logreg", "gbdt", "mlp")


def build_model(name: str, *, seed: int = 0, **overrides: Any) -> Pipeline:
    """Build one of the four baseline classifiers by name.

    Args:
        name: ``majority``, ``logreg``, ``gbdt`` or ``mlp``.
        seed: random seed, fixed per run so results are reproducible.
        overrides: passed through to the final estimator.
    """
    match name:
        case "majority":
            return _pipeline(DummyClassifier(strategy="most_frequent", **overrides), scale=False)
        case "logreg":
            return _pipeline(
                LogisticRegression(
                    C=overrides.pop("C", 1.0),
                    max_iter=overrides.pop("max_iter", 2000),
                    class_weight=overrides.pop("class_weight", "balanced"),
                    random_state=seed,
                    **overrides,
                )
            )
        case "gbdt":
            return _pipeline(
                HistGradientBoostingClassifier(
                    learning_rate=overrides.pop("learning_rate", 0.1),
                    max_iter=overrides.pop("max_iter", 300),
                    early_stopping=overrides.pop("early_stopping", True),
                    random_state=seed,
                    **overrides,
                ),
                scale=False,
                impute=False,  # HistGradientBoosting handles NaN natively.
            )
        case "mlp":
            return _pipeline(
                MLPClassifier(
                    hidden_layer_sizes=overrides.pop("hidden_layer_sizes", (128,)),
                    alpha=overrides.pop("alpha", 1e-3),
                    max_iter=overrides.pop("max_iter", 600),
                    early_stopping=overrides.pop("early_stopping", True),
                    random_state=seed,
                    **overrides,
                )
            )
        case _:
            raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")


def _pipeline(estimator: Any, *, scale: bool = True, impute: bool = True) -> Pipeline:
    steps: list[tuple[str, Any]] = []
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", estimator))
    return Pipeline(steps)
