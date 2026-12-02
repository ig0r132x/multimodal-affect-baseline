"""The experiment loops behind E1 to E3 and E5.

All of them share one rule: the fold iterator comes from the versioned actor
table, so no person is ever in both the training and the test data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from mab.data.splits import iter_folds
from mab.evaluation import metrics
from mab.evaluation.stats import bootstrap_over_actors, cohen_kappa
from mab.models.fusion import EarlyFusion, LateFusion
from mab.models.unimodal import build_model


def make_blocks(table: pd.DataFrame, columns: Mapping[str, Sequence[str]]) -> dict[str, np.ndarray]:
    """Split a feature table into one float matrix per modality."""
    return {m: table[list(cols)].to_numpy(dtype=float) for m, cols in columns.items()}


def filter_labels(table: pd.DataFrame, labels: Sequence[str]) -> pd.DataFrame:
    """Keep only the rows whose emotion is in ``labels`` (used for the shared six)."""
    return table[table["emotion"].isin(list(labels))].reset_index(drop=True)


def cross_validate(
    table: pd.DataFrame,
    columns: Mapping[str, Sequence[str]],
    folds: pd.DataFrame,
    *,
    models: Sequence[str],
    labels: Sequence[str],
    seed: int = 0,
    fusion: str | None = None,
    fusion_strategy: str = "mean",
) -> list[dict[str, Any]]:
    """Actor-independent cross-validation of one modality set.

    Args:
        table: feature table with ``actor`` and ``emotion`` columns.
        columns: feature columns per modality; one entry means a unimodal run.
        folds: actor-to-fold assignment.
        models: base classifiers to evaluate.
        labels: the label vocabulary, fixed so confusion matrices line up.
        fusion: ``None`` for unimodal, ``"early"`` or ``"late"`` otherwise.
        fusion_strategy: late-fusion combiner (``mean``, ``weighted``, ``stacking``).

    Returns:
        One row per model: per-fold scores plus the pooled score with a
        bootstrap interval over actors.
    """
    blocks = make_blocks(table, columns)
    y = table["emotion"].to_numpy()
    actors = table["actor"].to_numpy()
    modality_name = "+".join(columns)

    rows: list[dict[str, Any]] = []
    for model in models:
        predictions = np.empty(len(y), dtype=object)
        probabilities = np.zeros((len(y), len(labels)))
        fold_scores: list[float] = []

        for _fold, train, test in iter_folds(table, folds):
            estimator = _build(model, fusion, fusion_strategy, seed)
            train_blocks = {m: x[train] for m, x in blocks.items()}
            test_blocks = {m: x[test] for m, x in blocks.items()}

            if fusion is None:
                single = next(iter(columns))
                estimator.fit(train_blocks[single], y[train])
                predicted = estimator.predict(test_blocks[single])
                proba = estimator.predict_proba(test_blocks[single])
            else:
                estimator.fit(train_blocks, y[train])
                predicted = estimator.predict(test_blocks)
                proba = estimator.predict_proba(test_blocks)

            predictions[test] = predicted
            probabilities[np.ix_(test, _label_positions(estimator.classes_, labels))] = proba
            fold_scores.append(metrics.unweighted_average_recall(y[test], predicted))

        interval = bootstrap_over_actors(y, predictions, actors, seed=seed)
        rows.append(
            {
                "modality": modality_name,
                "fusion": fusion or "none",
                "fusion_strategy": fusion_strategy if fusion == "late" else "",
                "model": model,
                "n_folds": len(fold_scores),
                "uar_fold_mean": float(np.mean(fold_scores)),
                "uar_fold_std": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
                "fold_scores": ";".join(f"{s:.4f}" for s in fold_scores),
                **metrics.summary(y, predictions, probabilities, labels),
                **interval.as_dict("uar_"),
            }
        )
    return rows


def evaluate_cross_dataset(
    train_table: pd.DataFrame,
    test_table: pd.DataFrame,
    columns: Mapping[str, Sequence[str]],
    *,
    models: Sequence[str],
    labels: Sequence[str],
    seed: int = 0,
    fusion: str | None = None,
    fusion_strategy: str = "mean",
) -> list[dict[str, Any]]:
    """Train on one dataset and test on the other (E3), on the shared labels."""
    train_blocks = make_blocks(train_table, columns)
    test_blocks = make_blocks(test_table, columns)
    y_train = train_table["emotion"].to_numpy()
    y_test = test_table["emotion"].to_numpy()

    rows: list[dict[str, Any]] = []
    for model in models:
        estimator = _build(model, fusion, fusion_strategy, seed)
        if fusion is None:
            single = next(iter(columns))
            estimator.fit(train_blocks[single], y_train)
            predicted = estimator.predict(test_blocks[single])
            proba = estimator.predict_proba(test_blocks[single])
        else:
            estimator.fit(train_blocks, y_train)
            predicted = estimator.predict(test_blocks)
            proba = estimator.predict_proba(test_blocks)

        aligned = np.zeros((len(y_test), len(labels)))
        aligned[:, _label_positions(estimator.classes_, labels)] = proba
        interval = bootstrap_over_actors(
            y_test, predicted, test_table["actor"].to_numpy(), seed=seed
        )
        rows.append(
            {
                "modality": "+".join(columns),
                "fusion": fusion or "none",
                "model": model,
                "train_dataset": train_table["dataset"].iloc[0],
                "test_dataset": test_table["dataset"].iloc[0],
                **metrics.summary(y_test, predicted, aligned, labels),
                **interval.as_dict("uar_"),
            }
        )
    return rows


def agreement_with_humans(
    y_true: Sequence[str],
    model_predictions: Sequence[str],
    human_labels: Sequence[str],
    labels: Sequence[str],
) -> dict[str, float]:
    """Compare model-human agreement with human accuracy on the same clips (E5).

    Clips where the human raters did not reach a single majority label are
    dropped, so the comparison uses only the clips humans themselves agreed on.
    """
    y_true = np.asarray(y_true, dtype=object)
    model = np.asarray(model_predictions, dtype=object)
    human = pd.Series(human_labels, dtype="object")
    usable = human.notna().to_numpy()

    return {
        "n_rated_clips": float(usable.sum()),
        "kappa_model_vs_human": cohen_kappa(model[usable], human[usable].to_numpy(), labels),
        "kappa_human_vs_intended": cohen_kappa(human[usable].to_numpy(), y_true[usable], labels),
        "kappa_model_vs_intended": cohen_kappa(model[usable], y_true[usable], labels),
        "human_uar_vs_intended": metrics.unweighted_average_recall(
            y_true[usable], human[usable].to_numpy()
        ),
        "model_uar_vs_intended": metrics.unweighted_average_recall(y_true[usable], model[usable]),
    }


def _build(model: str, fusion: str | None, strategy: str, seed: int):  # noqa: ANN202
    match fusion:
        case None:
            return build_model(model, seed=seed)
        case "early":
            return EarlyFusion(model=model, seed=seed)
        case "late":
            return LateFusion(model=model, strategy=strategy, seed=seed)
        case _:
            raise ValueError(f"unknown fusion {fusion!r}; expected None, 'early' or 'late'")


def _label_positions(classes: Sequence[str], labels: Sequence[str]) -> list[int]:
    """Map an estimator's class order onto the fixed label order."""
    order = {label: i for i, label in enumerate(labels)}
    missing = [c for c in classes if c not in order]
    if missing:
        raise ValueError(f"estimator predicted labels outside the vocabulary: {missing}")
    return [order[c] for c in classes]
