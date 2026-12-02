"""Wiring between a config file and the experiment it describes.

E1, E2, E3 and E5 are implemented. E4 (robustness) and E6 (efficiency) need a
second extraction pass over the raw clips and are the next milestones; their
building blocks already live in :mod:`mab.evaluation.robustness` and
:mod:`mab.evaluation.efficiency`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from mab.config import Config
from mab.data.labels import label_set
from mab.data.splits import load_folds
from mab.experiments import (
    agreement_with_humans,
    cross_validate,
    evaluate_cross_dataset,
    filter_labels,
)
from mab.features.cache import load as load_features
from mab.runlog import write_run


def dispatch(experiment: str, cfg: Config) -> Path:
    """Run the named experiment and return the path of its run log."""
    handlers = {
        "e1_unimodal": run_e1_unimodal,
        "e2_fusion": run_e2_fusion,
        "e3_cross_dataset": run_e3_cross_dataset,
        "e5_human_agreement": run_e5_human_agreement,
    }
    if experiment in ("e4_robustness", "e6_efficiency"):
        raise NotImplementedError(
            f"{experiment} is not implemented yet; see the milestone issues. "
            "E1 to E3 are the minimum publishable set."
        )
    if experiment not in handlers:
        raise ValueError(f"unknown experiment {experiment!r}")
    return handlers[experiment](cfg)


def run_e1_unimodal(cfg: Config) -> Path:
    """How much does each modality achieve on its own?"""
    table, columns, folds, labels, seed = _prepare(cfg)
    rows: list[dict[str, Any]] = []
    for modality, cols in columns.items():
        rows += cross_validate(
            table,
            {modality: cols},
            folds,
            models=cfg.get("models", ["majority", "logreg", "gbdt", "mlp"]),
            labels=labels,
            seed=seed,
        )
    return write_run("e1_unimodal", rows, cfg.values, seed=seed, runs_dir=_runs_dir(cfg))


def run_e2_fusion(cfg: Config) -> Path:
    """Does fusion help, and does early or late fusion work better?"""
    table, columns, folds, labels, seed = _prepare(cfg)
    models = cfg.get("models", ["logreg", "gbdt"])
    strategies = cfg.get("late_fusion_strategies", ["mean", "weighted", "stacking"])

    rows: list[dict[str, Any]] = []
    for combination in cfg.get("combinations", _default_combinations(columns)):
        subset = {m: columns[m] for m in combination}
        rows += cross_validate(
            table, subset, folds, models=models, labels=labels, seed=seed, fusion="early"
        )
        for strategy in strategies:
            rows += cross_validate(
                table,
                subset,
                folds,
                models=models,
                labels=labels,
                seed=seed,
                fusion="late",
                fusion_strategy=strategy,
            )
    return write_run("e2_fusion", rows, cfg.values, seed=seed, runs_dir=_runs_dir(cfg))


def run_e3_cross_dataset(cfg: Config) -> Path:
    """Does performance hold on a dataset the model has never seen?"""
    seed = cfg.get("seed", 0)
    labels = label_set(cfg.get("label_set", "shared6"))
    modalities = cfg.get("modalities", ["face", "eyes", "voice"])
    features_dir = cfg.get("paths.features", "data/features")

    train, train_columns = load_features(
        features_dir, cfg.get("train_dataset", "ravdess"), modalities
    )
    test, test_columns = load_features(features_dir, cfg.get("test_dataset", "cremad"), modalities)
    train, test = filter_labels(train, labels), filter_labels(test, labels)
    columns = _shared_columns(train_columns, test_columns)

    models = cfg.get("models", ["logreg", "gbdt"])
    rows: list[dict[str, Any]] = []
    for modality, cols in columns.items():
        rows += evaluate_cross_dataset(
            train, test, {modality: cols}, models=models, labels=labels, seed=seed
        )
    rows += evaluate_cross_dataset(
        train, test, columns, models=models, labels=labels, seed=seed, fusion="late"
    )
    return write_run("e3_cross_dataset", rows, cfg.values, seed=seed, runs_dir=_runs_dir(cfg))


def run_e5_human_agreement(cfg: Config) -> Path:
    """Does the model agree with human raters as much as humans agree with each other?"""
    from mab.data.cremad import load_human_ratings
    from mab.experiments import make_blocks
    from mab.models.fusion import LateFusion
    from mab.models.unimodal import build_model

    seed = cfg.get("seed", 0)
    labels = label_set(cfg.get("label_set", "shared6"))
    modalities = cfg.get("modalities", ["face", "eyes", "voice"])
    features_dir = cfg.get("paths.features", "data/features")

    train, train_columns = load_features(features_dir, "ravdess", modalities)
    test, test_columns = load_features(features_dir, "cremad", modalities)
    train, test = filter_labels(train, labels), filter_labels(test, labels)
    columns = _shared_columns(train_columns, test_columns)

    ratings = load_human_ratings(cfg.require("paths.human_ratings"))
    test = test.merge(ratings, on="clip_id", how="left")

    model = cfg.get("model", "logreg")
    train_blocks, test_blocks = make_blocks(train, columns), make_blocks(test, columns)
    y_train, y_test = train["emotion"].to_numpy(), test["emotion"].to_numpy()

    # Each rating condition is compared with the model that saw the same signals.
    conditions = {
        "voice": ["voice"],
        "face": [m for m in ("face", "eyes") if m in columns],
        "multimodal": list(columns),
    }

    rows: list[dict[str, Any]] = []
    for condition, used in conditions.items():
        human_column = f"human_{condition}"
        if not used or human_column not in test.columns:
            continue
        subset_train = {m: train_blocks[m] for m in used}
        subset_test = {m: test_blocks[m] for m in used}

        if len(used) == 1:
            estimator = build_model(model, seed=seed).fit(subset_train[used[0]], y_train)
            predicted = estimator.predict(subset_test[used[0]])
        else:
            estimator = LateFusion(model=model, seed=seed).fit(subset_train, y_train)
            predicted = estimator.predict(subset_test)

        rows.append(
            {"condition": condition, "modalities": "+".join(used), "model": model}
            | agreement_with_humans(y_test, predicted, test[human_column], labels)
        )
    return write_run("e5_human_agreement", rows, cfg.values, seed=seed, runs_dir=_runs_dir(cfg))


def _runs_dir(cfg: Config) -> str:
    return cfg.get("paths.runs", "results/runs")


def _prepare(
    cfg: Config,
) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame, tuple[str, ...], int]:
    dataset = cfg.get("dataset", "ravdess")
    modalities = cfg.get("modalities", ["face", "eyes", "voice"])
    table, columns = load_features(cfg.get("paths.features", "data/features"), dataset, modalities)
    labels = label_set(cfg.get("label_set", "ravdess8"))
    table = filter_labels(table, labels)
    folds = load_folds(cfg.get("paths.folds", "splits/ravdess_folds.csv"))
    return table, columns, folds, labels, cfg.get("seed", 0)


def _default_combinations(columns: dict[str, list[str]]) -> list[list[str]]:
    from itertools import combinations

    names = list(columns)
    return [list(c) for size in (2, 3) for c in combinations(names, size) if size <= len(names)]


def _shared_columns(a: dict[str, list[str]], b: dict[str, list[str]]) -> dict[str, list[str]]:
    """Feature columns present in both datasets, so a model trained on one applies to the other."""
    shared = {m: [c for c in a[m] if c in set(b.get(m, []))] for m in a}
    empty = [m for m, cols in shared.items() if not cols]
    if empty:
        raise ValueError(f"no shared feature columns for modalities {empty}")
    return shared
