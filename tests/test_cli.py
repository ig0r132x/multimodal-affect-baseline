"""End-to-end test of the command line, on synthetic data.

Real clips cannot be committed because of their licences, so this runs the
whole chain — config, cached features, actor-independent folds, experiment, run
log, Markdown tables — over the synthetic feature cache built in ``conftest``.
"""

from __future__ import annotations

import yaml
from typer.testing import CliRunner

from mab.cli import app
from mab.config import load_config
from mab.runlog import latest_runs
from mab.tables import build_tables

runner = CliRunner()


def write_config(path, values) -> str:
    path.write_text(yaml.safe_dump(values))
    return str(path)


def test_splits_command_writes_a_balanced_fold_table(tmp_path):
    config = write_config(
        tmp_path / "ravdess.yaml", {"dataset": "ravdess", "splits": {"n_folds": 6}}
    )
    out = tmp_path / "folds.csv"

    result = runner.invoke(app, ["splits", "--config", config, "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "24 actors, 6 folds" in result.output


def test_config_inheritance_merges_parent_values(tmp_path):
    write_config(tmp_path / "base.yaml", {"seed": 1, "paths": {"features": "a", "folds": "b"}})
    child = write_config(
        tmp_path / "child.yaml", {"extends": "base.yaml", "paths": {"features": "c"}}
    )

    cfg = load_config(child)

    assert cfg.get("seed") == 1
    assert cfg.get("paths.features") == "c"
    assert cfg.get("paths.folds") == "b"


def test_e1_runs_end_to_end_and_logs_a_reproducible_run(tmp_path, feature_cache):
    folds = tmp_path / "folds.csv"
    runner.invoke(
        app, ["splits", "--config", write_config(tmp_path / "r.yaml", {}), "--out", str(folds)]
    )

    runs_dir = tmp_path / "runs"
    config = write_config(
        tmp_path / "e1.yaml",
        {
            "experiment": "e1_unimodal",
            "dataset": "ravdess",
            "seed": 7,
            "label_set": "shared6",
            "modalities": ["face", "voice"],
            "models": ["majority", "logreg"],
            "paths": {"features": str(feature_cache), "folds": str(folds), "runs": str(runs_dir)},
        },
    )

    result = runner.invoke(app, ["run", "--config", config])
    assert result.exit_code == 0, result.output

    runs = latest_runs(runs_dir, run="e1_unimodal")
    assert set(runs["modality"]) == {"face", "voice"}
    assert set(runs["model"]) == {"majority", "logreg"}
    assert (runs["seed"] == 7).all()
    assert runs["commit"].notna().all()

    # The majority baseline sits at chance on six balanced classes; a real model
    # must beat it, otherwise the pipeline is not learning anything.
    majority = runs.loc[runs["model"] == "majority", "uar"].max()
    logreg = runs.loc[runs["model"] == "logreg", "uar"].max()
    assert majority < 0.25 < logreg

    # Every row carries its own uncertainty, never a bare point estimate.
    assert (runs["uar_ci_low"] <= runs["uar"]).all()
    assert (runs["uar"] <= runs["uar_ci_high"]).all()

    tables = build_tables(runs_dir, tmp_path / "tables")
    e1_table = next(p for p in tables if p.name == "e1_unimodal.md")
    assert "UAR (95% CI)" in e1_table.read_text()


def test_tables_are_written_even_with_no_runs(tmp_path):
    tables = build_tables(tmp_path / "empty-runs", tmp_path / "tables")
    assert len(tables) == 4
    assert all("No results logged yet" in p.read_text() for p in tables)


def test_unimplemented_experiments_say_so(tmp_path):
    config = write_config(tmp_path / "e4.yaml", {"experiment": "e4_robustness"})
    result = runner.invoke(app, ["run", "--config", config])
    assert result.exit_code != 0
    assert isinstance(result.exception, NotImplementedError)
