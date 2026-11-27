"""Corridas completas supervisada y no supervisada (Parte IV.4)."""
from __future__ import annotations

import json

import pytest
from PIL import Image

from conftest import raw
from core.pipeline import Pipeline
from core.schemas import RunConfig


def _dpi(path) -> float:
    with Image.open(path) as img:
        return float(img.info["dpi"][0])


def test_supervised_run(tmp_path):
    cfg = RunConfig(data_path=raw("heart.csv"), models=["logistic", "cart"], cv_folds=3,
                    output_dir=tmp_path)
    run_dir = Pipeline().run(cfg)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["models"]) == {"logistic", "cart"}
    assert len(metrics["models"]["cart"]["cv_scores"]) == 3
    for rel in ("eda/pearson.png", "comparison/roc_comparison.png",
                "supervised/cart/confusion_matrix.png", "supervised/cart/feature_importance.png"):
        assert _dpi(run_dir / rel) == pytest.approx(300, abs=1)
    assert (run_dir / "summary.md").exists() and (run_dir / "run.log").exists()


def test_regression_run(tmp_path):
    cfg = RunConfig(data_path=raw("insurance.csv"), target="charges", models=["ridge"],
                    cv_folds=3, output_dir=tmp_path, skip_eda=True)
    run_dir = Pipeline().run(cfg)
    assert _dpi(run_dir / "supervised/ridge/pred_vs_true.png") == pytest.approx(300, abs=1)
    assert (run_dir / "supervised/ridge/residuals.png").exists()


def test_unsupervised_run(tmp_path):
    cfg = RunConfig(data_path=raw("Mall_Customers.csv"), k_max=6, output_dir=tmp_path)
    run_dir = Pipeline().run(cfg)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    k = metrics["clustering"]["best_k"]
    assert 2 <= k <= 6
    for rel in ("unsupervised/elbow.png", "unsupervised/pca_clusters.png",
                "unsupervised/k_indices.png", f"unsupervised/silhouette_k{k}.png"):
        assert _dpi(run_dir / rel) == pytest.approx(300, abs=1)


def test_unsupervised_with_reference_ari(tmp_path):
    cfg = RunConfig(data_path=raw("heart.csv"), mode="unsupervised", k_max=4, output_dir=tmp_path,
                    skip_eda=True)
    pipe = Pipeline()
    pipe.run(cfg)
    assert pipe.results.reference_ari is not None
