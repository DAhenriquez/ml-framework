"""Pruebas de los modelos registrados (Parte IV.4)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from conftest import raw
from core.exceptions import ModelNotFittedError, ModelNotFoundError
from core.loader import DataLoader
from core.preprocessor import Preprocessor
from models.base import BaseModel
from models.registry import MODEL_REGISTRY, get_models, register
from models.supervised.spline_models import MARSRegressor

CASES = [(name, task) for name, cls in sorted(MODEL_REGISTRY.items()) for task in sorted(cls.task)]


def test_registry_has_all_models():
    assert {"logistic", "ridge", "lasso", "cart", "random_forest", "mars", "gam",
            "knn", "lvq1", "dann"} <= set(MODEL_REGISTRY)


@pytest.mark.parametrize("name,task", CASES)
def test_fit_predict_shapes(name, task, small_clf, small_reg):
    X, y = small_clf if task == "classification" else small_reg
    model = MODEL_REGISTRY[name](task).fit(X, y)
    assert model.predict(X).shape == (len(X),)
    proba = model.predict_proba(X)
    if task == "classification":
        assert model.score(X, y) > 0.8
        if proba is not None:
            assert proba.shape == (len(X), 3)
            np.testing.assert_allclose(proba.sum(1), 1.0, atol=1e-6)
    else:
        assert proba is None and np.isfinite(model.score(X, y))


def test_not_fitted_and_save_load(tmp_path, small_clf):
    X, y = small_clf
    m = MODEL_REGISTRY["cart"]("classification")
    with pytest.raises(ModelNotFittedError):
        m.predict(X)
    m.fit(X, y)
    path = m.save(tmp_path / "cart.joblib")
    np.testing.assert_array_equal(BaseModel.load(path).predict(X), m.predict(X))


def test_unknown_model_and_incompatible():
    with pytest.raises(ModelNotFoundError):
        get_models("classification", ["no_existe"])
    with pytest.warns(UserWarning):
        assert get_models("classification", ["ridge"]) == []


def test_register_dummy_model():
    @register
    class DummyModel(BaseModel):
        name = "dummy_test"
        display_name = "Dummy"
        task = frozenset({"classification"})
        requires_scaling = False

        def build_estimator(self):
            return DummyClassifier()

    try:
        assert DummyModel in get_models("classification")
    finally:
        MODEL_REGISTRY.pop("dummy_test")


def test_mars_recovers_knot():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (300, 1))
    y = np.maximum(0, x[:, 0] - 0.5) + rng.normal(0, 0.01, 300)
    m = MARSRegressor(max_terms=11).fit(x, y)
    knots = [k for term in m.basis_.terms for (_, k, _) in term]
    assert any(abs(k - 0.5) < 0.05 for k in knots)


@pytest.mark.parametrize("name", ["lvq1", "dann"])
def test_prototype_models_on_heart(name):
    b = DataLoader().load(raw("heart.csv"))
    X, y = b.df[b.feature_names], b.df[b.target].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    prep = Preprocessor(b.numeric_features, b.categorical_features).build(True)
    est = MODEL_REGISTRY[name]("classification").build_estimator()
    pipe = Pipeline([("prep", prep), ("model", est)]).fit(X_tr, y_tr)
    assert pipe.score(X_te, y_te) > 0.75
