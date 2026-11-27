"""Pruebas de Preprocessor: sin fuga de datos (Parte III.4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from core.preprocessor import Preprocessor


def test_no_leakage(mixed_df):
    X, y = mixed_df[["x1", "x2", "color"]], mixed_df["clase"]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.3, random_state=0)
    prep = Preprocessor(["x1", "x2"], ["color"])
    pipe = Pipeline([("prep", prep.build(True)), ("model", LogisticRegression())]).fit(X_tr, y_tr)
    scaler = pipe.named_steps["prep"].named_transformers_["num"].named_steps["scaler"]
    num = X_tr[["x1", "x2"]]
    np.testing.assert_allclose(scaler.mean_, num.fillna(num.median()).mean().to_numpy())
    full = X[["x1", "x2"]]
    assert not np.allclose(scaler.mean_, full.fillna(full.median()).mean().to_numpy())


def test_no_scaling_when_not_required(mixed_df):
    prep = Preprocessor(["x1", "x2"], ["color"]).build(False)
    out = prep.fit_transform(mixed_df[["x1", "x2", "color"]])
    np.testing.assert_allclose(out[:, 0], mixed_df["x1"].to_numpy())


def test_unknown_category(mixed_df):
    prep = Preprocessor(["x1", "x2"], ["color"]).build(True)
    prep.fit(mixed_df[["x1", "x2", "color"]])
    new = pd.DataFrame({"x1": [0.0], "x2": [1.0], "color": ["violeta"]})
    assert prep.transform(new).shape[0] == 1
    assert "color_rojo" in Preprocessor.feature_names(prep)
