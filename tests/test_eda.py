"""Pruebas de EDAAnalyzer (Parte IV.4)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.eda import EDAAnalyzer


def _df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 200)
    df = pd.DataFrame({"a": a, "b": a * 2 + rng.normal(0, 0.05, 200), "c": rng.normal(5, 1, 200),
                       "const": 1.0})
    df.loc[0, "c"] = 100.0          # outlier sembrado
    return df


def test_high_correlation_pair():
    rep = EDAAnalyzer().analyze(_df())
    pairs = {(a, b) for a, b, _, _ in rep.high_corr_pairs}
    assert ("a", "b") in pairs
    assert max(abs(r) for _, _, r, _ in rep.high_corr_pairs) > 0.99


def test_constant_column():
    rep = EDAAnalyzer().analyze(_df())
    assert rep.low_variance.get("const") == "constante"


def test_iqr_outlier():
    rep = EDAAnalyzer().analyze(_df())
    assert rep.outliers_iqr.loc["c", "n_outliers"] >= 1


def test_without_categoricals_and_vif():
    rep = EDAAnalyzer().analyze(_df().drop(columns="const"))
    assert rep.cardinality.empty
    assert rep.vif["a"] > 10 and rep.covariance.shape == (3, 3)


def test_only_categoricals():
    rep = EDAAnalyzer().analyze(pd.DataFrame({"g": list("abc") * 10}))
    assert rep.pearson.empty and rep.cardinality["g"] == 3
