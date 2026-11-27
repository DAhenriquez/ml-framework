"""Pruebas de DataLoader y TargetDetector (Parte IV.4)."""
from __future__ import annotations

import warnings

import pandas as pd
import pytest

from conftest import raw
from core.exceptions import NoTargetWarning, TargetNotFoundError, UnsupportedFormatError
from core.eda import EDAAnalyzer
from core.loader import DataLoader, TargetDetector
from core.preprocessor import Preprocessor


def _df() -> pd.DataFrame:
    return pd.DataFrame({"a": [1.5 + 0.75 * i for i in range(20)], "b": list("xyzw") * 5,
                         "label": ["si", "no"] * 10})


@pytest.mark.parametrize("sep", [",", ";", "|"])
def test_csv_separators(tmp_path, sep):
    path = tmp_path / "d.csv"
    _df().to_csv(path, sep=sep, index=False)
    b = DataLoader().load(path)
    assert b.df.shape[1] == 3 and b.target == "label" and b.task == "classification"


def test_latin1_and_decimal_comma(tmp_path):
    df = _df().rename(columns={"a": "presión"})
    path = tmp_path / "d.csv"
    df.to_csv(path, sep=";", decimal=",", index=False, encoding="latin-1")
    b = DataLoader().load(path)
    assert "presión" in b.numeric_features
    assert b.df["presión"].iloc[1] == pytest.approx(2.25)


def test_tsv_and_parquet(tmp_path):
    df = _df()
    df.to_csv(tmp_path / "d.tsv", sep="\t", index=False)
    df.to_parquet(tmp_path / "d.parquet", index=False)
    assert DataLoader().load(tmp_path / "d.tsv").df.shape[1] == 3
    assert DataLoader().load(tmp_path / "d.parquet").target == "label"


def test_invalid_extension(tmp_path):
    path = tmp_path / "d.xlsx"
    path.write_text("x")
    with pytest.raises(UnsupportedFormatError):
        DataLoader().load(path)


def test_target_not_found(tmp_path):
    path = tmp_path / "d.csv"
    _df().to_csv(path, index=False)
    with pytest.raises(TargetNotFoundError):
        DataLoader().load(path, target="no_existe")


def test_last_categorical_column_is_target_with_explanation():
    """Regla 3: última columna categórica de 3 valores -> clasificación, con explicación visible."""
    df = pd.DataFrame({"x": range(30), "z": [0.5, 1.5] * 15, "ST_Slope": ["Up", "Flat", "Down"] * 10})
    target, task, reason = TargetDetector().detect(df, None)
    assert target == "ST_Slope" and task == "classification"
    assert "'ST_Slope'" in reason and "--mode unsupervised" in reason


@pytest.mark.parametrize("name,dropped", [("Mall_Customers.csv", "CustomerID"),
                                          ("CC_GENERAL.csv", "CUST_ID")])
def test_unlabeled_routes_to_clustering(name, dropped):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        b = DataLoader().load(raw(name))
    assert b.task == "clustering" and b.target is None
    assert any(issubclass(x.category, NoTargetWarning) for x in w)
    assert dropped in b.dropped_columns


def test_cc_general_tenure_is_not_target():
    b = DataLoader().load(raw("CC_GENERAL.csv"))
    assert b.target is None and "TENURE" in b.feature_names


def test_heart_detects_heartdisease():
    b = DataLoader().load(raw("heart.csv"))
    assert b.target == "HeartDisease" and b.task == "classification"
    assert b.class_names == ["0", "1"]


def test_students_detects_target_by_name():
    b = DataLoader().load(raw("students_dropout.csv"))
    assert b.target == "Target" and len(b.class_names) == 3


def test_regression_with_user_target():
    b = DataLoader().load(raw("insurance.csv"), target="charges")
    assert b.task == "regression"


def test_unsupervised_mode_keeps_reference():
    b = DataLoader().load(raw("heart.csv"), mode="unsupervised")
    assert b.task == "clustering" and b.reference_target == "HeartDisease"
    assert "HeartDisease" not in b.feature_names


HEART_CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]


def test_heart_text_columns_are_categorical():
    """pandas 3 lee el texto como dtype ``str``: deben seguir siendo categóricas."""
    b = DataLoader().load(raw("heart.csv"))
    assert sorted(b.categorical_features) == sorted(HEART_CATEGORICAL)
    assert not set(HEART_CATEGORICAL) & set(b.numeric_features)
    eda = EDAAnalyzer().analyze(b)
    assert sorted(eda.cardinality.index) == sorted(HEART_CATEGORICAL)
    prep = Preprocessor.from_frame(b.df, b.feature_names)
    assert prep.categorical_features == b.categorical_features
    assert prep.numeric_features == b.numeric_features
