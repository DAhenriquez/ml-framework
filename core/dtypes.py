"""Clasificación de columnas por tipo, compatible con pandas 2.x y 3.x.

En pandas 3 el texto se lee con el dtype ``str`` (``StringDtype``) en lugar de
``object``, por lo que comparar ``dtype == object`` deja de detectar columnas
de texto. Todo el código que necesite separar numéricas de categóricas
(loader, TargetDetector, EDA, Preprocessor, motores) usa estas funciones.
Este módulo solo depende de pandas.
"""
from __future__ import annotations

import pandas as pd
from pandas.api import types as ptypes

CATEGORICAL_KINDS = ("object", "string", "category", "bool")


def is_categorical_series(s: pd.Series) -> bool:
    """``True`` si la serie es texto (object/string), ``category`` o booleana.

    Parameters
    ----------
    s : pd.Series

    Returns
    -------
    bool
    """
    return (ptypes.is_string_dtype(s) or ptypes.is_object_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype) or ptypes.is_bool_dtype(s))


def is_numeric_series(s: pd.Series) -> bool:
    """``True`` si la serie es numérica y no booleana."""
    return ptypes.is_numeric_dtype(s) and not ptypes.is_bool_dtype(s)


def split_feature_types(df: pd.DataFrame, columns: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Separa columnas numéricas y categóricas conservando el orden original.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list of str, optional
        Subconjunto a clasificar (por defecto, todas las columnas).

    Returns
    -------
    (numéricas, categóricas)
        Las columnas que no son de ninguno de los dos tipos (p. ej. fechas) se omiten.
    """
    cols = list(df.columns) if columns is None else list(columns)
    sub = df[cols]
    categorical = set(sub.select_dtypes(include=list(CATEGORICAL_KINDS)).columns)
    numeric = [c for c in cols if c not in categorical and is_numeric_series(sub[c])]
    return numeric, [c for c in cols if c in categorical]
