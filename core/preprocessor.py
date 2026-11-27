"""Preprocesamiento adaptativo (patrón Strategy sobre ``requires_scaling``).

El transformador devuelto por :meth:`Preprocessor.build` se entrega SIN
AJUSTAR y se inserta como primer paso de un ``sklearn.pipeline.Pipeline``.
Así ``GridSearchCV`` reajusta medianas, μ, σ y categorías en cada fold con
datos de entrenamiento, y el ajuste final usa únicamente ``X_train``: no hay
fuga de datos por construcción.

Notes
-----
Justificación de la estandarización condicional: k-NN, LVQ1, DANN y K-Means
dependen de distancias euclidianas (una variable en miles domina a otra en
décimas); Ridge, Lasso, la logística y GAM penalizan normas de coeficientes,
que dependen de la escala. CART, Random Forest y MARS ubican cortes o nudos
en valores observados de cada variable y son invariantes a transformaciones
monótonas por variable.
"""
from __future__ import annotations

import logging

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import MAX_ONEHOT_CATEGORIES
from core.dtypes import split_feature_types

logger = logging.getLogger(__name__)


class Preprocessor:
    """Fábrica de transformadores de columnas.

    Parameters
    ----------
    numeric_features : list of str
        Columnas numéricas.
    categorical_features : list of str
        Columnas categóricas.
    """

    def __init__(self, numeric_features: list[str], categorical_features: list[str]) -> None:
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)

    @classmethod
    def from_frame(cls, df: pd.DataFrame, columns: list[str] | None = None) -> "Preprocessor":
        """Crea el preprocesador infiriendo los tipos con :func:`core.dtypes.split_feature_types`.

        Parameters
        ----------
        df : pd.DataFrame
        columns : list of str, optional
            Columnas a usar (por defecto, todas).

        Returns
        -------
        Preprocessor
        """
        return cls(*split_feature_types(df, columns))

    def build(self, requires_scaling: bool) -> ColumnTransformer:
        """Devuelve un ``ColumnTransformer`` SIN AJUSTAR.

        Parameters
        ----------
        requires_scaling : bool
            Si es ``True`` se agrega ``StandardScaler`` a las numéricas.

        Returns
        -------
        ColumnTransformer
            numéricas: ``SimpleImputer(median)`` [+ ``StandardScaler``];
            categóricas: ``SimpleImputer(most_frequent)`` + ``OneHotEncoder``.
        """
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if requires_scaling:
            num_steps.append(("scaler", StandardScaler()))
        cat_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     max_categories=MAX_ONEHOT_CATEGORIES,
                                     sparse_output=False)),
        ]
        transformers = []
        if self.numeric_features:
            transformers.append(("num", Pipeline(num_steps), self.numeric_features))
        if self.categorical_features:
            transformers.append(("cat", Pipeline(cat_steps), self.categorical_features))
        return ColumnTransformer(transformers, remainder="drop",
                                 verbose_feature_names_out=False)

    @staticmethod
    def feature_names(fitted: ColumnTransformer) -> list[str]:
        """Nombres legibles de las columnas de salida de un transformador ajustado."""
        return [str(n) for n in fitted.get_feature_names_out()]
