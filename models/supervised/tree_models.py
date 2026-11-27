"""Particionamiento recursivo: CART y Random Forest.

Los árboles eligen umbrales sobre valores observados de cada variable, por lo
que son invariantes a transformaciones monótonas por variable:
``requires_scaling = False``.
"""
from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from config import SEED
from models.base import BaseModel
from models.registry import register


class _TreeImportanceMixin:
    """Implementación compartida de ``feature_importances`` para árboles."""

    estimator_: BaseEstimator | None

    def feature_importances(self, names: list[str]) -> pd.Series | None:
        """Importancia por reducción media de impureza (MDI)."""
        if self.estimator_ is None:
            return None
        return BaseModel.importances_from(self.estimator_, names)


@register
class CARTModel(_TreeImportanceMixin, BaseModel):
    """Árbol CART (Gini en clasificación, error cuadrático en regresión) con poda ``ccp_alpha``."""

    name = "cart"
    display_name = "CART"
    task = frozenset({"classification", "regression"})
    requires_scaling = False
    param_grid = {"max_depth": [3, 5, 8, None],
                  "min_samples_leaf": [1, 5, 10],
                  "ccp_alpha": [0.0, 0.005, 0.01]}
    curve_param = "max_depth"

    def build_estimator(self) -> BaseEstimator:
        """Devuelve un ``DecisionTree{Classifier,Regressor}``."""
        if self.task_ == "classification":
            return DecisionTreeClassifier(random_state=SEED)
        return DecisionTreeRegressor(criterion="squared_error", random_state=SEED)


@register
class RandomForestModel(_TreeImportanceMixin, BaseModel):
    """Random Forest: promedio de árboles sobre muestras bootstrap y subconjuntos de variables."""

    name = "random_forest"
    display_name = "Random Forest"
    task = frozenset({"classification", "regression"})
    requires_scaling = False
    param_grid = {"max_depth": [None, 8], "max_features": ["sqrt", 0.5]}
    curve_param = "max_depth"

    def build_estimator(self) -> BaseEstimator:
        """Devuelve un ``RandomForest{Classifier,Regressor}(n_estimators=300)``."""
        if self.task_ == "classification":
            return RandomForestClassifier(n_estimators=300, random_state=SEED)
        return RandomForestRegressor(n_estimators=300, random_state=SEED)
