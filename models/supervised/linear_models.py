"""Modelos lineales regularizados: regresión logística, Ridge y Lasso.

Los tres penalizan la norma de los coeficientes, por lo que la penalización
depende de la escala de las variables: ``requires_scaling = True``.
"""
from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.linear_model import Lasso, LogisticRegression, Ridge

from models.base import BaseModel
from models.registry import register


@register
class LogisticModel(BaseModel):
    """Regresión logística (multinomial) penalizada L2.

    Minimiza ``-loglik(β) + ||β||² / (2C)``; ``C`` es el inverso de la
    intensidad de regularización.
    """

    name = "logistic"
    display_name = "Logística"
    task = frozenset({"classification"})
    requires_scaling = True
    param_grid = {"C": [0.01, 0.1, 1, 10, 100]}
    curve_param = "C"

    def build_estimator(self) -> BaseEstimator:
        """Devuelve ``LogisticRegression(max_iter=5000)``."""
        return LogisticRegression(max_iter=5000)


@register
class RidgeModel(BaseModel):
    """Regresión Ridge: mínimos cuadrados + ``alpha·||β||²₂``."""

    name = "ridge"
    display_name = "Ridge"
    task = frozenset({"regression"})
    requires_scaling = True
    param_grid = {"alpha": [0.01, 0.1, 1, 10, 100]}
    curve_param = "alpha"

    def build_estimator(self) -> BaseEstimator:
        """Devuelve ``Ridge()``."""
        return Ridge()


@register
class LassoModel(BaseModel):
    """Regresión Lasso: mínimos cuadrados + ``alpha·||β||₁`` (selección de variables)."""

    name = "lasso"
    display_name = "Lasso"
    task = frozenset({"regression"})
    requires_scaling = True
    param_grid = {"alpha": [0.001, 0.01, 0.1, 1, 10]}
    curve_param = "alpha"

    def build_estimator(self) -> BaseEstimator:
        """Devuelve ``Lasso(max_iter=20000)``."""
        return Lasso(max_iter=20000)
