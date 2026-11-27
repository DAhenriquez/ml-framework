"""Clase abstracta base de todos los modelos supervisados (patrón Template Method).

Cada subclase declara metadatos de clase (``name``, ``task``,
``requires_scaling``, ``param_grid``, ``curve_param``, ``slow``) y solo
implementa :meth:`BaseModel.build_estimator`. El resto del ciclo de vida
(``fit``, ``predict``, ``score``, ``save``, ``load``) es común.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from core.exceptions import ModelNotFittedError

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Modelo abstracto con interfaz uniforme fit/predict/score/save.

    Parameters
    ----------
    task : str
        ``"classification"`` o ``"regression"``; debe pertenecer a ``cls.task``.
    **params
        Hiperparámetros que se pasan al estimador construido.

    Raises
    ------
    ValueError
        Si el modelo no soporta la tarea pedida.
    """

    name: ClassVar[str]
    display_name: ClassVar[str]
    task: ClassVar[frozenset[str]]
    requires_scaling: ClassVar[bool]
    param_grid: ClassVar[dict[str, list]] = {}
    curve_param: ClassVar[str | None] = None
    slow: ClassVar[bool] = False

    def __init__(self, task: str, **params: Any) -> None:
        if task not in self.task:
            raise ValueError(
                f"El modelo '{self.name}' no soporta la tarea '{task}'. "
                f"Tareas soportadas: {sorted(self.task)}."
            )
        self.task_ = task
        self.params = params
        self.estimator_: BaseEstimator | None = None

    @abstractmethod
    def build_estimator(self) -> BaseEstimator:
        """Devuelve un estimador sklearn-compatible NO ajustado para ``self.task_``.

        Returns
        -------
        BaseEstimator
            Estimador nuevo, con ``self.params`` aplicados.
        """

    def _configured_estimator(self) -> BaseEstimator:
        est = self.build_estimator()
        if self.params:
            est.set_params(**self.params)
        return est

    def _check_fitted(self) -> BaseEstimator:
        if self.estimator_ is None:
            raise ModelNotFittedError(
                f"El modelo '{self.name}' no está ajustado. Llame a fit(X, y) antes de predecir."
            )
        return self.estimator_

    def fit(self, X: Any, y: Any = None) -> "BaseModel":
        """Construye y ajusta el estimador.

        Parameters
        ----------
        X : array-like de forma (n, p)
            Variables explicativas.
        y : array-like de forma (n,)
            Respuesta.

        Returns
        -------
        BaseModel
            ``self``, ya ajustado.
        """
        self.estimator_ = self._configured_estimator()
        self.estimator_.fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predice la respuesta para ``X``.

        Raises
        ------
        ModelNotFittedError
            Si el modelo no fue ajustado.
        """
        return np.asarray(self._check_fitted().predict(X))

    def predict_proba(self, X: Any) -> np.ndarray | None:
        """Probabilidades por clase o ``None`` si el estimador no las ofrece."""
        est = self._check_fitted()
        if self.task_ != "classification" or not hasattr(est, "predict_proba"):
            return None
        return np.asarray(est.predict_proba(X))

    def score(self, X: Any, y: Any) -> float:
        """Exactitud (clasificación) o R² (regresión) del estimador ajustado."""
        return float(self._check_fitted().score(X, y))

    def save(self, path: Path) -> Path:
        """Serializa el modelo con joblib.

        Parameters
        ----------
        path : Path
            Archivo de destino; se crean los directorios padres.

        Returns
        -------
        Path
            La ruta escrita.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "BaseModel":
        """Carga un modelo previamente guardado con :meth:`save`."""
        obj = joblib.load(Path(path))
        if not isinstance(obj, BaseModel):
            raise TypeError(f"El archivo {path} no contiene un BaseModel.")
        return obj

    @classmethod
    def supports(cls, task: str) -> bool:
        """Indica si el modelo soporta la tarea dada."""
        return task in cls.task

    def feature_importances(self, names: list[str]) -> pd.Series | None:
        """Importancia de variables; ``None`` salvo en modelos de árboles.

        Parameters
        ----------
        names : list of str
            Nombres de las columnas de la matriz de diseño.
        """
        return None

    @staticmethod
    def importances_from(estimator: BaseEstimator, names: list[str]) -> pd.Series | None:
        """Extrae ``feature_importances_`` de un estimador ajustado, si existe."""
        values = getattr(estimator, "feature_importances_", None)
        if values is None or len(values) != len(names):
            return None
        return pd.Series(values, index=names).sort_values(ascending=False)
