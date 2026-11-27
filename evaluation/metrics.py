"""Cálculo de métricas formales (clasificación, regresión y clustering).

Recibe arrays y dataclasses ya calculados; no entrena modelos ni lee datos.
Toda métrica se valida contra su rango teórico.
"""
from __future__ import annotations

import logging

import numpy as np
from sklearn import metrics as skm
from sklearn.preprocessing import label_binarize

from core.schemas import ClusteringResult, ModelResult

logger = logging.getLogger(__name__)

UNIT_INTERVAL = ("accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro",
                 "precision_weighted", "recall_weighted", "f1_weighted", "roc_auc",
                 "roc_auc_macro", "roc_auc_micro", "mcc_abs")


class MetricsCalculator:
    """Calcula y valida métricas; escribe el resultado en ``result.metrics``."""

    def compute(self, result: ModelResult) -> dict:
        """Despacha según la tarea del resultado.

        Parameters
        ----------
        result : ModelResult

        Returns
        -------
        dict
            Métricas (también asignadas a ``result.metrics``).
        """
        if result.task == "classification":
            m = self.classification(result.y_true, result.y_pred, result.y_score, result.class_names)
        else:
            m = self.regression(result.y_true, result.y_pred)
        m["cv_mean"] = float(np.mean(result.cv_scores))
        m["cv_std"] = float(np.std(result.cv_scores))
        result.metrics = m
        return m

    # ---------------------------------------------------------- clasificación
    def classification(self, y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None,
                       class_names: list[str] | None) -> dict:
        """Exactitud, precisión/recall/F1 (macro y ponderados), matrices, ROC-AUC, AP y log-loss."""
        n_classes = len(class_names) if class_names else int(max(y_true.max(), y_pred.max()) + 1)
        labels = np.arange(n_classes)
        cm = skm.confusion_matrix(y_true, y_pred, labels=labels)
        row = cm.sum(1, keepdims=True)
        m = {"accuracy": skm.accuracy_score(y_true, y_pred),
             "balanced_accuracy": skm.balanced_accuracy_score(y_true, y_pred),
             "confusion_matrix": cm.tolist(),
             "confusion_matrix_normalized": np.divide(cm, row, where=row > 0,
                                                      out=np.zeros_like(cm, dtype=float)).tolist(),
             "classification_report": skm.classification_report(
                 y_true, y_pred, labels=labels, target_names=class_names, output_dict=True,
                 zero_division=0)}
        for avg in ("macro", "weighted"):
            m[f"precision_{avg}"] = skm.precision_score(y_true, y_pred, average=avg, zero_division=0)
            m[f"recall_{avg}"] = skm.recall_score(y_true, y_pred, average=avg, zero_division=0)
            m[f"f1_{avg}"] = skm.f1_score(y_true, y_pred, average=avg, zero_division=0)
        if y_score is not None:
            m.update(self._probabilistic(y_true, y_score, labels, class_names))
        self._validate(m)
        return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}

    @staticmethod
    def _probabilistic(y_true, y_score, labels, class_names) -> dict:
        m: dict = {}
        present = np.unique(y_true)
        if len(present) < 2:
            return m
        if len(labels) == 2:
            m["roc_auc"] = skm.roc_auc_score(y_true, y_score[:, 1])
        else:
            Y = label_binarize(y_true, classes=labels)
            cols = [c for c in labels if Y[:, c].any()]
            m["roc_auc_macro"] = skm.roc_auc_score(Y[:, cols], y_score[:, cols], average="macro")
            m["roc_auc_micro"] = skm.roc_auc_score(Y[:, cols], y_score[:, cols], average="micro")
        Y = label_binarize(y_true, classes=labels)
        if len(labels) == 2:
            Y = np.column_stack([1 - Y[:, 0], Y[:, 0]])
        names = class_names or [str(c) for c in labels]
        m["average_precision"] = {names[c]: float(skm.average_precision_score(Y[:, c], y_score[:, c]))
                                  for c in labels if Y[:, c].any()}
        m["log_loss"] = skm.log_loss(y_true, np.clip(y_score, 1e-15, 1), labels=labels)
        return m

    # -------------------------------------------------------------- regresión
    def regression(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """R², RMSE, MAE, MAPE (si y no contiene 0), error máximo y estadística de residuos."""
        resid = y_true - y_pred
        m = {"r2": skm.r2_score(y_true, y_pred),
             "rmse": float(np.sqrt(skm.mean_squared_error(y_true, y_pred))),
             "mae": skm.mean_absolute_error(y_true, y_pred),
             "max_error": skm.max_error(y_true, y_pred),
             "residual_mean": float(resid.mean()), "residual_std": float(resid.std(ddof=1))}
        if not np.any(y_true == 0):
            m["mape"] = skm.mean_absolute_percentage_error(y_true, y_pred)
        self._validate(m)
        return {k: float(v) for k, v in m.items()}

    # ------------------------------------------------------------- clustering
    def clustering(self, result: ClusteringResult) -> dict:
        """Índices por K y para el K final, tamaños de clúster y ARI opcional."""
        i = int(np.where(result.k_values == result.best_k)[0][0])
        sizes = np.bincount(result.labels)
        m = {"best_k": int(result.best_k), "elbow_k": int(result.elbow_k),
             "elbow_found": bool(result.elbow_found),
             "inertia": float(result.inertia[i]), "silhouette": float(result.silhouette[i]),
             "calinski_harabasz": float(result.calinski_harabasz[i]),
             "davies_bouldin": float(result.davies_bouldin[i]),
             "cluster_sizes": {str(k): int(v) for k, v in enumerate(sizes)},
             "by_k": {int(k): {"inertia": float(a), "silhouette": float(b),
                               "calinski_harabasz": float(c), "davies_bouldin": float(d)}
                      for k, a, b, c, d in zip(result.k_values, result.inertia, result.silhouette,
                                               result.calinski_harabasz, result.davies_bouldin)},
             "inertia_init_comparison": result.inertia_init_comparison}
        if result.reference_ari is not None:
            m["adjusted_rand_index"] = float(result.reference_ari)
        assert -1.0 <= m["silhouette"] <= 1.0, "Silueta fuera de [-1, 1]"
        assert m["davies_bouldin"] >= 0 and m["calinski_harabasz"] >= 0
        result.metrics = m
        return m

    @staticmethod
    def _validate(m: dict) -> None:
        for key in UNIT_INTERVAL:
            if key in m:
                assert 0.0 <= m[key] <= 1.0 + 1e-12, f"Métrica {key}={m[key]} fuera de [0, 1]"
        for key in ("rmse", "mae", "max_error", "log_loss", "mape"):
            if key in m:
                assert m[key] >= 0.0, f"Métrica {key}={m[key]} negativa"
        if "r2" in m:
            assert m["r2"] <= 1.0 + 1e-12, "R² mayor que 1"
