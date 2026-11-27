"""Contratos de datos (DTO) entre las capas de ml_framework.

Los módulos se comunican exclusivamente mediante estas dataclasses; ninguno
inspecciona el estado interno de otro. Cambiar estos contratos exige
actualizar la especificación (Parte II.6).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

Task = Literal["classification", "regression", "clustering"]


@dataclass
class RunConfig:
    """Configuración de una corrida completa (la construye ``main.py``)."""

    data_path: Path
    target: str | None = None
    mode: Literal["auto", "supervised", "unsupervised"] = "auto"
    models: list[str] | None = None          # None = todos los compatibles con la tarea
    test_size: float = 0.2
    cv_folds: int = 5
    k_min: int = 2
    k_max: int = 10
    k_strategy: Literal["vote", "silhouette", "elbow"] = "vote"
    seed: int = 42
    output_dir: Path | None = None           # None = config.REPORTS_DIR
    skip_eda: bool = False


@dataclass
class DatasetBundle:
    """Datos limpios y metadatos producidos por ``DataLoader``."""

    df: pd.DataFrame
    target: str | None
    task: Task
    source: Path
    feature_names: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    class_names: list[str] | None = None
    dropped_columns: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    target_reason: str = ""
    reference_target: str | None = None      # target conservado solo para ARI


@dataclass
class EDAReport:
    """Diagnóstico estructural producido por ``EDAAnalyzer``."""

    shape: tuple[int, int]
    dtypes: pd.Series
    missing: pd.DataFrame
    cardinality: pd.Series
    describe: pd.DataFrame
    skewness: pd.Series
    outliers_iqr: pd.DataFrame
    covariance: pd.DataFrame
    pearson: pd.DataFrame
    spearman: pd.DataFrame
    high_corr_pairs: list[tuple[str, str, float, str]]
    vif: pd.Series
    low_variance: dict[str, str]
    target_distribution: pd.Series | None = None
    numeric_data: pd.DataFrame | None = None   # datos numéricos para histogramas/boxplots
    target_name: str | None = None
    target_values: pd.Series | None = None     # valores del target (gráfico de su distribución)
    target_is_continuous: bool = False


@dataclass
class CurveData:
    """Curva de aprendizaje o de validación expresada como error."""

    x: np.ndarray
    train_mean: np.ndarray
    train_std: np.ndarray
    val_mean: np.ndarray
    val_std: np.ndarray
    x_label: str
    y_label: str
    log_x: bool = False
    best_x: float | None = None
    note: str = ""


@dataclass
class DecisionSurface:
    """Sección 2D (plano PCA 1-2) de la frontera de decisión."""

    xx: np.ndarray
    yy: np.ndarray
    zz: np.ndarray
    X_2d: np.ndarray
    y: np.ndarray
    explained_variance: tuple[float, float]


@dataclass
class ModelResult:
    """Resultado completo de un modelo supervisado."""

    name: str
    display_name: str
    task: Task
    y_true: np.ndarray
    y_pred: np.ndarray
    y_score: np.ndarray | None
    class_names: list[str] | None
    best_params: dict
    cv_scores: np.ndarray
    cv_metric: str
    fit_seconds: float
    metrics: dict = field(default_factory=dict)
    learning_curve: CurveData | None = None
    validation_curve: CurveData | None = None
    feature_importances: pd.Series | None = None
    decision_surface: DecisionSurface | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class ClusteringResult:
    """Resultado de la auditoría de particionamiento K-Means."""

    k_values: np.ndarray
    inertia: np.ndarray
    silhouette: np.ndarray
    calinski_harabasz: np.ndarray
    davies_bouldin: np.ndarray
    elbow_k: int
    best_k: int
    selection_rule: str
    labels: np.ndarray
    silhouette_samples: np.ndarray
    X_pca: np.ndarray
    centroids_pca: np.ndarray
    explained_variance: tuple[float, float]
    cluster_profiles: pd.DataFrame
    inertia_init_comparison: dict[str, float]
    reference_ari: float | None = None
    metrics: dict = field(default_factory=dict)
    elbow_found: bool = True
