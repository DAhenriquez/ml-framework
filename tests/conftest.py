"""Fixtures comunes de pytest para ml_framework."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402


def raw(name: str) -> Path:
    """Ruta a un dataset de data/raw/ (omite el test si no existe)."""
    path = config.RAW_DIR / name
    if not path.exists():
        pytest.skip(f"Falta {name} en data/raw/")
    return path


@pytest.fixture
def mixed_df() -> pd.DataFrame:
    """DataFrame pequeño con numéricas, categórica, faltantes y clase binaria."""
    rng = np.random.default_rng(0)
    n = 120
    x1 = rng.normal(0, 1, n)
    df = pd.DataFrame({
        "x1": x1,
        "x2": rng.normal(100, 30, n),
        "color": rng.choice(["rojo", "verde", "azul"], n),
        "clase": (x1 + rng.normal(0, 0.5, n) > 0).astype(int),
    })
    df.loc[::10, "x2"] = np.nan
    return df


@pytest.fixture
def small_clf() -> tuple[np.ndarray, np.ndarray]:
    """Clasificación sintética de 3 clases, bien separable."""
    rng = np.random.default_rng(1)
    centers = np.array([[0, 0], [4, 0], [0, 4]])
    X = np.vstack([rng.normal(c, 0.8, (40, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 40)
    return X, y


@pytest.fixture
def small_reg() -> tuple[np.ndarray, np.ndarray]:
    """Regresión sintética no lineal."""
    rng = np.random.default_rng(2)
    X = rng.uniform(-2, 2, (150, 3))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + rng.normal(0, 0.1, 150)
    return X, y
