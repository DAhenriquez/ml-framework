"""Análisis exploratorio automático (solo cálculo; el renderizado lo hace el Visualizer).

Produce un :class:`core.schemas.EDAReport` con faltantes, cardinalidad,
descriptivos y asimetría, outliers por IQR, covarianza, correlaciones de
Pearson y Spearman, pares multicolineales, VIF, variables de varianza nula y
distribución del target. Funciona con datasets sin numéricas o sin categóricas.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

import config
from core.dtypes import is_numeric_series, split_feature_types
from core.schemas import DatasetBundle, EDAReport

logger = logging.getLogger(__name__)


class EDAAnalyzer:
    """Calcula el diagnóstico estructural de un dataset.

    Parameters
    ----------
    corr_threshold : float
        Umbral de |r| para declarar multicolinealidad.
    """

    def __init__(self, corr_threshold: float = config.HIGH_CORR_THRESHOLD) -> None:
        self.corr_threshold = corr_threshold

    def analyze(self, data: DatasetBundle | pd.DataFrame) -> EDAReport:
        """Ejecuta todos los diagnósticos.

        Parameters
        ----------
        data : DatasetBundle or DataFrame
            Si es un DataFrame, todas sus columnas se tratan como variables.

        Returns
        -------
        EDAReport
        """
        if isinstance(data, DatasetBundle):
            df, target = data.df, data.target
            feats = data.feature_names
            num = data.numeric_features
            cat = data.categorical_features
        else:
            df, target = data, None
            feats = list(df.columns)
            num, cat = split_feature_types(df, feats)
        X = df[feats]
        Xn = df[num].astype(float)
        pearson = Xn.corr(method="pearson")
        spearman = Xn.corr(method="spearman")
        report = EDAReport(
            shape=df.shape, dtypes=df.dtypes.astype(str),
            missing=self._missing(X), cardinality=self._cardinality(df, cat),
            describe=Xn.describe().T if num else pd.DataFrame(),
            skewness=self._skewness(Xn), outliers_iqr=self._outliers(Xn),
            covariance=Xn.cov(), pearson=pearson, spearman=spearman,
            high_corr_pairs=self._high_corr_pairs(pearson, spearman),
            vif=self._vif(pearson), low_variance=self._low_variance(X),
            target_distribution=self._target_distribution(df, target),
            numeric_data=Xn, target_name=target,
            target_values=df[target] if target else None,
            target_is_continuous=bool(target) and self._is_continuous(df[target]),
        )
        logger.info("EDA: %d pares multicolineales, %d variables con varianza nula",
                    len(report.high_corr_pairs), len(report.low_variance))
        return report

    @staticmethod
    def _missing(X: pd.DataFrame) -> pd.DataFrame:
        n_missing = X.isna().sum()
        out = pd.DataFrame({"n_missing": n_missing,
                            "pct_missing": 100.0 * n_missing / max(len(X), 1)})
        return out.sort_values("n_missing", ascending=False)

    @staticmethod
    def _cardinality(df: pd.DataFrame, cat: list[str]) -> pd.Series:
        return df[cat].nunique().sort_values(ascending=False) if cat else pd.Series(dtype=int)

    @staticmethod
    def _skewness(Xn: pd.DataFrame) -> pd.Series:
        if Xn.empty:
            return pd.Series(dtype=float)
        return pd.Series({c: float(stats.skew(Xn[c].dropna())) if Xn[c].nunique() > 1 else 0.0
                          for c in Xn.columns})

    @staticmethod
    def _outliers(Xn: pd.DataFrame) -> pd.DataFrame:
        """Límites de Tukey ``[Q1 − 1,5·IQR, Q3 + 1,5·IQR]`` y conteo fuera de ellos."""
        rows = {}
        for c in Xn.columns:
            s = Xn[c].dropna()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_out = int(((s < lower) | (s > upper)).sum())
            rows[c] = {"q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper,
                       "n_outliers": n_out, "pct": 100.0 * n_out / max(len(s), 1)}
        cols = ["q1", "q3", "iqr", "lower", "upper", "n_outliers", "pct"]
        return pd.DataFrame.from_dict(rows, orient="index", columns=cols)

    def _high_corr_pairs(self, pearson: pd.DataFrame,
                         spearman: pd.DataFrame) -> list[tuple[str, str, float, str]]:
        pairs: dict[tuple[str, str], tuple[str, str, float, str]] = {}
        cols = list(pearson.columns)
        for method, mat in (("pearson", pearson), ("spearman", spearman)):
            for i, a in enumerate(cols):
                for b in cols[i + 1:]:
                    r = mat.loc[a, b]
                    if pd.notna(r) and abs(r) > self.corr_threshold:
                        key = (a, b)
                        if key not in pairs or abs(r) > abs(pairs[key][2]):
                            pairs[key] = (a, b, float(r), method)
        return sorted(pairs.values(), key=lambda t: -abs(t[2]))

    @staticmethod
    def _vif(pearson: pd.DataFrame) -> pd.Series:
        """``VIF_j = [R^{-1}]_jj`` con ``R`` la matriz de correlación (pseudoinversa)."""
        R = pearson.dropna(how="all").dropna(axis=1, how="all")
        if R.shape[0] < 2:
            return pd.Series(dtype=float)
        inv = np.linalg.pinv(R.fillna(0).to_numpy())
        return pd.Series(np.diag(inv), index=R.columns).sort_values(ascending=False)

    @staticmethod
    def _low_variance(X: pd.DataFrame) -> dict[str, str]:
        out = {}
        for c in X.columns:
            s = X[c].dropna()
            if s.nunique() <= 1:
                out[c] = "constante"
                continue
            top_ratio = s.value_counts(normalize=True).iloc[0]
            is_num = is_numeric_series(s)
            if top_ratio >= config.NEAR_CONSTANT_RATIO or (is_num and s.var() < 1e-8):
                out[c] = "casi constante"
        return out

    @staticmethod
    def _is_continuous(s: pd.Series) -> bool:
        return is_numeric_series(s) and s.nunique() > config.MAX_CLASSES

    @staticmethod
    def _target_distribution(df: pd.DataFrame, target: str | None) -> pd.Series | None:
        if target is None:
            return None
        s = df[target]
        if EDAAnalyzer._is_continuous(s):
            return s.describe()
        return s.value_counts().sort_index()
